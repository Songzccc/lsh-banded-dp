"""
Preliminary experiment for COMP4600/8460 Assignment 2.2

Topic:
    Hybrid Locality-Sensitive Hashing and Banded Dynamic Programming architecture
    for high-error long-read alignment.

What this script does:
    1. Generates synthetic DNA references.
    2. Samples true reads from known locations.
    3. Corrupts reads with substitution/insertion/deletion errors.
    4. Compares two candidate-generation strategies:
        - Exact k-mer seed baseline
        - MinHash + LSH approximate similarity pre-filter
    5. Optionally verifies candidate windows using banded edit distance.
    6. Outputs CSV files and plots for the report.

This is not intended to replace minimap2. It is a controlled preliminary experiment
that isolates the candidate-generation bottleneck, which is exactly what the report
research question focuses on.

Example:
    python run_experiment.py --reference-length 100000 --num-reads 200 --read-length 1000

Dependencies:
    numpy, pandas, matplotlib
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DNA_ALPHABET = "ACGT"


# -----------------------------------------------------------------------------
# Data generation
# -----------------------------------------------------------------------------

def generate_random_dna(length: int, rng: random.Random) -> str:
    return "".join(rng.choice(DNA_ALPHABET) for _ in range(length))


def generate_repeat_heavy_dna(length: int, rng: random.Random, repeat_fraction: float = 0.3) -> str:
    """Generate a synthetic reference with repeated blocks.

    The repeat-heavy condition is useful because exact short k-mer methods often
    create many candidate regions in repetitive sequences.
    """
    base = generate_random_dna(length, rng)
    ref = list(base)
    repeat_total = int(length * repeat_fraction)
    block_size = 200
    copied = 0
    while copied < repeat_total:
        src = rng.randint(0, max(0, length - block_size - 1))
        dst = rng.randint(0, max(0, length - block_size - 1))
        ref[dst : dst + block_size] = ref[src : src + block_size]
        copied += block_size
    return "".join(ref)


def mutate_read(read: str, error_rate: float, rng: random.Random) -> str:
    """Introduce substitution, insertion, and deletion errors.

    The error model is intentionally simple and transparent for a course report.
    Each original base independently receives an error with probability error_rate.
    When an error occurs, the type is chosen uniformly among substitution,
    insertion, and deletion.
    """
    out: List[str] = []
    for base in read:
        if rng.random() >= error_rate:
            out.append(base)
            continue

        err_type = rng.choice(["sub", "ins", "del"])
        if err_type == "sub":
            choices = [b for b in DNA_ALPHABET if b != base]
            out.append(rng.choice(choices))
        elif err_type == "ins":
            out.append(base)
            out.append(rng.choice(DNA_ALPHABET))
        elif err_type == "del":
            # Skip the base.
            pass
    return "".join(out)


def sample_noisy_reads(
    reference: str,
    num_reads: int,
    read_length: int,
    error_rate: float,
    rng: random.Random,
) -> List[Tuple[str, int]]:
    reads = []
    max_start = len(reference) - read_length
    if max_start < 0:
        raise ValueError("read_length cannot exceed reference length")

    for _ in range(num_reads):
        start = rng.randint(0, max_start)
        clean = reference[start : start + read_length]
        noisy = mutate_read(clean, error_rate, rng)
        reads.append((noisy, start))
    return reads


# -----------------------------------------------------------------------------
# Shared utilities
# -----------------------------------------------------------------------------

def kmers(seq: str, k: int) -> Set[str]:
    if len(seq) < k:
        return set()
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def make_reference_windows(reference: str, window_size: int, step_size: int) -> List[Tuple[int, str]]:
    windows = []
    for start in range(0, len(reference) - window_size + 1, step_size):
        windows.append((start, reference[start : start + window_size]))
    return windows


def overlaps_true_window(candidate_start: int, true_start: int, read_length: int, tolerance: int) -> bool:
    """Return whether a candidate window is close enough to the true origin.

    Candidate generation is considered successful if it includes a window whose
    start is within tolerance bp of the true read origin. In real aligners, this
    would then be verified by downstream alignment.
    """
    return abs(candidate_start - true_start) <= tolerance


def stable_hash_int(text: str, seed: int) -> int:
    digest = hashlib.blake2b(
        text.encode("utf-8"),
        digest_size=8,
        person=(seed.to_bytes(4, byteorder="little", signed=False)),
    ).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


# -----------------------------------------------------------------------------
# Exact k-mer seed baseline
# -----------------------------------------------------------------------------

@dataclass
class ExactKmerIndex:
    k: int
    window_size: int
    step_size: int
    kmer_to_window_ids: Dict[str, Set[int]]
    windows: List[Tuple[int, str]]


def build_exact_kmer_index(reference: str, k: int, window_size: int, step_size: int) -> ExactKmerIndex:
    windows = make_reference_windows(reference, window_size, step_size)
    kmer_to_window_ids: Dict[str, Set[int]] = defaultdict(set)

    for wid, (_start, seq) in enumerate(windows):
        for mer in kmers(seq, k):
            kmer_to_window_ids[mer].add(wid)

    return ExactKmerIndex(
        k=k,
        window_size=window_size,
        step_size=step_size,
        kmer_to_window_ids=kmer_to_window_ids,
        windows=windows,
    )


def query_exact_kmer_index(index: ExactKmerIndex, read: str, min_shared_kmers: int) -> List[int]:
    """Return candidate window ids sharing at least min_shared_kmers with the read."""
    vote_count: Dict[int, int] = defaultdict(int)
    for mer in kmers(read, index.k):
        for wid in index.kmer_to_window_ids.get(mer, []):
            vote_count[wid] += 1
    candidates = [wid for wid, count in vote_count.items() if count >= min_shared_kmers]
    return candidates


# -----------------------------------------------------------------------------
# MinHash + LSH pre-filter
# -----------------------------------------------------------------------------

@dataclass
class MinHashLSHIndex:
    k: int
    sketch_size: int
    bands: int
    rows_per_band: int
    window_size: int
    step_size: int
    seeds: List[int]
    buckets: Dict[Tuple[int, Tuple[int, ...]], Set[int]]
    windows: List[Tuple[int, str]]


def minhash_signature(kmer_set: Set[str], seeds: Sequence[int]) -> Tuple[int, ...]:
    if not kmer_set:
        return tuple([2**64 - 1] * len(seeds))

    signature = []
    for seed in seeds:
        min_hash = min(stable_hash_int(mer, seed) for mer in kmer_set)
        signature.append(min_hash)
    return tuple(signature)


def build_lsh_index(
    reference: str,
    k: int,
    window_size: int,
    step_size: int,
    sketch_size: int,
    bands: int,
    rng: random.Random,
) -> MinHashLSHIndex:
    assert sketch_size % bands == 0, "sketch_size must be divisible by bands"
    rows_per_band = sketch_size // bands
    seeds = [rng.randint(0, 2**32 - 1) for _ in range(sketch_size)]
    windows = make_reference_windows(reference, window_size, step_size)
    buckets: Dict[Tuple[int, Tuple[int, ...]], Set[int]] = defaultdict(set)

    for wid, (_start, seq) in enumerate(windows):
        sig = minhash_signature(kmers(seq, k), seeds)
        for band in range(bands):
            lo = band * rows_per_band
            hi = lo + rows_per_band
            buckets[(band, sig[lo:hi])].add(wid)

    return MinHashLSHIndex(
        k=k,
        sketch_size=sketch_size,
        bands=bands,
        rows_per_band=rows_per_band,
        window_size=window_size,
        step_size=step_size,
        seeds=seeds,
        buckets=buckets,
        windows=windows,
    )


def query_lsh_index(index: MinHashLSHIndex, read: str) -> List[int]:
    sig = minhash_signature(kmers(read, index.k), index.seeds)
    candidates: Set[int] = set()
    for band in range(index.bands):
        lo = band * index.rows_per_band
        hi = lo + index.rows_per_band
        candidates.update(index.buckets.get((band, sig[lo:hi]), set()))
    return list(candidates)


# -----------------------------------------------------------------------------
# Optional verification: banded edit distance
# -----------------------------------------------------------------------------

def banded_edit_distance(a: str, b: str, band: int, max_distance: Optional[int] = None) -> int:
    """Compute edit distance restricted to a diagonal band.

    This is included as a simple verification-stage proxy. For the main report,
    candidate count and recall are the most important measurements because the
    research question isolates the pre-filtering stage.
    """
    n, m = len(a), len(b)
    inf = n + m + 1

    if abs(n - m) > band:
        return inf
    if max_distance is not None and abs(n - m) > max_distance:
        return inf

    prev = {}

    for j in range(0, min(m, band) + 1):
        prev[j] = j

    for i in range(1, n + 1):
        curr = {}
        j_min = max(0, i - band)
        j_max = min(m, i + band)
        row_min = inf

        for j in range(j_min, j_max + 1):
            if j == 0:
                curr[j] = i
                row_min = min(row_min, curr[j])
                continue

            delete_cost = prev.get(j, inf) + 1
            insert_cost = curr.get(j - 1, inf) + 1
            sub_cost = prev.get(j - 1, inf) + (0 if a[i - 1] == b[j - 1] else 1)
            curr[j] = min(delete_cost, insert_cost, sub_cost)
            row_min = min(row_min, curr[j])

        if max_distance is not None and row_min > max_distance:
            return inf

        prev = curr
    return prev.get(m, inf)


# -----------------------------------------------------------------------------
# Experiment runner
# -----------------------------------------------------------------------------

def evaluate_method(
    method_name: str,
    query_fn,
    windows: List[Tuple[int, str]],
    reads: List[Tuple[str, int]],
    read_length: int,
    tolerance: int,
    verify_band: int = 0,
    verify_threshold: Optional[int] = None,
    verify_max_candidates: int = 0,
) -> Dict[str, float]:
    recalls = []
    verified_recalls = []
    candidate_counts = []
    verified_candidate_counts = []
    verification_candidate_counts = []
    query_times = []
    verification_enabled = verify_band > 0
    threshold = verify_threshold if verify_threshold is not None else verify_band

    for read, true_start in reads:
        t0 = time.perf_counter()
        candidate_ids = query_fn(read)
        elapsed = time.perf_counter() - t0

        candidate_starts = [windows[wid][0] for wid in candidate_ids]
        hit = any(overlaps_true_window(cstart, true_start, read_length, tolerance) for cstart in candidate_starts)

        if verification_enabled:
            verified_candidate_ids = []
            verification_candidate_ids = candidate_ids
            if verify_max_candidates > 0:
                verification_candidate_ids = candidate_ids[:verify_max_candidates]

            for wid in verification_candidate_ids:
                _start, window_seq = windows[wid]
                distance = banded_edit_distance(read, window_seq, verify_band, max_distance=threshold)
                if distance <= threshold:
                    verified_candidate_ids.append(wid)

            verified_starts = [windows[wid][0] for wid in verified_candidate_ids]
            verified_hit = any(
                overlaps_true_window(cstart, true_start, read_length, tolerance)
                for cstart in verified_starts
            )
            verified_recalls.append(1.0 if verified_hit else 0.0)
            verified_candidate_counts.append(len(verified_candidate_ids))
            verification_candidate_counts.append(len(verification_candidate_ids))

        recalls.append(1.0 if hit else 0.0)
        candidate_counts.append(len(candidate_ids))
        query_times.append(elapsed)

    avg_candidates = float(np.mean(candidate_counts))
    # A simple proxy for downstream verification work. Banded DP over one candidate
    # costs approximately O(read_length * band_width). Since read_length and band
    # width are fixed here, the number of candidate windows is proportional to
    # verification workload. We report this proxy to connect candidate reduction
    # to expected alignment savings.
    estimated_relative_verification_work = avg_candidates

    return {
        "method": method_name,
        "recall": float(np.mean(recalls)),
        "avg_candidates_per_read": avg_candidates,
        "median_candidates_per_read": float(np.median(candidate_counts)),
        "verified_recall": float(np.mean(verified_recalls)) if verification_enabled else math.nan,
        "avg_verified_candidates_per_read": (
            float(np.mean(verified_candidate_counts)) if verification_enabled else math.nan
        ),
        "median_verified_candidates_per_read": (
            float(np.median(verified_candidate_counts)) if verification_enabled else math.nan
        ),
        "avg_candidates_dp_checked_per_read": (
            float(np.mean(verification_candidate_counts)) if verification_enabled else math.nan
        ),
        "estimated_relative_verification_work": estimated_relative_verification_work,
        "avg_query_time_ms": float(np.mean(query_times) * 1000.0),
        "median_query_time_ms": float(np.median(query_times) * 1000.0),
    }


def add_candidate_reduction_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add LSH-vs-baseline candidate reduction columns for easier reporting."""
    df = df.copy()
    df["candidate_ratio_vs_exact"] = math.nan
    df["candidate_reduction_vs_exact"] = math.nan

    group_cols = ["reference_type", "error_rate"]
    for _, group in df.groupby(group_cols):
        exact_rows = group[group["method"] == "Exact k-mer baseline"]
        if exact_rows.empty:
            continue

        exact_avg = float(exact_rows.iloc[0]["avg_candidates_per_read"])
        if exact_avg == 0:
            continue

        idx = group.index
        ratios = df.loc[idx, "avg_candidates_per_read"] / exact_avg
        df.loc[idx, "candidate_ratio_vs_exact"] = ratios
        df.loc[idx, "candidate_reduction_vs_exact"] = 1.0 - ratios

    return df


def run_experiment(args: argparse.Namespace) -> pd.DataFrame:
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    all_rows: List[Dict[str, float]] = []

    for ref_type in args.reference_types:
        print(f"\n[Reference] {ref_type}")
        if ref_type == "random":
            reference = generate_random_dna(args.reference_length, rng)
        elif ref_type == "repeat":
            reference = generate_repeat_heavy_dna(args.reference_length, rng, repeat_fraction=args.repeat_fraction)
        else:
            raise ValueError(f"Unknown reference type: {ref_type}")

        print("Building exact k-mer index...")
        exact_index = build_exact_kmer_index(
            reference=reference,
            k=args.exact_k,
            window_size=args.window_size,
            step_size=args.step_size,
        )

        print("Building MinHash-LSH index...")
        lsh_index = build_lsh_index(
            reference=reference,
            k=args.lsh_k,
            window_size=args.window_size,
            step_size=args.step_size,
            sketch_size=args.sketch_size,
            bands=args.bands,
            rng=rng,
        )

        for error_rate in args.error_rates:
            print(f"  Error rate: {error_rate:.2f}")
            reads = sample_noisy_reads(
                reference=reference,
                num_reads=args.num_reads,
                read_length=args.read_length,
                error_rate=error_rate,
                rng=rng,
            )

            exact_metrics = evaluate_method(
                method_name="Exact k-mer baseline",
                query_fn=lambda read: query_exact_kmer_index(exact_index, read, args.min_shared_kmers),
                windows=exact_index.windows,
                reads=reads,
                read_length=args.read_length,
                tolerance=args.tolerance,
                verify_band=args.verify_band,
                verify_threshold=args.verify_threshold,
                verify_max_candidates=args.verify_max_candidates,
            )
            exact_metrics.update({"reference_type": ref_type, "error_rate": error_rate})
            all_rows.append(exact_metrics)

            lsh_metrics = evaluate_method(
                method_name="MinHash-LSH pre-filter",
                query_fn=lambda read: query_lsh_index(lsh_index, read),
                windows=lsh_index.windows,
                reads=reads,
                read_length=args.read_length,
                tolerance=args.tolerance,
                verify_band=args.verify_band,
                verify_threshold=args.verify_threshold,
                verify_max_candidates=args.verify_max_candidates,
            )
            lsh_metrics.update({"reference_type": ref_type, "error_rate": error_rate})
            all_rows.append(lsh_metrics)

    return add_candidate_reduction_columns(pd.DataFrame(all_rows))


def plot_results(df: pd.DataFrame, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    for ref_type in sorted(df["reference_type"].unique()):
        sub = df[df["reference_type"] == ref_type]

        # Plot 1: recall vs error rate
        plt.figure(figsize=(7, 5))
        for method in sorted(sub["method"].unique()):
            m = sub[sub["method"] == method].sort_values("error_rate")
            plt.plot(m["error_rate"], m["recall"], marker="o", label=method)
        plt.xlabel("Simulated error rate")
        plt.ylabel("Candidate recall")
        plt.title(f"Recall vs error rate ({ref_type} reference)")
        plt.ylim(0, 1.05)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"recall_vs_error_{ref_type}.png"), dpi=200)
        plt.close()

        # Plot 2: candidates per read vs error rate
        plt.figure(figsize=(7, 5))
        for method in sorted(sub["method"].unique()):
            m = sub[sub["method"] == method].sort_values("error_rate")
            plt.plot(m["error_rate"], m["avg_candidates_per_read"], marker="o", label=method)
        plt.xlabel("Simulated error rate")
        plt.ylabel("Average candidate windows per read")
        plt.title(f"Candidate count vs error rate ({ref_type} reference)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"candidates_vs_error_{ref_type}.png"), dpi=200)
        plt.close()

        # Plot 3: query time vs error rate
        plt.figure(figsize=(7, 5))
        for method in sorted(sub["method"].unique()):
            m = sub[sub["method"] == method].sort_values("error_rate")
            plt.plot(m["error_rate"], m["avg_query_time_ms"], marker="o", label=method)
        plt.xlabel("Simulated error rate")
        plt.ylabel("Average query time per read (ms)")
        plt.title(f"Query time vs error rate ({ref_type} reference)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"query_time_vs_error_{ref_type}.png"), dpi=200)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LSH vs exact k-mer candidate-generation experiment")

    parser.add_argument("--reference-length", type=int, default=100_000)
    parser.add_argument("--reference-types", nargs="+", default=["random", "repeat"], choices=["random", "repeat"])
    parser.add_argument("--repeat-fraction", type=float, default=0.3)

    parser.add_argument("--num-reads", type=int, default=200)
    parser.add_argument("--read-length", type=int, default=1000)
    parser.add_argument("--error-rates", nargs="+", type=float, default=[0.05, 0.10, 0.15])

    parser.add_argument("--window-size", type=int, default=1000)
    parser.add_argument("--step-size", type=int, default=100)
    parser.add_argument("--tolerance", type=int, default=200)

    parser.add_argument("--exact-k", type=int, default=11)
    parser.add_argument("--min-shared-kmers", type=int, default=2)

    parser.add_argument("--lsh-k", type=int, default=7)
    parser.add_argument("--sketch-size", type=int, default=64)
    parser.add_argument("--bands", type=int, default=32)

    parser.add_argument(
        "--verify-band",
        type=int,
        default=0,
        help="Run optional banded edit-distance verification with this band width. Use 0 to disable.",
    )
    parser.add_argument(
        "--verify-threshold",
        type=int,
        default=None,
        help="Maximum banded edit distance for a candidate to pass verification. Defaults to --verify-band.",
    )
    parser.add_argument(
        "--verify-max-candidates",
        type=int,
        default=0,
        help=(
            "Only DP-check the first N candidates per read when verification is enabled. "
            "Use 0 to verify all candidates."
        ),
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.verify_band < 0:
        raise ValueError("--verify-band must be non-negative")
    if args.verify_threshold is not None and args.verify_threshold < 0:
        raise ValueError("--verify-threshold must be non-negative")
    if args.verify_max_candidates < 0:
        raise ValueError("--verify-max-candidates must be non-negative")

    os.makedirs(args.output_dir, exist_ok=True)

    print("Running preliminary candidate-generation experiment...")
    print(args)
    df = run_experiment(args)

    csv_path = os.path.join(args.output_dir, "results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved results to {csv_path}")
    print(df.to_string(index=False))

    plot_results(df, args.output_dir)
    print(f"Saved plots to {args.output_dir}")


if __name__ == "__main__":
    main()
