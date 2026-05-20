# LSH + Banded DP Preliminary Experiment

This repository contains a small, reproducible experiment for the COMP8460 Assignment 2.2 topic:

**A Hybrid Locality-Sensitive Hashing and Banded Dynamic Programming Architecture for High-Error Long-Read Alignment**

The goal is not to build a production aligner. The goal is to isolate the **candidate-generation bottleneck** and compare:

1. an exact k-mer seed baseline, and  
2. a MinHash-LSH approximate similarity pre-filter.

The experiment generates synthetic DNA references, simulates noisy long reads with substitution/insertion/deletion errors, and measures whether the true source region is retained in the candidate set.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python run_experiment.py --reference-length 100000 --num-reads 200 --read-length 1000
```

Optional verification-stage smoke test:

```bash
python run_experiment.py --reference-length 100000 --num-reads 20 --read-length 1000 --verify-band 200 --verify-threshold 200 --verify-max-candidates 10 --output-dir outputs_verify_smoke
```

Full verification with `--verify-band 200` is intentionally slow in pure Python because it runs banded dynamic programming on every candidate window. Use the default run for the main candidate-generation results, and use the verification smoke test only as supporting evidence that the downstream DP filter is wired correctly.

Outputs are written to `outputs/`:

- `results.csv`
- `recall_vs_error_random.png`
- `candidates_vs_error_random.png`
- `query_time_vs_error_random.png`
- `recall_vs_error_repeat.png`
- `candidates_vs_error_repeat.png`
- `query_time_vs_error_repeat.png`

## Suggested report wording

This experiment isolates the pre-filtering phase of long-read alignment. A candidate generator is successful if it returns at least one reference window whose start coordinate lies within a fixed tolerance of the true simulated read origin. We compare exact k-mer lookup against a MinHash-LSH index under 5%, 10%, and 15% simulated error rates. The main metrics are candidate recall, average candidate windows per read, candidate reduction relative to the exact baseline, estimated relative verification work, and average query time. Because this is an unoptimised Python prototype, query time should be interpreted cautiously. The cleaner measure for the research question is the reduction in candidate windows, which estimates the downstream banded-DP workload. If optional verification is enabled, the script also reports how many candidates survive a simple banded edit-distance filter.

The current prototype should be described as testing a recall-specificity trade-off rather than as a production aligner. If MinHash-LSH reduces candidates but has higher raw query time, the correct conclusion is that it reduces expected downstream verification work while leaving implementation-level query optimisation as future work.

## Parameters worth tuning

- `--exact-k`: exact seed length for the baseline. The default is deliberately short to model sensitivity-preserving exact seeding under noisy reads.
- `--min-shared-kmers`: number of shared exact k-mers required to keep a candidate window.
- `--lsh-k`: k-mer length used to build MinHash sketches. The default is shorter than exact-k because MinHash compares sets rather than requiring a single exact anchor.
- `--sketch-size`: number of MinHash values.
- `--bands`: number of LSH bands.
- `--step-size`: distance between adjacent reference windows.
- `--verify-band`: optional band width for the banded edit-distance verification stage. The default `0` disables this slower check.
- `--verify-threshold`: maximum banded edit distance for a candidate to pass verification. By default, this is the same as `--verify-band`.
- `--verify-max-candidates`: optional cap on how many candidates per read are checked by DP. This is useful for a quick verification-stage smoke test.

For the written report, keep one main setting fixed and optionally include a small sensitivity analysis over `--bands`, `--sketch-size`, or `--lsh-k`. The useful tuning target is high recall at 15% error while still keeping candidate counts below the exact k-mer baseline, especially on the repeat-heavy reference.

## AI Use Statement

AI assistance(ChatGPT) was used to help refine the experimental code structure, interpret the generated results and improve the written explanation.
