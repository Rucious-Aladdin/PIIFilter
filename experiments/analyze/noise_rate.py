"""How the scores fall as the amount of noise grows (question 2, analysis).

    # 1. the noisy copies at the new rates (mixed noise; seed and source as in the benchmark)
    for r in 0.05 0.20 0.30; do
      uv run python experiments/prepare/make_noisy.py --kinds mixed --rate $r --out data/analysis/noise_rate/r$r
    done
    # 2. every model on them (and the same for presidio, gliner and each fine-tuned run)
    uv run python experiments/run/run_benchmark.py bert --versions noisy_mixed \\
      --test-dir data/analysis/noise_rate/r0.20 --out data/analysis/noise_rate/r0.20/predictions
    # 3. the scores
    uv run python experiments/analyze/noise_rate.py

The benchmark's noisy copies have 0.1 edit per word. This script adds copies with mixed noise
at 0.05, 0.20 and 0.30 edits per word (git-ignored, in data/analysis/noise_rate/) and scores
every model at each rate: 0 is the clean test set, 0.1 the benchmark's noisy_mixed copy.
Comparison A (all labels), micro scores. The fine-tuned versions are the mean of their three
seeds, as in significance_noise.py, whose numbers this script repeats at rates 0 and 0.1.

Intervals: paired cluster bootstrap (10,000 draws, seed 0) on the clusters of the clean test
set, every rate and model on the same draws. For each rate the script also gives the change
from the clean test set (score at that rate minus clean score) with its interval, and two gaps
at each rate, with their intervals (not tested): BERT minus GLiNER, and (b) clean + noisy minus
(a) clean. Writes results/analysis/noise_rate.json and noise_rate.md.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmark import names
from benchmark.analysis import bootstrap_totals, cluster_ids, example_counts, interval, per_cluster, scores
from benchmark.data import ANALYSIS_DIR, PRED_DIR, ROOT, SOURCES, TEST_DIR, find_predictions, read_jsonl, read_predictions
from benchmark.scoring import fmt

DRAWS = 10_000
NEW_DIR = ROOT / "data" / "analysis" / "noise_rate"
RATES = [0.0, 0.05, 0.1, 0.2, 0.3]
METRICS = ["precision", "recall", "f1", "f2", "leak_rate"]
GAPS = {"bert - gliner": ("bert", "gliner"), "bert-noisy - bert-clean": ("bert-noisy", "bert-clean")}
MODELS = {d: [d] for d in names.DETECTORS} | {v: list(runs) for v, runs in names.FINE_TUNED.items()}
RUNS = [run for runs in MODELS.values() for run in runs]


def sources(dataset: str, rate: float) -> tuple[Path, Path]:
    """The test set of a rate and the folder of its predictions."""
    if rate == 0.0:
        return TEST_DIR / f"{dataset}_clean.jsonl", PRED_DIR
    if rate == 0.1:
        return TEST_DIR / f"{dataset}_noisy_mixed.jsonl", PRED_DIR
    folder = NEW_DIR / f"r{rate:.2f}"
    return folder / f"{dataset}_noisy_mixed.jsonl", folder / "predictions"


def model_scores(totals: np.ndarray, model: str) -> dict[str, np.ndarray]:
    """Scores of a model from totals (..., runs, 4): the mean over its runs (training seeds)."""
    idx = [RUNS.index(run) for run in MODELS[model]]
    return {m: np.nanmean(v, axis=-1) for m, v in scores(totals[..., idx, :]).items()}


def analyse(dataset: str) -> dict:
    clean = read_jsonl(TEST_DIR / f"{dataset}_clean.jsonl")
    ids = [ex.id for ex in clean]
    clusters = cluster_ids(clean)
    labels = json.loads((TEST_DIR / f"{dataset}_clean.meta.json").read_text())["labels"]
    counts = np.zeros((len(clean), len(RATES), len(RUNS), 4), dtype=np.int64)
    for i, rate in enumerate(RATES):
        path, root = sources(dataset, rate)
        examples = read_jsonl(path)
        assert [ex.id for ex in examples] == ids, f"{path}: not the examples of the clean test set"
        version = "clean" if rate == 0.0 else "noisy_mixed"
        for r, run in enumerate(RUNS):
            predictions = read_predictions(find_predictions(run, dataset, version, root))
            counts[:, i, r] = example_counts(examples, predictions, labels).sum(axis=1)  # micro over labels
    print(f"{dataset}: counted, drawing ...", flush=True)
    by_cluster = per_cluster(counts, clusters)
    point = by_cluster.sum(axis=0)  # (rates, runs, 4)
    draws = bootstrap_totals(by_cluster, DRAWS, seed=0)  # (draws, rates, runs, 4)
    out = {"clusters": int(clusters.max() + 1), "scores": {}, "change": {}, "gap": {}}
    pts = {model: model_scores(point, model) for model in MODELS}
    drs = {model: model_scores(draws, model) for model in MODELS}
    for model in MODELS:
        pt, dr = pts[model], drs[model]
        out["scores"][model] = {str(rate): {m: [float(pt[m][i]), *interval(dr[m][:, i])] for m in METRICS}
                                for i, rate in enumerate(RATES)}
        out["change"][model] = {str(rate): {m: [float(pt[m][i] - pt[m][0]), *interval(dr[m][:, i] - dr[m][:, 0])]
                                            for m in METRICS}
                                for i, rate in enumerate(RATES[1:], start=1)}
    for gap, (a, b) in GAPS.items():
        out["gap"][gap] = {str(rate): {m: [float(pts[a][m][i] - pts[b][m][i]), *interval(drs[a][m][:, i] - drs[b][m][:, i])]
                                       for m in ("f2", "leak_rate")}
                           for i, rate in enumerate(RATES)}
    return out


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    datasets = list(SOURCES)
    with ProcessPoolExecutor(len(datasets)) as pool:
        results = dict(zip(datasets, pool.map(analyse, datasets)))

    lines = ["# Scores as the amount of noise grows (mixed noise, comparison A)", "",
             f"Rate: edits per word (0: clean test set; 0.1: the benchmark's noisy_mixed copy). Micro scores, "
             f"paired cluster bootstrap ({DRAWS} draws, seed 0) on the clusters of the clean test set. "
             "Fine-tuned BERT: mean of the three training seeds.", ""]
    for metric, name in (("f2", "micro F2"), ("leak_rate", "leak rate"), ("recall", "recall"), ("precision", "precision")):
        lines += [f"## {name} [95% CI]", "", "| Dataset | Model | " + " | ".join(f"{r:g}" for r in RATES) + " |",
                  "|---|---|" + "---|" * len(RATES)]
        for dataset, r in results.items():
            for model, by_rate in r["scores"].items():
                lines.append(f"| {dataset} | {model} | " + " | ".join(fmt(m[metric][0], m[metric][1:]) for m in by_rate.values()) + " |")
        lines.append("")
    for metric, name in (("f2", "micro F2"), ("leak_rate", "leak rate")):
        lines += [f"## Change from the clean test set, {name} [95% CI]", "",
                  "| Dataset | Model | " + " | ".join(f"{r:g}" for r in RATES[1:]) + " |", "|---|---|" + "---|" * (len(RATES) - 1)]
        for dataset, r in results.items():
            for model, by_rate in r["change"].items():
                lines.append(f"| {dataset} | {model} | " + " | ".join(fmt(m[metric][0], m[metric][1:]) for m in by_rate.values()) + " |")
        lines.append("")

    for metric, name in (("f2", "micro F2"), ("leak_rate", "leak rate")):
        lines += [f"## Gaps between two models, {name} [95% CI] (not tested)", "",
                  "| Dataset | Gap | " + " | ".join(f"{r:g}" for r in RATES) + " |", "|---|---|" + "---|" * len(RATES)]
        for dataset, r in results.items():
            for gap, by_rate in r["gap"].items():
                lines.append(f"| {dataset} | {gap} | " + " | ".join(fmt(m[metric][0], m[metric][1:]) for m in by_rate.values()) + " |")
        lines.append("")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    (ANALYSIS_DIR / "noise_rate.json").write_text(json.dumps({"rates": RATES, "results": results}, indent=1) + "\n")
    (ANALYSIS_DIR / "noise_rate.md").write_text("\n".join(lines) + "\n")
    print(f"Saved to {ANALYSIS_DIR / 'noise_rate.md'} and .json")


if __name__ == "__main__":
    main()
