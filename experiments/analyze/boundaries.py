"""How the original BERT and the two fine-tuned versions draw the edges of addresses and e-mails.

    uv run python experiments/analyze/boundaries.py

Question 3, label conventions. ai4privacy, the fine-tuning data, marks only the building number
and the street as an address (city, zip code and flat number are other labels), and none of its
e-mails has a dot before the @. This script shows what the models learned from that: for every
gold address and e-mail of each clean test set (comparison A), it records what the detections
with the same label do to it, after the same clean-up as the scores (benchmark/spans.py):

- exact: one detection with the same start and end;
- shorter: one detection, inside the gold value but not all of it;
- split: two detections or more, so the value is cut into pieces;
- longer: one detection that goes past an edge of the gold value;
- other label: no detection with the label, but one with another label overlaps the value;
- missed: no detection overlaps the value.

E-mails are also counted apart when their local part has a dot (first.last@...). The original
BERT is one run; each fine-tuned version is three (seeds), and its share is the mean of their
shares. Writes results/analysis/boundaries.json and boundaries.md; quotes no dataset text.
"""

import json
import statistics
from collections import Counter

from benchmark.data import ANALYSIS_DIR, TEST_DIR, find_predictions, read_jsonl, read_predictions
from benchmark.names import DATASET_NAMES, FINE_TUNED
from benchmark.spans import normalize_spans

LABELS = ("ADDRESS", "EMAIL")
CASES = ("exact", "shorter", "split", "longer", "other label", "missed")
MODELS = {"bert": ("bert",)} | FINE_TUNED  # model -> its runs
MODEL_NAMES = {"bert": "BERT (original)", "bert-clean": "(a) clean", "bert-noisy": "(b) clean+noisy"}


def case(gold, found) -> str:
    """What the detections of one example do to one gold span (see the docstring)."""
    overlap = [s for s in found if s.start < gold.end and gold.start < s.end]
    same = [s for s in overlap if s.label == gold.label]
    if not same:
        return "other label" if overlap else "missed"
    if len(same) > 1:
        return "split"
    s = same[0]
    if (s.start, s.end) == (gold.start, gold.end):
        return "exact"
    return "shorter" if gold.start <= s.start and s.end <= gold.end else "longer"


def groups(text: str, gold) -> list[str]:
    """The groups a gold span is counted in: its label, and for e-mails with a dotted local part,
    also "EMAIL with a dot"."""
    out = [gold.label]
    if gold.label == "EMAIL" and "." in text[gold.start:gold.end].split("@")[0]:
        out.append("EMAIL with a dot")
    return out


def count_run(examples, predictions) -> dict[str, Counter]:
    counts = {}
    for ex in examples:
        found = normalize_spans(ex.text, predictions[ex.id])
        for gold in ex.spans:
            if gold.label not in LABELS:
                continue
            for group in groups(ex.text, gold):
                counts.setdefault(group, Counter())[case(gold, found)] += 1
    return counts


def main() -> None:
    results = {}
    for dataset in DATASET_NAMES:
        examples = read_jsonl(TEST_DIR / f"{dataset}_clean.jsonl")
        for model, runs in MODELS.items():
            per_run = [count_run(examples, read_predictions(find_predictions(run, dataset, "clean"))) for run in runs]
            for group in sorted({g for counts in per_run for g in counts}):
                totals = [sum(counts[group].values()) for counts in per_run]
                assert len(set(totals)) == 1, (dataset, model, group, totals)  # the same gold for every run
                results.setdefault(dataset, {}).setdefault(group, {})[model] = {
                    "gold": totals[0],
                    "share": {c: statistics.mean(counts[group][c] / totals[0] for counts in per_run) for c in CASES},
                    "runs": {run: dict(counts[group]) for run, counts in zip(runs, per_run)},
                }

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    (ANALYSIS_DIR / "boundaries.json").write_text(json.dumps(results, indent=1) + "\n")
    lines = ["# Edges of addresses and e-mails (question 3, label conventions)", "",
             "Share of the gold values of each clean test set (comparison A) by what the detections with the same "
             "label do to them; fine-tuned versions: mean of three seeds. See experiments/analyze/boundaries.py.", ""]
    for dataset, by_group in results.items():
        for group, by_model in by_group.items():
            gold = next(iter(by_model.values()))["gold"]
            lines += [f"## {DATASET_NAMES[dataset]}, {group} ({gold} gold values)", "",
                      "| Model | " + " | ".join(CASES) + " |", "|---|" + "---:|" * len(CASES)]
            for model, r in by_model.items():
                lines.append(f"| {MODEL_NAMES[model]} | " + " | ".join(f"{100 * r['share'][c]:.1f}%" for c in CASES) + " |")
            lines.append("")
    (ANALYSIS_DIR / "boundaries.md").write_text("\n".join(lines))
    print(f"wrote {ANALYSIS_DIR / 'boundaries.json'} and boundaries.md")


if __name__ == "__main__":
    main()
