"""Tables and the figure that only the paper uses, written to docs/paper/tables/.

    uv run python experiments/report/paper_tables.py

The tables shared with the results PDF come from experiments/report/results_tables.py
(run it with --out docs/paper/tables). This script adds:

- per_label.tex: micro F2 per label on the clean test sets (comparison A), for the three
  detectors and the two fine-tuned versions (mean of their seeds), from results/scores.json;
- noise_bars.tex: a TikZ bar chart of the change of F2 on each noisy copy (comparison A), for
  the three detectors, from results/analysis/significance_noise.json; changes that are not
  established are drawn faint.

The final slides use the same figure in their colors:

    uv run python experiments/report/paper_tables.py --slides
"""

import argparse
import json
import statistics

from benchmark.data import ANALYSIS_DIR, ROOT, SOURCES
from benchmark.names import DATASET_NAMES, DETECTOR_NAMES, DETECTORS, FINE_TUNED, NOISE_COPIES

OUT = ROOT / "docs" / "paper" / "tables"
SLIDES_OUT = ROOT / "docs" / "presentation" / "final" / "tex" / "generated"
LABELS = ["NAME", "EMAIL", "PHONE", "ADDRESS", "DATE_OF_BIRTH", "CARD_NUMBER"]
LABEL_HEADS = {"NAME": "Name", "EMAIL": "E-mail", "PHONE": "Phone", "ADDRESS": "Address",
               "DATE_OF_BIRTH": "Birth date", "CARD_NUMBER": "Card"}
MODEL_NAMES = DETECTOR_NAMES | {"bert-clean": r"\mFTclean", "bert-noisy": r"\mFTnoisy"}
COLORS = {"presidio": "black!35", "bert": "black!70", "gliner": "red!70!black"}
SLIDE_COLORS = {"presidio": "softgray!60", "bert": "ink", "gliner": "postechred"}  # defined by the slides' theme


def write(name: str, lines: list[str], out=OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / name}.tex")


def per_label_table() -> None:
    scores = {(r["detector"], r["dataset"], r["version"]): r["scores"]["per_label"]
              for r in json.loads((ROOT / "results" / "scores.json").read_text())}

    def f2(model: str, dataset: str, label: str) -> float | None:
        runs = FINE_TUNED.get(model, (model,))
        values = [scores[(run, dataset, "clean")].get(label, {}).get("f2") for run in runs]
        return None if None in values else statistics.mean(values)

    lines = [r"\begin{tabular}{ll" + "r" * len(LABELS) + "}", r"\toprule",
             r"\hDataset & \hModel & " + " & ".join(LABEL_HEADS[label] for label in LABELS) + r" \\", r"\midrule"]
    for k, dataset in enumerate(SOURCES):
        for j, model in enumerate(list(DETECTORS) + list(FINE_TUNED)):
            if model == "bert-clean":
                lines.append(r"\cmidrule(l){2-" + str(2 + len(LABELS)) + "}")
            cells = [("--" if (v := f2(model, dataset, label)) is None else f"{v:.2f}") for label in LABELS]
            lines.append(f"{DATASET_NAMES[dataset] if j == 0 else ''} & {MODEL_NAMES[model]} & " + " & ".join(cells) + r" \\")
        if k < len(SOURCES) - 1:
            lines.append(r"\midrule")
    write("per_label", lines + [r"\bottomrule", r"\end{tabular}"])


def noise_bars(colors: dict = COLORS, out=OUT) -> None:
    tests = {(t["dataset"], t["model"], t["version"]): t for t in json.loads(
        (ANALYSIS_DIR / "significance_noise.json").read_text())["tests"]
        if (t["family"], t["comparison"], t["metric"]) == ("q2_change", "A", "f2")}
    bar, gap = 0.16, 0.14  # cm
    group = len(DETECTORS) * bar + gap
    panel = len(NOISE_COPIES) * group + 0.5
    scale = 20  # cm per unit of F2: a drop of 0.10 is 2 cm
    lines = [r"\begin{tikzpicture}[font=\scriptsize]"]
    for p, dataset in enumerate(SOURCES):
        x0, x1 = p * panel, p * panel + panel - 0.5
        lines.append(rf"\node[anchor=south] at ({(x0 + x1) / 2:.2f},1.0) {{\small {DATASET_NAMES[dataset]}}};")
        for tick in (0.05, 0.10):
            y = -tick * scale
            lines.append(rf"\draw[black!15] ({x0:.2f},{y:.2f}) -- ({x1:.2f},{y:.2f});")
            if p == 0:
                lines.append(rf"\node[anchor=east, text=black!60] at ({x0:.2f},{y:.2f}) {{$-${tick:.2f}}};")
        lines.append(rf"\draw[black!50] ({x0:.2f},0) -- ({x1:.2f},0);")
        for k, kind in enumerate(NOISE_COPIES):
            kx = x0 + 0.05 + k * group
            for d, detector in enumerate(DETECTORS):
                t = tests[(dataset, detector, f"noisy_{kind}")]
                faint = t["verdict"] not in ("worse on noisy", "better on noisy")
                color = colors[detector] + (", fill opacity=0.3" if faint else "")
                x = kx + d * bar
                lines.append(rf"\fill[{color}] ({x:.3f},0) rectangle ({x + bar:.3f},{t['difference'] * scale:.3f});")
            lines.append(rf"\node[anchor=south west, rotate=40, inner sep=1pt] at ({kx + 0.05:.3f},0.03) {{{kind}}};")
    y = -0.12 * scale - 0.45
    for d, detector in enumerate(DETECTORS):
        x = 1.2 + d * 2.2
        lines.append(rf"\fill[{colors[detector]}] ({x:.2f},{y - 0.1:.2f}) rectangle ({x + 0.25:.2f},{y + 0.1:.2f});")
        lines.append(rf"\node[anchor=west] at ({x + 0.3:.2f},{y:.2f}) {{{DETECTOR_NAMES[detector]}}};")
    lines.append(rf"\node[anchor=west, text=black!60] at ({1.2 + 3 * 2.2:.2f},{y:.2f}) {{faint: change not established}};")
    lines.append(r"\end{tikzpicture}")
    write("noise_bars", lines, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", action="store_true", help=f"write the figure for the slides ({SLIDES_OUT.relative_to(ROOT)})")
    if parser.parse_args().slides:
        noise_bars(SLIDE_COLORS, SLIDES_OUT)
        return
    per_label_table()
    noise_bars()


if __name__ == "__main__":
    main()
