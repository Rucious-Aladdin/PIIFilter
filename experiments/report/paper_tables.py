"""Tables and the figure that only the paper uses, written to docs/paper/tables/.

    uv run python experiments/report/paper_tables.py

The tables shared with the results PDF come from experiments/report/results_tables.py
(run it with --out docs/paper/tables). This script adds:

- per_label.tex: micro F2 per label on the clean test sets (comparison A), for the three
  detectors and the two fine-tuned versions (mean of their seeds), from results/scores.json;
- noise_bars.tex: a TikZ bar chart of the change of F2 on each noisy copy (comparison A), for
  the three detectors, from results/analysis/significance_noise.json; changes that are not
  established are drawn faint;
- q1_a_to_b.tex and q1_b_to_b_dates.tex: the micro F2 of the three detectors on clean text from
  comparison A to B, and from B to B-dates (see q1_bars below).

The final slides use the same figure in their colors:

    uv run python experiments/report/paper_tables.py --slides

--slides also writes q1_a_to_b.tex (comparison A outlined, B filled) and q1_b_to_b_dates.tex (B
outlined, B-dates filled) in the slides' colors: TikZ bar charts of the micro F2 of the three
detectors on clean text, from results/analysis/significance.json; a detector established as
better than both others has its value in bold. For question 3 it writes, from
results/analysis/significance_noise.json (comparison A, fine-tuned versions: mean of three seeds):

- q3_bars.tex: the micro F2 of the two fine-tuned versions on the clean and the mixed test sets,
  (a) clean outlined and (b) clean + noisy filled, the established better one in bold;
- q3_kinds.tex: a table of the same scores on every noisy copy, the established better one in red.
"""

import argparse
import json
import statistics

from benchmark.data import ANALYSIS_DIR, ROOT, SOURCES
from benchmark.names import DATASET_NAMES, DETECTOR_NAMES, DETECTORS, FINE_TUNED, NOISE_COPIES, VERSIONS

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


def paired_bars(panels: list, legend: tuple[str, str], name: str, out=SLIDES_OUT, scale: float = 3,
                title_gap: float = 0.1, group_caption: str | None = None) -> None:
    """A TikZ bar chart of F2 values in pairs: in each group, the first value as an outlined bar and
    the second as a filled bar, `legend` naming each. `panels` is a list of (title, groups), every
    panel with as many groups; a group is (label, color, (first, second), (bold first, bold second)).
    The panel titles stand `title_gap` cm above the line of 1.00; `group_caption`, if any, names the
    group labels, to the left of those of the first panel."""
    bar, inner, gap = 0.40, 0.14, 0.28  # cm
    group = 2 * bar + inner
    groups = len(panels[0][1])
    panel = groups * group + (groups - 1) * gap
    space = 0.5  # between panels; scale: cm per unit of F2
    lines = [r"\begin{tikzpicture}[font=\scriptsize]"]
    for p, (title, bars) in enumerate(panels):
        x0 = p * (panel + space)
        x1 = x0 + panel
        lines.append(rf"\node[anchor=south] at ({(x0 + x1) / 2:.2f},{scale + title_gap:.2f}) {{\small {title}}};")
        for tick in (0.25, 0.50, 0.75, 1.00):
            lines.append(rf"\draw[black!15] ({x0 - 0.1:.2f},{tick * scale:.2f}) -- ({x1 + 0.1:.2f},{tick * scale:.2f});")
            if p == 0:
                lines.append(rf"\node[anchor=east, text=black!60] at ({x0 - 0.1:.2f},{tick * scale:.2f}) {{{tick:.2f}}};")
        lines.append(rf"\draw[black!50] ({x0 - 0.1:.2f},0) -- ({x1 + 0.1:.2f},0);")
        for g, (label, color, values, bold) in enumerate(bars):
            x = x0 + g * (group + gap)
            for k, value in enumerate(values):  # outlined, then filled
                xb = x + k * (bar + inner)
                if k == 0:
                    lines.append(rf"\draw[{color}, line width=0.8pt] ({xb + 0.02:.3f},0) rectangle ({xb + bar - 0.02:.3f},{value * scale:.3f});")
                else:
                    lines.append(rf"\fill[{color}] ({xb:.3f},0) rectangle ({xb + bar:.3f},{value * scale:.3f});")
                text = rf"\textbf{{{value:.2f}}}" if bold[k] else f"{value:.2f}"
                style = "text=black!55, font=\\tiny" if k == 0 else "text=black"  # the outlined value is smaller
                lines.append(rf"\node[anchor=south, inner sep=1.5pt, {style}] at ({xb + bar / 2:.3f},{value * scale:.3f}) {{{text}}};")
            lines.append(rf"\node[anchor=north, text=black!70] at ({x + group / 2:.3f},-0.05) {{{label}}};")
        if p == 0 and group_caption:
            lines.append(rf"\node[anchor=north east, text=black!50] at ({x0 - 0.1:.2f},-0.05) {{{group_caption}}};")
    char = 0.125  # cm per character of the legend, about
    second = 0.32 + char * len(legend[0]) + 0.6  # where the second item starts
    y, x = -0.65, (len(panels) * (panel + space) - space - second - 0.3 - char * len(legend[1])) / 2
    lines.append(rf"\draw[black!60, line width=0.8pt] ({x + 0.02:.2f},{y - 0.1:.2f}) rectangle ({x + 0.27:.2f},{y + 0.1:.2f});")
    lines.append(rf"\node[anchor=west] at ({x + 0.32:.2f},{y:.2f}) {{{legend[0]}}};")
    lines.append(rf"\fill[black!60] ({x + second:.2f},{y - 0.1:.2f}) rectangle ({x + second + 0.25:.2f},{y + 0.1:.2f});")
    lines.append(rf"\node[anchor=west] at ({x + second + 0.3:.2f},{y:.2f}) {{{legend[1]}}};")
    lines.append(r"\end{tikzpicture}")
    write(name, lines, out)


def q1_bars(versions: tuple[str, str], legend: tuple[str, str], name: str,
            colors: dict = SLIDE_COLORS, out=SLIDES_OUT, scale: float = 3) -> None:
    """Micro F2 of the three detectors on clean text in two comparisons of question 1 (A, A-dates,
    B or B-dates): the first as outlined bars, the second as filled bars, `legend` naming each."""
    sig = json.loads((ANALYSIS_DIR / "significance.json").read_text())
    verdicts = {(t["comparison"], t["dataset"], frozenset(t["pair"])): t["verdict"] for t in sig["tests"]
                if t["comparison"] in versions and t["metric"] == "f2"}

    def f2(version: str, dataset: str, detector: str) -> float:
        return sig["scores"][f"{version}/{dataset}"]["detectors"][detector]["micro"]["f2"][0]

    def best(version: str, dataset: str) -> str | None:  # the detector established as better than both others
        for d in DETECTORS:
            if all(verdicts[(version, dataset, frozenset((d, o)))] == f"{d} better" for o in DETECTORS if o != d):
                return d
        return None

    panels = []
    for dataset in SOURCES:
        winners = [best(version, dataset) for version in versions]
        panels.append((DATASET_NAMES[dataset], [
            (DETECTOR_NAMES[d], colors[d], tuple(f2(v, dataset, d) for v in versions),
             tuple(d == w for w in winners)) for d in DETECTORS]))
    paired_bars(panels, legend, name, out, scale)


def q3_scores() -> tuple[dict, dict]:
    """Micro F2 of the fine-tuned versions in comparison A, {(model, dataset, version): f2}, and
    the version established as better on each test set, {(dataset, version): model or None}."""
    sig = json.loads((ANALYSIS_DIR / "significance_noise.json").read_text())
    f2 = {(model, dataset, version): sig["scores"][f"A/{dataset}"]["models"][model][version]["f2"][0]
          for model in FINE_TUNED for dataset in SOURCES for version in VERSIONS}
    better = {"noisy-trained better": "bert-noisy", "clean-trained better": "bert-clean"}
    best = {(t["dataset"], t["version"]): better.get(t["verdict"]) for t in sig["tests"]
            if (t["family"], t["comparison"], t["metric"]) == ("q3_difference", "A", "f2")}
    return f2, best


def q3_figures(out=SLIDES_OUT, colors: dict = SLIDE_COLORS, scale: float = 2.3) -> None:
    """The chart of question 3 (clean and mixed) and the table of every noisy copy, for the slides."""
    f2, best = q3_scores()
    models = tuple(FINE_TUNED)  # (a) clean, then (b) clean + noisy
    panels = [(DATASET_NAMES[dataset], [
        (kind, colors["bert"], tuple(f2[(m, dataset, version)] for m in models),
         tuple(best[(dataset, version)] == m for m in models))
        for kind, version in (("clean", "clean"), ("mixed", "noisy_mixed"))]) for dataset in SOURCES]
    paired_bars(panels, ("(a) trained on clean", "(b) trained on clean + noisy"), "q3_bars", out, scale,
                title_gap=0.4, group_caption="test set:")  # title_gap: values near 1.00

    names = {"bert-clean": "(a) clean", "bert-noisy": "(b) clean + noisy"}
    lines = [r"\begin{tabular}{@{}ll@{\hspace{4mm}}" + "c" * len(VERSIONS) + "@{}}",
             r"& {\scriptsize\color{softgray}TRAINED ON} & \multicolumn{" + str(len(VERSIONS)) + r"}{c}{\scriptsize\color{softgray}TEST SET} \\",
             " & & " + " & ".join(v.removeprefix("noisy_") for v in VERSIONS) + r" \\"]
    for dataset in SOURCES:
        lines.append(r"\midrule")
        for j, m in enumerate(models):
            cells = [rf"\best{{{f2[(m, dataset, v)]:.3f}}}" if best[(dataset, v)] == m else f"{f2[(m, dataset, v)]:.3f}"
                     for v in VERSIONS]
            lines.append(f"{DATASET_NAMES[dataset] if j == 0 else ''} & {names[m]} & " + " & ".join(cells) + r" \\")
    write("q3_kinds", lines + [r"\end{tabular}"], out)


def q1_figures(colors: dict, out, scale: float = 3) -> None:
    """The two charts of question 1: from A to B, and from B to B-dates."""
    q1_bars(("A", "B"), ("all six labels (A)", "without names and addresses (B)"), "q1_a_to_b",
            colors, out, scale)
    q1_bars(("B", "B-dates"), ("date of birth, none in ai4privacy (B)", "every date as DATE (B-dates)"),
            "q1_b_to_b_dates", colors, out, scale)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", action="store_true", help=f"write the figures for the slides ({SLIDES_OUT.relative_to(ROOT)})")
    if parser.parse_args().slides:
        noise_bars(SLIDE_COLORS, SLIDES_OUT)
        q1_figures(SLIDE_COLORS, SLIDES_OUT)
        q3_figures()
        return
    per_label_table()
    noise_bars()
    q1_figures(COLORS, OUT, scale=2.4)


if __name__ == "__main__":
    main()
