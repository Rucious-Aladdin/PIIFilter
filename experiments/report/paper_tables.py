"""Tables and the figure that only the paper uses, written to docs/paper/tables/.

    uv run python experiments/report/paper_tables.py

The tables shared with the results PDF come from experiments/report/results_tables.py
(run it with --paper). This script adds:

- per_label.tex: micro F2 per label on the clean test sets (comparison A), for the three
  detectors and the two fine-tuned versions (mean of their seeds), from results/scores.json;
- noise_bars.tex: a TikZ bar chart of the change of F2 on each noisy copy (comparison A), for
  the three detectors, from results/analysis/significance_noise.json; changes that are not
  established are drawn faint;
- q1_a_to_b.tex and q1_b_to_b_dates.tex: the micro F2 of the three detectors on clean text from
  comparison A to B, and from B to B-dates (see q1_bars below), compact enough to stand side by
  side;
- gliner_cutoff.tex: a TikZ line chart of GLiNER's micro F2 at every cut-off, on the 300 training
  sentences that chose it (results/gliner_threshold.json) and, for comparison, on the clean test
  sets (comparison A, from the table S2 of results/analysis/sensitivity.md), with BERT's F2 on
  each test set as a dashed line;
- boundaries.tex: a TikZ chart of how the original BERT and the two fine-tuned versions draw the
  edges of the gold addresses and of the e-mails with a dot before the @ (exact, longer, shorter,
  split, missed), from results/analysis/boundaries.json (experiments/analyze/boundaries.py).
- noise_rate.tex: a TikZ line chart of the change of micro F2 from clean text as the mixed noise
  grows (0.05 to 0.3 edits per word), for the three detectors and the two fine-tuned versions,
  from results/analysis/noise_rate.json (experiments/analyze/noise_rate.py);
- representations.tex: a TikZ line chart, layer by layer, of how close the hidden state of a value
  the noise edited stays to that of the same value in clean text, for the original BERT and the
  two fine-tuned versions (band: the three seeds), from results/analysis/representations.json
  (experiments/analyze/representations.py).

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
                title_gap: float = 0.1, group_caption: str | None = None, compact: bool = False) -> None:
    """A TikZ bar chart of F2 values in pairs: in each group, the first value as an outlined bar and
    the second as a filled bar, `legend` naming each. `panels` is a list of (title, groups), every
    panel with as many groups; a group is (label, color, (first, second), (bold first, bold second)).
    The panel titles stand `title_gap` cm above the line of 1.00; `group_caption`, if any, names the
    group labels, to the left of those of the first panel. `compact` (the paper, two charts side
    by side) makes the bars narrower and the words smaller, and leaves the outlined bars without
    their value, which the paper gives elsewhere."""
    bar, inner, gap = (0.25, 0.06, 0.18) if compact else (0.40, 0.14, 0.28)  # cm
    group = 2 * bar + inner
    groups = len(panels[0][1])
    panel = groups * group + (groups - 1) * gap
    space = 0.25 if compact else 0.5  # between panels; scale: cm per unit of F2
    title_font = r"\scriptsize" if compact else r"\small"
    if compact:
        title_gap = max(title_gap, 0.3)  # clear of the values near 1.00
    label_style = ", font=\\tiny" if compact else ""  # the group labels (the picture's font is \scriptsize)
    lines = [r"\begin{tikzpicture}[font=\scriptsize]"]
    for p, (title, bars) in enumerate(panels):
        x0 = p * (panel + space)
        x1 = x0 + panel
        lines.append(rf"\node[anchor=south] at ({(x0 + x1) / 2:.2f},{scale + title_gap:.2f}) {{{title_font} {title}}};")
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
                if compact and k == 0:
                    continue
                text = rf"\textbf{{{value:.2f}}}" if bold[k] else f"{value:.2f}"
                style = "text=black!55, font=\\tiny" if k == 0 else "text=black"  # the outlined value is smaller
                if compact:  # wider than its bar: starts at the bar's left edge, clear of the outlined bar
                    lines.append(rf"\node[anchor=south west, inner sep=1pt, {style}, font=\tiny] at ({xb - 0.02:.3f},{value * scale:.3f}) {{{text}}};")
                    continue
                lines.append(rf"\node[anchor=south, inner sep=1.5pt, {style}] at ({xb + bar / 2:.3f},{value * scale:.3f}) {{{text}}};")
            lines.append(rf"\node[anchor=north, text=black!70{label_style}] at ({x + group / 2:.3f},-0.05) {{{label}}};")
        if p == 0 and group_caption:
            lines.append(rf"\node[anchor=north east, text=black!50] at ({x0 - 0.1:.2f},-0.05) {{{group_caption}}};")
    char = 0.11 if compact else 0.125  # cm per character of the legend, about
    second = 0.32 + char * len(legend[0]) + (0.4 if compact else 0.6)  # where the second item starts
    y = -0.55 if compact else -0.65
    x = (len(panels) * (panel + space) - space - second - 0.3 - char * len(legend[1])) / 2
    lines.append(rf"\draw[black!60, line width=0.8pt] ({x + 0.02:.2f},{y - 0.1:.2f}) rectangle ({x + 0.27:.2f},{y + 0.1:.2f});")
    lines.append(rf"\node[anchor=west] at ({x + 0.32:.2f},{y:.2f}) {{{legend[0]}}};")
    lines.append(rf"\fill[black!60] ({x + second:.2f},{y - 0.1:.2f}) rectangle ({x + second + 0.25:.2f},{y + 0.1:.2f});")
    lines.append(rf"\node[anchor=west] at ({x + second + 0.3:.2f},{y:.2f}) {{{legend[1]}}};")
    lines.append(r"\end{tikzpicture}")
    write(name, lines, out)


def q1_bars(versions: tuple[str, str], legend: tuple[str, str], name: str,
            colors: dict = SLIDE_COLORS, out=SLIDES_OUT, scale: float = 3, compact: bool = False) -> None:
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
    paired_bars(panels, legend, name, out, scale, compact=compact)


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


def q1_figures_paper() -> None:
    """The same two charts for the paper, side by side: compact, with shorter legends."""
    for versions, legend, name in ((("A", "B"), ("A: all six labels", "B: no names, no addresses"), "q1_a_to_b"),
                                   (("B", "B-dates"), ("B: date of birth", "B-dates: every date"), "q1_b_to_b_dates")):
        q1_bars(versions, legend, name, COLORS, OUT, scale=1.9, compact=True)


def sensitivity_cutoffs(comparison: str = "A") -> dict[str, tuple[float, dict[float, float]]]:
    """GLiNER's F2 at every cut-off on the clean test sets, {dataset: (BERT's F2, {cut-off: F2})},
    read from the table S2 of results/analysis/sensitivity.md (experiments/analyze/sensitivity.py)."""
    lines = (ANALYSIS_DIR / "sensitivity.md").read_text().split("## S2")[1].split("\n## ")[0].splitlines()
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in lines if line.startswith("|")]
    head, out = rows[0], {}
    for row in rows[2:]:
        if row[0] == comparison:
            out[row[1]] = (float(row[2]), {float(c): float(v) for c, v in zip(head[3:], row[3:])})
    assert set(out) == set(SOURCES), out.keys()
    return out


def gliner_cutoff() -> None:
    """GLiNER's micro F2 against its cut-off: the choice on 300 training sentences, and the test sets."""
    chosen = json.loads((ROOT / "results" / "gliner_threshold.json").read_text())
    tests = sensitivity_cutoffs()

    def x(cutoff: float) -> float:  # cm: cut-offs 0.05..0.95 over 6 cm
        return (cutoff - 0.05) * 6.0 / 0.9

    def y(f2: float) -> float:  # cm: F2 0.50..0.90 over 4 cm
        return (f2 - 0.50) * 4.0 / 0.4

    lines = [r"\begin{tikzpicture}[font=\scriptsize]"]
    for f in (0.5, 0.6, 0.7, 0.8, 0.9):
        lines.append(rf"\draw[black!12] (0,{y(f):.2f}) -- ({x(0.95):.2f},{y(f):.2f});")
        lines.append(rf"\node[anchor=east, text=black!60] at (0,{y(f):.2f}) {{{f:.1f}}};")
    for c in (0.05, 0.25, 0.5, 0.75, 0.95):
        lines.append(rf"\node[anchor=north, text=black!60] at ({x(c):.2f},0) {{{c:.2f}}};")
    lines.append(r"\draw[black!50] (0,0) -- " + f"({x(0.95):.2f},0);")
    lines.append(rf"\draw[dotted, black!70] ({x(chosen['threshold']):.2f},0) -- ({x(chosen['threshold']):.2f},{y(0.9):.2f});")
    lines.append(rf"\node[anchor=north, font=\scriptsize\bfseries] at ({x(chosen['threshold']):.2f},-0.3) {{{chosen['threshold']:.2f}}};")
    styles = {"ai4privacy": "black!80", "nemotron": "black!55", "gretel": "black!30"}
    for dataset, (bert, curve) in tests.items():
        points = " -- ".join(f"({x(c):.2f},{y(f):.3f})" for c, f in sorted(curve.items()))
        lines.append(rf"\draw[{styles[dataset]}, line width=0.7pt] {points};")
        lines.append(rf"\draw[{styles[dataset]}, dashed] (0,{y(bert):.3f}) -- ({x(0.95):.2f},{y(bert):.3f});")
    points = " -- ".join(f"({x(r['threshold']):.2f},{y(r['f2']):.3f})" for r in chosen["grid"])
    lines.append(rf"\draw[red!70!black, line width=1.1pt] {points};")
    lines.append(rf"\node[anchor=north] at ({x(0.5):.2f},-0.55) {{cut-off}};")
    lines.append(rf"\node[anchor=south, rotate=90] at (-0.75,{y(0.7):.2f}) {{micro F2}};")
    ly = -1.15  # legend: the choice on one line, the test sets on the next
    lines.append(rf"\draw[red!70!black, line width=1.1pt] (0,{ly:.2f}) -- (0.45,{ly:.2f});")
    lines.append(rf"\node[anchor=west] at (0.5,{ly:.2f}) {{300 training sentences (the choice)}};")
    ly -= 0.38
    lines.append(rf"\node[anchor=west] at (-0.1,{ly:.2f}) {{test sets:}};")
    for lx, dataset in zip((1.1, 2.9, 5.05), tests):
        lines.append(rf"\draw[{styles[dataset]}, line width=0.7pt] ({lx:.2f},{ly:.2f}) -- ({lx + 0.35:.2f},{ly:.2f});")
        lines.append(rf"\node[anchor=west] at ({lx + 0.38:.2f},{ly:.2f}) {{{DATASET_NAMES[dataset]}}};")
    lines.append(r"\end{tikzpicture}")
    write("gliner_cutoff", lines)


def boundaries_figure() -> None:
    """Stacked bars, one column wide: what the original BERT and the fine-tuned versions do to each
    gold address (top) and dotted e-mail (bottom), by test set. Shares from
    results/analysis/boundaries.json."""
    data = json.loads((ANALYSIS_DIR / "boundaries.json").read_text())
    cases = [("exact", ("exact",), "black!75", "white"), ("longer", ("longer",), "black!35", "black"),
             ("shorter", ("shorter",), "red!70!black", "white"), ("split", ("split",), "red!30", "black"),
             ("missed or other label", ("missed", "other label"), "black!8", "black")]
    models = {"bert": "BERT (original)", "bert-clean": "(a) clean", "bert-noisy": "(b) clean+noisy"}
    panels = [("Addresses", "ADDRESS", list(SOURCES)),
              ("E-mails with a dot before the @", "EMAIL with a dot", [d for d in SOURCES if "EMAIL with a dot" in data[d]])]
    x0, width = 3.6, 3.75  # cm: where the bars start (labels on the left), length of 100%
    height, row, group_gap, panel_gap = 0.24, 0.3, 0.12, 0.25  # cm
    lines = [r"\begin{tikzpicture}[font=\scriptsize]"]
    y = 0
    for title, group, datasets in panels:
        lines.append(rf"\node[anchor=south] at ({x0 + width / 2:.2f},{y - 0.05:.2f}) {{\footnotesize {title}}};")
        y -= 0.12
        for dataset in datasets:
            top = y
            for model, name in models.items():
                y -= row
                lines.append(rf"\node[anchor=east] at ({x0 - 0.05:.2f},{y:.2f}) {{{name}}};")
                share = data[dataset][group][model]["share"]
                x = x0
                for _, keys, fill, text in cases:
                    w = width * sum(share[k] for k in keys)
                    if w > 0.004:
                        lines.append(rf"\fill[{fill}] ({x:.3f},{y - height / 2:.3f}) rectangle ({x + w:.3f},{y + height / 2:.3f});")
                    if w >= 0.5:  # wide enough for its value
                        lines.append(rf"\node[text={text}, font=\tiny] at ({x + w / 2:.3f},{y:.2f}) {{{100 * w / width:.0f}\%}};")
                    x += w
            gold = data[dataset][group]["bert"]["gold"]
            lines.append(rf"\node[anchor=east, align=right] at ({x0 - 1.9:.2f},{top - 2 * row:.2f}) "
                         rf"{{{DATASET_NAMES[dataset]}\\[-1pt]{{\tiny\color{{black!55}}{gold:,} values}}}};")
            y -= group_gap
        y -= panel_gap + 0.35  # room for the next title
    y += 0.35 - 0.05
    for k, (name, _, fill, _) in enumerate(cases):  # legend: three, then two
        lx, ly = (0.2 + 2.45 * (k % 3), y - 0.38 * (k // 3))
        lines.append(rf"\fill[{fill}] ({lx:.2f},{ly - 0.09:.2f}) rectangle ({lx + 0.28:.2f},{ly + 0.09:.2f});")
        lines.append(rf"\node[anchor=west] at ({lx + 0.32:.2f},{ly:.2f}) {{{name}}};")
    lines.append(r"\end{tikzpicture}")
    write("boundaries", lines)


def representations_figure() -> None:
    """Line charts, one column wide: layer by layer, how close the noisy vector of an edited value
    stays to its clean vector (normalized similarity), for the original BERT and the two
    fine-tuned versions (mean of the seeds, band: the three seeds), on the mixed and number
    copies of each test set. From results/analysis/representations.json."""
    data = json.loads((ANALYSIS_DIR / "representations.json").read_text())
    summary, runs = data["summary"], data["runs"]
    styles = {"bert": "black!45, dashed", "bert-clean": "black!85", "bert-noisy": "red!70!black"}
    names = {"bert": "BERT (original)", "bert-clean": "(a) clean", "bert-noisy": "(b) clean+noisy"}
    kinds = {"mixed": (0.0, 1.0), "number": (-0.5, 1.0)}  # y range of each row
    width, gap, unit, row_gap = 1.95, 0.3, 1.25, 0.45  # cm: panel width, between panels, y unit, between rows

    def seed_values(dataset: str, kind: str, version: str) -> list[list[float]]:  # (seeds, layers)
        out = []
        for run in FINE_TUNED[version]:
            base, cos = runs[dataset]["baseline"][run], runs[dataset][kind][run]["edited"]["cosine"]
            out.append([(c - b) / (1 - b) for c, b in zip(cos, base)])
        return out

    lines = [r"\begin{tikzpicture}[font=\scriptsize]"]
    top = 0.0
    for k, (kind, (low, high)) in enumerate(kinds.items()):
        oy = top - (high - low) * unit  # the row's bottom
        lines.append(rf"\node[anchor=south, rotate=90] at (-0.5,{(oy + top) / 2:.2f}) {{{kind}}};")
        for d, dataset in enumerate(SOURCES):
            ox = d * (width + gap)

            def x(layer: int, ox: float = ox) -> float:
                return ox + layer * width / 4

            def y(v: float, oy: float = oy, low: float = low) -> float:
                return oy + (v - low) * unit

            ticks = [v / 2 for v in range(round(2 * low), round(2 * high) + 1)]
            for v in ticks:
                lines.append(rf"\draw[black!{25 if v == 0 else 10}] ({ox:.2f},{y(v):.2f}) -- ({ox + width:.2f},{y(v):.2f});")
                if d == 0:
                    lines.append(rf"\node[anchor=east, text=black!60, font=\tiny] at ({ox:.2f},{y(v):.2f}) {{{v:g}}};")
            if k == len(kinds) - 1:
                for layer in range(5):
                    lines.append(rf"\node[anchor=north, text=black!60, font=\tiny] at ({x(layer):.2f},{y(low):.2f}) {{{layer}}};")
            if k == 0:
                lines.append(rf"\node[anchor=south] at ({ox + width / 2:.2f},{y(high) + 0.02:.2f}) {{{DATASET_NAMES[dataset]}}};")
            for version in FINE_TUNED:  # the three seeds: a band from the lowest to the highest
                seeds = list(zip(*seed_values(dataset, kind, version)))
                upper = " -- ".join(f"({x(i):.3f},{y(max(s)):.3f})" for i, s in enumerate(seeds))
                lower = " -- ".join(f"({x(i):.3f},{y(min(s)):.3f})" for i, s in reversed(list(enumerate(seeds))))
                lines.append(rf"\fill[{styles[version].split(',')[0]}, opacity=0.18] {upper} -- {lower} -- cycle;")
            for model, style in styles.items():
                values = summary[dataset][kind][model]["edited"]["normalized"]
                points = " -- ".join(f"({x(i):.3f},{y(v):.3f})" for i, v in enumerate(values))
                lines.append(rf"\draw[{style}, line width=0.8pt] {points};")
        top = oy - row_gap
    bottom = oy
    lines.append(rf"\node[anchor=north] at ({1.5 * width + gap:.2f},{bottom - 0.25:.2f}) {{layer (0: embeddings)}};")
    ly = bottom - 0.75
    for lx, (model, style) in zip((0.0, 2.35, 4.15), styles.items()):
        lines.append(rf"\draw[{style}, line width=0.8pt] ({lx:.2f},{ly:.2f}) -- ({lx + 0.4:.2f},{ly:.2f});")
        lines.append(rf"\node[anchor=west] at ({lx + 0.43:.2f},{ly:.2f}) {{{names[model]}}};")
    lines.append(r"\end{tikzpicture}")
    write("representations", lines)


def noise_rate_figure() -> None:
    """Line charts, one column wide: the change of micro F2 from the clean test set as the mixed
    noise grows, for the three detectors (top) and the two fine-tuned versions (bottom, mean of
    the seeds), comparison A. From results/analysis/noise_rate.json."""
    data = json.loads((ANALYSIS_DIR / "noise_rate.json").read_text())
    rates, results = data["rates"], data["results"]
    rows = {"detectors": {"presidio": "black!35", "bert": "black!75, dashed", "gliner": "red!70!black"},
            "fine-tuned": {"bert-clean": "black!85", "bert-noisy": "red!70!black"}}
    names = {"presidio": "Presidio", "bert": "BERT", "gliner": "GLiNER",
             "bert-clean": "(a) clean", "bert-noisy": "(b) clean+noisy"}
    width, gap, unit, row_gap = 1.95, 0.3, 6.0, 0.45  # cm: panel width, between panels, per 1.0 of F2, between rows
    low, high, top_rate = -0.25, 0.0, max(rates)
    lines = [r"\begin{tikzpicture}[font=\scriptsize]"]
    top = 0.0
    for k, (row, styles) in enumerate(rows.items()):
        oy = top - (high - low) * unit  # the row's bottom
        lines.append(rf"\node[anchor=south, rotate=90] at (-0.5,{(oy + top) / 2:.2f}) {{{row}}};")
        for d, dataset in enumerate(SOURCES):
            ox = d * (width + gap)

            def x(rate: float, ox: float = ox) -> float:
                return ox + rate * width / top_rate

            def y(v: float, oy: float = oy) -> float:
                return oy + (v - low) * unit

            for v in (0.0, -0.1, -0.2):
                lines.append(rf"\draw[black!{25 if v == 0 else 10}] ({ox:.2f},{y(v):.2f}) -- ({ox + width:.2f},{y(v):.2f});")
                if d == 0:
                    lines.append(rf"\node[anchor=east, text=black!60, font=\tiny] at ({ox:.2f},{y(v):.2f}) {{{v:g}}};")
            lines.append(rf"\draw[black!40, dotted] ({x(0.1):.2f},{y(low):.2f}) -- ({x(0.1):.2f},{y(high):.2f});")
            if k == len(rows) - 1:
                for rate in (0.0, 0.1, 0.2, 0.3):
                    lines.append(rf"\node[anchor=north, text=black!60, font=\tiny] at ({x(rate):.2f},{y(low):.2f}) {{{rate:g}}};")
            if k == 0:
                lines.append(rf"\node[anchor=south] at ({ox + width / 2:.2f},{y(high) + 0.02:.2f}) {{{DATASET_NAMES[dataset]}}};")
            for model, style in styles.items():
                by_rate = results[dataset]["scores"][model]
                clean = by_rate[str(rates[0])]["f2"][0]
                points = [(x(r), y(by_rate[str(r)]["f2"][0] - clean)) for r in rates]
                lines.append(rf"\draw[{style}, line width=0.8pt] " + " -- ".join(f"({a:.3f},{b:.3f})" for a, b in points) + ";")
                color = style.split(",")[0]
                lines += [rf"\fill[{color}] ({a:.3f},{b:.3f}) circle (0.9pt);" for a, b in points]
        top = oy - row_gap
    bottom = oy
    lines.append(rf"\node[anchor=north] at ({1.5 * width + gap:.2f},{bottom - 0.25:.2f}) {{edits per word (dotted: the benchmark's 0.1)}};")
    ly = bottom - 0.75
    for k, styles in enumerate(rows.values()):  # legend: the detectors, then the fine-tuned versions
        for lx, (model, style) in zip((0.0, 1.85, 3.45) if k == 0 else (0.0, 2.0), styles.items()):
            lines.append(rf"\draw[{style}, line width=0.8pt] ({lx:.2f},{ly:.2f}) -- ({lx + 0.4:.2f},{ly:.2f});")
            lines.append(rf"\node[anchor=west] at ({lx + 0.43:.2f},{ly:.2f}) {{{names[model]}}};")
        ly -= 0.36
    lines.append(r"\end{tikzpicture}")
    write("noise_rate", lines)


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
    q1_figures_paper()
    gliner_cutoff()
    boundaries_figure()
    representations_figure()
    noise_rate_figure()


if __name__ == "__main__":
    main()
