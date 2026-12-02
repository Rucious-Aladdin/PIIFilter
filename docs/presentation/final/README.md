# PIIGuard: final presentation slides

Slides of our final presentation for CSED490E (POSTECH, Fall 2026), written in LaTeX Beamer
with the same template as the proposal presentation. `final.pdf` is the compiled version.
Everything needed to rebuild it is in this folder. Planned length: 15 minutes, then 5 minutes
of questions.

## Skeleton in the format of the announcement

The announcement asks for four parts: Problem Statement, Background & Motivation, Method, and
Experiments (Results & Analysis). `final.tex` follows the three questions instead, so
`skeleton.tex` (`skeleton.pdf`) lays out a deck in the announced order, with placeholders only:
each slide says what it should show, which slide of `final.pdf` could fill it ("From"), and its
time (15:00 in all). Its content is to be decided together on December 3; `final.tex` is
unchanged.

## What is in this folder

| File | What it is |
|---|---|
| `final.pdf` | The compiled slides |
| `skeleton.tex`, `skeleton.pdf` | The same talk laid out in the announced format, placeholders only (see above) |
| `final.tex` | Main file. It only sets the title and loads the files of `tex/` |
| `references.bib` | All bibliography entries (those of the proposal slides, plus the new ones at the end) |
| `tex/theme.tex` | Look of the slides (colors, fonts, footer) and helper commands |
| `tex/00_title.tex` | Title slide and outline |
| `tex/01_context.tex` | Section 1: the problem, the three questions, the hypotheses, the test sets and labels |
| `tex/02_question1.tex` | Section 2: how we score, the results, the date trap, the results with the DATE label |
| `tex/03_question2.tex` | Section 3: the kinds of noise, what noise costs (chart), which detector resists |
| `tex/04_question3.tex` | Section 4: the two fine-tuned versions, in domain, on other data, why both lose on Gretel |
| `tex/generated/noise_bars.tex` | The chart of what noise costs, written from the results (see below); do not edit by hand |
| `tex/05_conclusion.tex` | Back to the hypotheses, references, closing slide |
| `tex/06_backup.tex` | Backup slides for the questions (the three detectors, statistics, other comparisons, robustness, speed), after the closing slide and not counted in the total |

## Who presents what

| Section | File | Speaker | Time | State |
|---|---|---|---|---|
| Context | `tex/01_context.tex` | Louis | about 3:30 | Written |
| Question 1 | `tex/02_question1.tex` | Louis | about 4:00 | Written |
| Question 2 | `tex/03_question2.tex` | Suseong | about 3:00 | Rewritten by Suseong from Louis's draft (Dec 2): to review together |
| Question 3 | `tex/04_question3.tex` | Suseong | about 3:00 | Rewritten by Suseong from Louis's draft (Dec 2): to review together |
| Conclusion | `tex/05_conclusion.tex` | Louis or the team | about 1:00 | Written, to review together |

The conclusion slide answers the four hypotheses of the context section one by one. If a
number changes in your section, check the "Found" column there too.

The chart of section 3 is written from `results/` with
`uv run python experiments/report/paper_tables.py --slides` (the same figure as in the paper).
H4 on the conclusion slide was changed with section 4: noisy copies help on the other datasets
too; what does not transfer is the label conventions of ai4privacy.

Every number on the slides comes from the repository: `results/analysis/significance.json`
(question 1), `results/noise/` and `docs/reports/q2_q3/` (questions 2 and 3),
`results/paper/resources.md` (speed, backup slide).

## How to compile

```bash
latexmk -pdf final.tex
latexmk -c                 # removes the temporary files
```

On Overleaf: upload the zip of this folder, set the compiler to pdfLaTeX and the main
document to `final.tex`. LaTeX must run at least twice: the red band of the title slide and
the source lines are placed with positions computed during the previous run.

You need `beamer`, `tikz`, `colortbl`, `booktabs`, `appendixnumberbeamer` and the font
package `fira`.

## How to write a slide

The rules are those of the proposal slides:

- One idea per slide, and a table or a diagram rather than a paragraph.
- Very little text. If a slide is too full, cut text or split it in two; do not shrink the font.
- One accent color, `postechred`. Gray for everything that is secondary.
- `\best{0.867}` writes a value in red and bold: use it only for a value established as better
  by the paired tests.
- `\source{Author et al. 2024}` writes the small source line. Add the entry to
  `references.bib` and its key to the `\nocite{...}` list in `tex/05_conclusion.tex`.
- A `\color{...}` at the very start of a `p{...}` table cell adds an empty line: start the cell
  with `\leavevmode`, as in `tex/01_context.tex`.
