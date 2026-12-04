# PIIGuard: final presentation slides

Slides of our final presentation for CSED490E (POSTECH, Fall 2026), written in LaTeX Beamer
with the same template as the proposal presentation. `final.pdf` is the compiled version.
Everything needed to rebuild it is in this folder. Planned length: 15 minutes, then 5 minutes
of questions.

## Two decks: by question, and in the format of the announcement

The announcement asks for four parts: Problem Statement, Background & Motivation, Method, and
Experiments (Results & Analysis). `final.tex` follows the three questions instead.
`skeleton.tex` (`skeleton.pdf`) first laid out the announced order with placeholders; on
December 3 the slides of `final.tex` were moved into it (files `tex/p1_*` to `tex/p6_*`), with
one new slide, "Related Work and the Gap". Both decks compile; `final.tex` is unchanged. Once the
team picks one, delete the other deck and its files.

What changed in `skeleton.tex` compared with `final.tex`:

- New slide "Related Work and the Gap" (Background): HaS, LLM Guard and PAPILLON hide PII, but how
  good is their detector? Then three linked boxes, Uppala (2026), Zafar & Nowaczyk (2026) and
  PIIGuard, each with what it brings and what is missing (both papers checked on arXiv).
- "Three Detectors" leaves the backup slides for the Method part, with GLiNER's cut-off.
- The method slides of questions 2 and 3 ("Noisy Test Sets", "Noise-Aware Fine-Tuning") move to
  the Method part; the results of the three questions follow in Experiments, their titles start
  with Q1, Q2 or Q3, and the Gretel slide is "Analysis: Why Both Lose on Gretel".
- "Noise-Aware Fine-Tuning": the source line no longer overlaps the text.
- Question 1 opens with "Q1: Three Scoring Settings": A (the six labels of the plan), B (without
  names and addresses, which the rules cannot find), B-dates (B with every date as DATE, because
  Presidio and BERT only know "any date"); each step changes one thing. Two charts follow, "Q1:
  From A to B" and "Q1: From B to B-dates" (first setting outlined, second filled). The tables of
  A and A-dates, with the leak rates, are the first backup slides.
- Questions 2 and 3, the analysis and the conclusion were rewritten for this deck (Dec 4), in the
  same style: the settings are named as in Q1 (A, A-dates); Q3 is one chart, "Q3: What Training on
  Noise Wins Back", (a) outlined and (b) filled like the charts of Q1, with the full table as a
  backup slide; "Analysis: Why Both Lose on Gretel" gives the three causes (addresses, e-mails,
  the original BERT's training data); the conclusion says "come close to BERT", as slide "Q1: From
  A to B", and ends on one line.
- Each question now starts with a setup slide ("Q1: Experimental Setup", "Q2: ...", "Q3: ..."),
  always the same three boxes: the models, the test data, what is compared; a box that changes from
  the previous question has a red border. They make clear that Q1 and Q2 train nothing, that Q3
  compares only the two fine-tuned versions, and that the original BERT comes back only in the
  analysis. The Q1 setup slide (in Louis's part) is a proposal, to confirm with Louis.

## What is in this folder

| File | What it is |
|---|---|
| `final.pdf` | The compiled slides |
| `skeleton.tex`, `skeleton.pdf` | The same talk in the announced format (see above); it loads `tex/00_title.tex` and `tex/p1_*` to `tex/p6_*` |
| `final.tex` | Main file. It only sets the title and loads the files of `tex/` |
| `references.bib` | All bibliography entries (those of the proposal slides, plus the new ones at the end) |
| `tex/theme.tex` | Look of the slides (colors, fonts, footer) and helper commands |
| `tex/00_title.tex` | Title slide and outline |
| `tex/01_context.tex` | Section 1: the problem, the three questions, the hypotheses, the test sets and labels |
| `tex/02_question1.tex` | Section 2: how we score, the results, the date trap, the results with the DATE label |
| `tex/03_question2.tex` | Section 3: the kinds of noise, what noise costs (chart), which detector resists |
| `tex/04_question3.tex` | Section 4: the two fine-tuned versions, in domain, on other data, why both lose on Gretel |
| `tex/generated/noise_bars.tex` | The chart of what noise costs, written from the results (see below); do not edit by hand |
| `tex/generated/q1_a_to_b.tex`, `q1_b_to_b_dates.tex` | The two charts of Q1 (`skeleton.tex` only), written from the results like `noise_bars.tex`; do not edit by hand |
| `tex/generated/q3_bars.tex`, `q3_kinds.tex` | The chart of Q3 and the table of its backup slide (`skeleton.tex` only), written from the results like `noise_bars.tex`; do not edit by hand |
| `tex/05_conclusion.tex` | Back to the hypotheses, references, closing slide |
| `tex/06_backup.tex` | Backup slides for the questions (the three detectors, statistics, other comparisons, robustness, speed), after the closing slide and not counted in the total |
| `tex/p1_problem.tex` | `skeleton.tex`, part 1, Problem Statement: the problem, the three questions |
| `tex/p2_background.tex` | `skeleton.tex`, part 2, Background & Motivation: related work and the gap, the hypotheses |
| `tex/p3_method.tex` | `skeleton.tex`, part 3, Method: the detectors, the test sets and labels, how we score, the noisy test sets, the fine-tuned versions |
| `tex/p4_experiments.tex` | `skeleton.tex`, part 4, Experiments: the three scoring settings of Q1 and their results, Q2, Q3, why both fine-tuned versions lose on Gretel |
| `tex/p5_conclusion.tex` | `skeleton.tex`, part 5: back to the hypotheses, references, closing slide |
| `tex/p6_backup.tex` | `skeleton.tex`, backup slides (the tables of settings A and A-dates with the leak rates, then as in `06_backup.tex`, without "Three Detectors" and "Labels the Rules Can Find"; last, Q3 on every kind of noise) |

## Who presents what

| Section | File | Speaker | Time | State |
|---|---|---|---|---|
| Context | `tex/01_context.tex` | Louis | about 3:30 | Written |
| Question 1 | `tex/02_question1.tex` | Louis | about 4:00 | Written |
| Question 2 | `tex/03_question2.tex` | Suseong | about 3:00 | Rewritten by Suseong from Louis's draft (Dec 2): to review together |
| Question 3 | `tex/04_question3.tex` | Suseong | about 3:00 | Rewritten by Suseong from Louis's draft (Dec 2): to review together |
| Conclusion | `tex/05_conclusion.tex` | Louis or the team | about 1:00 | Written, to review together |

In `skeleton.tex` (Dec 4: Suseong presents from Q2 to the conclusion):

| Part | File | Speaker | Time |
|---|---|---|---|
| Problem Statement | `tex/p1_problem.tex` | Louis | about 2:00 |
| Background & Motivation | `tex/p2_background.tex` | Louis | about 2:00 |
| Method | `tex/p3_method.tex` | Louis (the noise and fine-tuning slides are Suseong's) | about 4:00 |
| Experiments, Q1 | `tex/p4_experiments.tex` | Louis | about 2:20 |
| Experiments, Q2, Q3 and the analysis | `tex/p4_experiments.tex` | Suseong | about 4:00 |
| Conclusion | `tex/p5_conclusion.tex` | Suseong | about 1:00 |

The conclusion slide answers the four hypotheses of the context section one by one. If a
number changes in your section, check the "Found" column there too.

The chart of section 3 is written from `results/` with
`uv run python experiments/report/paper_tables.py --slides` (the same figure as in the paper);
the same command writes the two charts of question 1, and the chart and the backup table of
question 3, used by `skeleton.tex`.
H4 on the conclusion slide was changed with section 4: noisy copies help on the other datasets
too; what does not transfer is the label conventions of ai4privacy.

Every number on the slides comes from the repository: `results/analysis/significance.json`
(question 1), `results/noise/` and `docs/reports/q2_q3/` (questions 2 and 3),
`results/paper/resources.md` (speed, backup slide).

## How to compile

```bash
latexmk -pdf final.tex
latexmk -pdf skeleton.tex  # the deck in the format of the announcement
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
  `references.bib` and its key to the `\nocite{...}` list in `tex/05_conclusion.tex` (and
  `tex/p5_conclusion.tex` for `skeleton.tex`).
- A `\color{...}` at the very start of a `p{...}` table cell adds an empty line: start the cell
  with `\leavevmode`, as in `tex/01_context.tex`.
