# PIIGuard: paper (ACL format)

First draft of the course paper, in the official ACL style
([acl-org/acl-style-files](https://github.com/acl-org/acl-style-files), June 2026; `acl.sty` and
`acl_natbib.bst` are copied unchanged). `paper.pdf` is the compiled version.

## Length rules (ACL long paper)

| Part | Limit |
| --- | --- |
| Main text, with every figure and table it uses | 8 pages (9 in a final version after acceptance) |
| References | unlimited |
| Limitations (required) and Ethics statement | not counted |
| Appendices, after the references | not counted; the paper must be readable without them |

The main text, with its tables and figures, fills the 8 pages: the conclusion ends at the
bottom of page 8. `paper.tex` puts `\clearpage` before the Limitations, so they and the Ethics
statement, which do not count, always start on a new page after the content (page 9); the
references follow them on the same page, then the appendices. No space is left: a line added
to the main text must be paid for by a line cut elsewhere (check that page 9 still starts with
the Limitations).

Floats keep their order in LaTeX: a two-column table can only reach the top of the next page if
no earlier one-column float is still waiting. This is why the RQ3 table is defined before the
RQ3 heading and the per-label table before the hypotheses table; moving them back sends them
after the Limitations.

## Files

| File | Content |
| --- | --- |
| `paper.tex` | Main file: style, table macros, title, authors; inputs the sections |
| `sections/*.tex` | One file per section: abstract, introduction, related work, experimental setup (`method.tex`), results, discussion, conclusion, limitations and ethics, appendix |
| `tables/*.tex` | Generated, do not edit by hand (see below) |
| `references.bib` | The team bibliography (as in the final slides) plus the entries added for the paper at its end |

The tables and the figures are written from `results/`:

```bash
uv run python experiments/report/results_tables.py --paper   # result tables, in the paper's layout
uv run python experiments/report/paper_tables.py             # per-label table and the figures
```

`paper_tables.py` reads, besides the scores, three analyses that are run beforehand (see each
script): `experiments/analyze/boundaries.py` (Figure 5, the edges of addresses and e-mails),
`experiments/analyze/noise_rate.py` (Figure 4, scores at 0.05 to 0.3 edits per word; it needs every
model run on extra noisy copies, which its usage shows) and `experiments/analyze/representations.py`
(Figure 6, BERT's hidden states layer by layer; a GPU helps).

`--paper` writes the tables shared with the results PDF in the paper's layout: the table of RQ1
holds the three off-the-shelf detectors only, and those of RQ3 the two fine-tuned versions only.
The original BERT is set against the fine-tuned versions in two more tables, for the appendix
(`clean_A_bert.tex`, `q3_f2_original.tex`). Without `--paper` the script writes the results
PDF's tables, which keep every model in one table.

The toy run of the filter in Table 1 is the one of the proposal (`results/toy/openai/`, GLiNER at
its default cut-off 0.5), typed into the LaTeX by hand; rerunning it calls a paid API and changes
the wording of the answer.

## How to compile

```bash
cd docs/paper
latexmk -pdf paper.tex
latexmk -c              # removes the temporary files
```

On Overleaf: upload this folder, compiler pdfLaTeX, main document `paper.tex`.

`paper.tex` uses the `preprint` option (names and page numbers) while we write. Use `review`
for an anonymous version with line numbers, or plain `\usepackage{acl}` for the final version.

## To do before submission

- Split the writing as agreed at the meeting, and review every section together.
- Check every bibliography entry: ACL asks for a DOI or an ACL Anthology link when there is one.
