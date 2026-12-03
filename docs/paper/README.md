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

The draft's main text ends on page 7, with the per-label table at the top of page 8 (about 7.3
pages, since Figure 2 on the three scoring settings was added), so there is room for less than
one page more.

## Files

| File | Content |
| --- | --- |
| `paper.tex` | Main file: style, table macros, title, authors; inputs the sections |
| `sections/*.tex` | One file per section: abstract, introduction, related work, method, results, discussion, conclusion, limitations and ethics, appendix |
| `tables/*.tex` | Generated, do not edit by hand (see below) |
| `references.bib` | The team bibliography (as in the final slides) plus the entries added for the paper at its end |

The tables and the figure of noise costs are written from `results/`:

```bash
uv run python experiments/report/results_tables.py --out docs/paper/tables   # tables shared with the results PDF
uv run python experiments/report/paper_tables.py                             # per-label table, noise figure, Q1 settings figure
```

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
- Decide what to add in the two spare pages (for example error examples or the sensitivity
  analysis of question 1).
