# PII Filter

CSED490E term project (POSTECH, Fall 2026). An on-device filter that finds personal
information (PII) in a chatbot prompt, replaces each value with a placeholder such as
`<NAME_1>` before the prompt leaves the device, and puts the real values back into the
LLM's answer.

```
user prompt → detector (NER) → mask → cloud LLM → unmask → answer shown to the user
                                 └── placeholder → value mapping stays on the device
```

The benchmark compares three detectors (Presidio's rules, a fine-tuned BERT, GLiNER) on
three English datasets, and asks three questions:

| Question | What it measures | Report |
| --- | --- | --- |
| Q1 | Presidio, BERT and GLiNER on clean text | [en](docs/reports/q1/q1_report_en.md), [fr](docs/reports/q1/q1_report_fr.md), [ko](docs/reports/q1/q1_report_ko.md) |
| Q2 | the same detectors on noisy copies of the test sets (typos, spaces, case, punctuation, number formats) | [en](docs/reports/q2_q3/q2_q3_report_en.md), [fr](docs/reports/q2_q3/q2_q3_report_fr.md), [ko](docs/reports/q2_q3/q2_q3_report_ko.md) |
| Q3 | BERT fine-tuned on clean text vs on clean + noisy text | same report as Q2 |

- Key tables of all three questions, with intervals and tests:
  [results_tables.pdf](docs/reports/results_tables/results_tables.pdf).
- How every data file is made, with checksums: [data_generation.pdf](docs/reports/data/data_generation.pdf).
  How BERT is fine-tuned: [training_procedure.pdf](docs/reports/train/training_procedure.pdf).
- Paper (ACL format, draft): [docs/paper/paper.pdf](docs/paper/paper.pdf).
- Proposal, presentations and every other document: [docs/README.md](docs/README.md).

## Setup

The environment is managed with [uv](https://docs.astral.sh/uv/); Python 3.12 is pinned in
`.python-version` and uv downloads it if needed.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # once, if `uv --version` fails
uv sync                                           # .venv with the exact versions of uv.lock
uv run pytest                                     # tests
```

`uv sync` installs the same PyTorch build everywhere, with its CUDA libraries (about 5 GB);
the same environment works without a GPU. The first GLiNER run downloads about 1 GB.
API keys for the toy experiment go in a git-ignored `.env` at the repository root
(`OPENAI_API_KEY=...`, `ANTHROPIC_API_KEY=...`).

## Repository layout

```
PIIFilter/          the filter: masking (spans, placeholders), LLM backends, run_filter(), device choice
baselines/          the three detectors, each with detect(text) -> list[Span]; windows for long texts
benchmark/          code shared by the scripts
  data.py           datasets (pinned sources, readers, label mapping), JSONL files, prediction paths
  names.py          detectors, test-set versions, fine-tuned runs, display names
  spans.py          span clean-up, the same for gold spans and detector outputs
  scoring.py        strict matching: P, R, F1, F2, leak rate
  analysis.py       bootstrap intervals, paired randomization tests, Holm's correction, error types
  noise.py          noisy copies of a text whose gold spans move with it
experiments/        the scripts, by stage (each one starts with its usage)
  prepare/          download the datasets, draw the test sets, make the noisy copies and the training data
  run/              run a detector, choose GLiNER's cut-off, fine-tune BERT, time the detectors
  analyze/          score, intervals and tests, sensitivity, contamination, summaries
  report/           tables and figure of the paper and of the results PDF
  demo/             toy experiment and demo of the whole filter, with their prompts
results/            outputs, in git: predictions (.jsonl.gz), scores, analyses, tables, training records
data/, models/      datasets, test sets and fine-tuned weights (git-ignored, rebuilt by the scripts)
docs/               documents, by stage (index: docs/README.md)
tests/              unit tests
CLAUDE.md, .claude/ rules for Claude Code, and a hook that keeps the docs/ layout
```

## Reproducing the results

Predictions, scores and analyses are in `results/`, so the slow steps (running the models)
can be skipped: the cheap ones rebuild every table from them. The datasets are not in git,
so the first stage is always needed. Times are for a laptop CPU unless said otherwise.

```bash
# 1. Data (data/, about 830 MB downloaded)
uv run python experiments/prepare/download_data.py     # datasets at pinned revisions
uv run python experiments/prepare/prepare_data.py      # clean test sets and their _dates versions
uv run python experiments/prepare/make_noisy.py        # 36 noisy test sets (about 10 s)
uv run python experiments/prepare/prepare_train.py     # fine-tuning data of Q3 (about 15 s)

# 2. Models (slow; outputs already in results/)
uv run python experiments/run/tune_gliner.py           # GLiNER's cut-off, once (0.35)
uv run python experiments/run/run_benchmark.py presidio --versions clean noisy_typo noisy_space \
    noisy_case noisy_punct noisy_number noisy_mixed    # also bert and gliner; and again with --dates
CUDA_VISIBLE_DEVICES=0 uv run python experiments/run/train_bert.py noisy --seed 0   # clean/noisy, seeds 0-2 (2 min on a GPU)
uv run python experiments/run/run_benchmark.py bert --model models/bert-noisy-s0 --name bert-noisy-s0 \
    --versions clean noisy_mixed                       # a fine-tuned model (or its Hugging Face id, under another --name)

# 3. Scores and analyses (minutes)
uv run python experiments/analyze/score.py
uv run python experiments/analyze/score.py --labels EMAIL PHONE DATE_OF_BIRTH DATE CARD_NUMBER \
    --out results/without_name_address                 # comparison B: without names and addresses
uv run python experiments/analyze/significance.py      # Q1: intervals and paired tests
uv run python experiments/analyze/significance_noise.py   # Q2 and Q3: the same
uv run python experiments/analyze/summarize_noise.py   # Q2/Q3 tables (--dates for comparison C)
uv run python experiments/analyze/summarize_data.py    # noisy test sets and training runs
uv run python experiments/analyze/sensitivity.py       # needs a GLiNER run at cut-off 0.05 (see the script)
uv run python experiments/analyze/contamination.py     # did BERT see our Gretel documents?
uv run python experiments/analyze/boundaries.py       # Q3: edges of addresses and e-mails (label conventions)
uv run python experiments/analyze/noise_rate.py       # Q2/Q3: scores as the noise grows (needs extra runs, see the script)
uv run python experiments/analyze/representations.py  # Q3: BERT's hidden states layer by layer (GPU)

# 4. Tables
uv run python experiments/report/paper_results.py      # results/paper/
uv run python experiments/report/results_tables.py     # docs/reports/results_tables/tables/
uv run python experiments/report/results_tables.py --paper && uv run python experiments/report/paper_tables.py   # docs/paper/tables/
```

Each script describes its inputs, outputs and options at its top (`--help`). A run of
`run_benchmark.py` writes `results/predictions/<run>/<dataset>/<version>.jsonl` line by line,
resumes after an interruption, and compresses the file to `.jsonl.gz` when it is complete;
a `.meta.json` next to it records the model, revision, cut-off, computer and the checksum of
the test set, and `score.py` skips predictions made on another version of a test set.

## Benchmark in short

- **Datasets.** ai4privacy open-pii-masking-500k (10,000 sentences of the validation split;
  the train split is used for Q3), Nemotron-PII (2,000 documents) and Gretel PII finance (all
  2,962 English documents), drawn with seed 0.
- **Labels.** NAME, EMAIL, PHONE, ADDRESS, DATE_OF_BIRTH, CARD_NUMBER. Presidio and BERT only
  know "any date", so every comparison is also scored with every date under DATE
  (comparison C, the `_dates` test sets), and without names and addresses (comparison B).
- **Scores.** Micro P, R, F1 and F2 with strict matching (same start, end and label), and the
  leak rate (gold values not fully masked). 95% intervals from a paired cluster bootstrap,
  paired randomization tests with Holm's correction.
- **Detectors.**

| Detector | Model | Long texts |
| --- | --- | --- |
| `presidio` | Presidio's pattern recognizers, no NLP model: finds emails, phones, card numbers, dates | no limit |
| `bert` | `gravitee-io/bert-small-pii-detection` (uncased), 6 of its 25 classes mapped to ours | windows of 256 tokens, 64 shared |
| `gliner` | `urchade/gliner_multi_pii-v1`, given our label names, cut-off 0.35 | windows of 384 words, 64 shared |

- **Fine-tuned BERT (Q3).** Two versions, three seeds each, public on Hugging Face as
  `blue2959/Llama-ai4privacy-piiguard-bert-{clean,noisy}-s{0,1,2}`.

## Datasets and licenses

The datasets are downloaded from Hugging Face at pinned revisions (`benchmark/data.py`) and
are not in git; neither are the test sets drawn from them (`data/`) nor the fine-tuned
weights (`models/`). Their checksums are in
[data_generation.pdf](docs/reports/data/data_generation.pdf), so a rebuilt file can be checked.

| Dataset | Used | License |
| --- | --- | --- |
| [ai4privacy open-pii-masking-500k](https://huggingface.co/datasets/ai4privacy/open-pii-masking-500k-ai4privacy) | validation (test sets), train (Q3) | made with Llama: Llama Community License; a model trained on it is named "Llama-..." and says "Built with Llama" |
| [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) | test | see the dataset card |
| [Gretel PII finance](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) | test, English records | see the dataset card |

## Toy experiment and demo

`experiments/demo/toy_experiment.py` runs the whole filter (GLiNER → mask → LLM → unmask) on a
few prompts and checks three things for each: nothing private reaches the LLM, the answer
uses every placeholder, and no placeholder is left after unmasking. The prompts of the
proposal are in `experiments/demo/scenario_samples/`; the 20 demo scenarios (clean and
noisy, fictional values) are in `experiments/demo/demo_samples/`.

```bash
uv run python experiments/demo/toy_experiment.py                      # OpenAI (gpt-5.5), results/toy/openai/
uv run python experiments/demo/toy_experiment.py --backend anthropic  # or --backend local (Qwen2.5-7B, 16 GB GPU)
uv run python experiments/demo/toy_experiment.py --samples experiments/demo/demo_samples \
    --out results/demo --threshold 0.35                               # the demo: 40 LLM calls, billed
uv run python experiments/demo/summarize_demo.py results/demo/openai/toy_results.json \
    --out results/demo/openai/summary.md
```

Each run writes `toy_results.json` (every step) and `toy_results.md` (tables) under
`<out>/<backend>/`. The run kept for the proposal slides is in
[results/toy/openai/](results/toy/openai/toy_results.md); hosted models do not decode
deterministically, so the wording of the answers changes from run to run.
