"""Inside BERT: how far noise moves the representation of a PII value, layer by layer (question 3).

    uv run python experiments/analyze/representations.py              # GPU if there is one
    uv run python experiments/analyze/representations.py --device cpu

Version (b) loses less to noise than version (a). This script looks for the reason inside the
models. It feeds the clean and the noisy text of the same examples to the original BERT and to
the six fine-tuned runs, and takes, at each layer (the embeddings, then the 4 transformer
layers), the mean of the hidden states of the tokens that cover each gold value. The cosine
between the clean and the noisy vector of the same value says how much the noise moved it
(1: not at all). Values are counted apart when the noise edited them ("edited") and when it
only edited the text around them ("context").

Cosines between BERT vectors are high even for unrelated values, so each layer also gets a
baseline: the mean cosine between the clean vectors of two different values with the same
label (random pairs, seed 0). The normalized similarity (cosine - baseline) / (1 - baseline)
is 1 when the noise changes nothing and 0 when the value looks no closer to its clean self
than to another value.

Texts are read as the detector reads them, at most 256 tokens; a value beyond is skipped. The
script uses 2,000 examples with values per test set (all of them if fewer; seed 0) and the
benchmark's noisy copies (0.1 edit per word). Writes results/analysis/representations.json and
representations.md.
"""

import argparse
import json
import random
import statistics

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from baselines.bert_detector import BertDetector
from benchmark.data import ANALYSIS_DIR, ROOT, TEST_DIR, read_jsonl
from benchmark.names import DATASET_NAMES, FINE_TUNED, NOISE_COPIES
from PIIFilter.device import pick_device

SAMPLE = 2000
MAX_TOKENS = BertDetector.window_tokens
PAIRS = 2000  # random pairs of values for the baseline
RUNS = {"bert": None} | {run: ROOT / "models" / run for runs in FINE_TUNED.values() for run in runs}
MODELS = {"bert": ("bert",)} | FINE_TUNED
MODEL_NAMES = {"bert": "BERT (original)", "bert-clean": "(a) clean", "bert-noisy": "(b) clean+noisy"}


def load(run: str, device: str):
    path = RUNS[run]
    model_id = BertDetector.default_model if path is None else str(path)
    revision = BertDetector.default_revision if path is None else None
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForTokenClassification.from_pretrained(model_id, revision=revision).to(device).eval()
    return tokenizer, model


@torch.no_grad()
def value_vectors(tokenizer, model, device: str, texts: list[str], spans: list[list[tuple[int, int]]],
                  batch: int = 32) -> list[list[torch.Tensor | None]]:
    """For each text, one entry per span: a (layers, hidden) tensor, the mean over the tokens that
    cover the span at each layer, or None when no token covers it (beyond MAX_TOKENS)."""
    out = []
    for i in range(0, len(texts), batch):
        enc = tokenizer(texts[i:i + batch], truncation=True, max_length=MAX_TOKENS, padding=True,
                        return_offsets_mapping=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping")
        hidden = torch.stack(model(**enc.to(device), output_hidden_states=True).hidden_states, dim=1)  # (B, L, T, H)
        for b, text_spans in enumerate(spans[i:i + batch]):
            vectors = []
            for start, end in text_spans:
                tokens = [t for t, (a, z) in enumerate(offsets[b].tolist()) if z > a and a < end and z > start]
                vectors.append(hidden[b, :, tokens].mean(dim=1).float().cpu() if tokens else None)
            out.append(vectors)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", help="cuda or cpu (default: cuda if a GPU is available)")
    device = pick_device(parser.parse_args().device)

    data = {}
    for dataset in DATASET_NAMES:
        clean = read_jsonl(TEST_DIR / f"{dataset}_clean.jsonl")
        with_values = [i for i, ex in enumerate(clean) if ex.spans]
        keep = sorted(random.Random(0).sample(with_values, min(SAMPLE, len(with_values))))
        noisy = {kind: read_jsonl(TEST_DIR / f"{dataset}_noisy_{kind}.jsonl") for kind in NOISE_COPIES}
        data[dataset] = (clean, keep, noisy)

    results = {}  # dataset -> kind -> run -> group -> [cosine per layer]; and dataset -> "baseline" -> run
    for run in RUNS:
        tokenizer, model = load(run, device)
        for dataset, (clean, keep, noisy) in data.items():
            examples = [clean[i] for i in keep]
            clean_vecs = value_vectors(tokenizer, model, device, [ex.text for ex in examples],
                                       [[(s.start, s.end) for s in ex.spans] for ex in examples])
            # baseline: clean vectors of two different values with the same label
            by_label = {}
            for ex, vecs in zip(examples, clean_vecs):
                for s, v in zip(ex.spans, vecs):
                    if v is not None:
                        by_label.setdefault(s.label, []).append(v)
            rng, sims = random.Random(0), []
            labels = [label for label, vs in by_label.items() if len(vs) > 1]
            for _ in range(PAIRS):
                a, b = rng.sample(by_label[rng.choice(labels)], 2)
                sims.append(torch.cosine_similarity(a, b, dim=-1))
            results.setdefault(dataset, {}).setdefault("baseline", {})[run] = torch.stack(sims).mean(0).tolist()

            for kind, copy in noisy.items():
                pairs = [copy[i] for i in keep]
                assert all(c.id == n.id and [s.label for s in c.spans] == [s.label for s in n.spans]
                           for c, n in zip(examples, pairs))
                noisy_vecs = value_vectors(tokenizer, model, device, [ex.text for ex in pairs],
                                           [[(s.start, s.end) for s in ex.spans] for ex in pairs])
                groups = {"edited": [], "context": []}
                for c, n, cv, nv in zip(examples, pairs, clean_vecs, noisy_vecs):
                    if c.text == n.text:
                        continue  # the noise found nothing to edit in this text
                    for cs, ns, a, b in zip(c.spans, n.spans, cv, nv):
                        if a is None or b is None:
                            continue
                        same = c.text[cs.start:cs.end] == n.text[ns.start:ns.end]
                        groups["context" if same else "edited"].append(torch.cosine_similarity(a, b, dim=-1))
                results[dataset].setdefault(kind, {})[run] = {
                    g: {"n": len(v), "cosine": torch.stack(v).mean(0).tolist() if v else None} for g, v in groups.items()}
        print(f"{run}: done")
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # mean over the seeds of each fine-tuned version, and the normalized similarity
    summary = {}
    for dataset, by_kind in results.items():
        base = {m: [statistics.mean(results[dataset]["baseline"][r][layer] for r in runs) for layer in range(5)]
                for m, runs in MODELS.items()}
        summary[dataset] = {"baseline": base}
        for kind in NOISE_COPIES:
            for m, runs in MODELS.items():
                for g in ("edited", "context"):
                    per_run = [by_kind[kind][r][g] for r in runs]
                    if any(p["cosine"] is None for p in per_run):
                        continue
                    cos = [statistics.mean(p["cosine"][layer] for p in per_run) for layer in range(5)]
                    norm = [(c - b) / (1 - b) for c, b in zip(cos, base[m])]
                    summary[dataset].setdefault(kind, {}).setdefault(m, {})[g] = {
                        "n": per_run[0]["n"], "cosine": cos, "normalized": norm}

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    (ANALYSIS_DIR / "representations.json").write_text(json.dumps({"summary": summary, "runs": results}, indent=1) + "\n")
    lines = ["# Inside BERT: how far noise moves a PII value, layer by layer", "",
             "Normalized similarity of the clean and the noisy vector of the same value (1: unchanged, 0: no closer "
             "than another value of the same label), at the embeddings (L0) and after each of the 4 layers. "
             f"{SAMPLE} examples per test set; fine-tuned versions: mean of three seeds. "
             "See experiments/analyze/representations.py.", ""]
    for dataset, by_kind in summary.items():
        for kind in NOISE_COPIES:
            if kind not in by_kind:
                continue
            lines += [f"## {DATASET_NAMES[dataset]}, {kind}", "", "| Model | values | L0 | L1 | L2 | L3 | L4 |", "|---|---|---:|---:|---:|---:|---:|"]
            for m, by_group in by_kind[kind].items():
                for g, r in by_group.items():
                    lines.append(f"| {MODEL_NAMES[m]} | {g} ({r['n']}) | " + " | ".join(f"{v:.3f}" for v in r["normalized"]) + " |")
            lines.append("")
    (ANALYSIS_DIR / "representations.md").write_text("\n".join(lines))
    print(f"wrote {ANALYSIS_DIR / 'representations.json'} and representations.md")


if __name__ == "__main__":
    main()
