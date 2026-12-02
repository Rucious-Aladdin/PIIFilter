"""Names shared by the scripts: test-set versions, detectors, fine-tuned models, and how the
tables write datasets and detectors.

Each list used to be written again in each script; they are kept here once.
"""

from .noise import NOISE_KINDS

DETECTORS = ("presidio", "bert", "gliner")  # the off-the-shelf detectors (questions 1 and 2)

NOISE_COPIES = NOISE_KINDS + ("mixed",)  # the kinds of noisy test set (question 2)
NOISY_VERSIONS = tuple(f"noisy_{kind}" for kind in NOISE_COPIES)
VERSIONS = ("clean",) + NOISY_VERSIONS  # every test-set version, without the _dates suffix

SEEDS = (0, 1, 2)  # training seeds of the fine-tuned BERT (question 3)
FINE_TUNED = {  # fine-tuned version -> its runs (folders of models/ and results/predictions/)
    version: tuple(f"{version}-s{seed}" for seed in SEEDS) for version in ("bert-clean", "bert-noisy")
}

DATASET_NAMES = {"ai4privacy": "ai4privacy", "nemotron": "Nemotron-PII", "gretel": "Gretel"}
DETECTOR_NAMES = {"presidio": "Presidio", "bert": "BERT", "gliner": "GLiNER"}
