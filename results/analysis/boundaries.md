# Edges of addresses and e-mails (question 3, label conventions)

Share of the gold values of each clean test set (comparison A) by what the detections with the same label do to them; fine-tuned versions: mean of three seeds. See experiments/analyze/boundaries.py.

## ai4privacy, ADDRESS (1533 gold values)

| Model | exact | shorter | split | longer | other label | missed |
|---|---:|---:|---:|---:|---:|---:|
| BERT (original) | 57.1% | 4.4% | 1.6% | 27.4% | 1.2% | 8.2% |
| (a) clean | 95.7% | 0.4% | 0.3% | 1.6% | 0.0% | 2.0% |
| (b) clean+noisy | 95.4% | 0.7% | 0.2% | 1.7% | 0.0% | 2.1% |

## ai4privacy, EMAIL (1185 gold values)

| Model | exact | shorter | split | longer | other label | missed |
|---|---:|---:|---:|---:|---:|---:|
| BERT (original) | 98.7% | 0.3% | 0.0% | 0.9% | 0.0% | 0.0% |
| (a) clean | 99.9% | 0.0% | 0.0% | 0.1% | 0.0% | 0.0% |
| (b) clean+noisy | 99.9% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## Nemotron-PII, ADDRESS (324 gold values)

| Model | exact | shorter | split | longer | other label | missed |
|---|---:|---:|---:|---:|---:|---:|
| BERT (original) | 63.3% | 5.2% | 4.3% | 24.7% | 0.0% | 2.5% |
| (a) clean | 70.2% | 14.2% | 10.8% | 0.2% | 1.5% | 3.1% |
| (b) clean+noisy | 75.0% | 8.8% | 10.4% | 0.7% | 1.7% | 3.3% |

## Nemotron-PII, EMAIL (1091 gold values)

| Model | exact | shorter | split | longer | other label | missed |
|---|---:|---:|---:|---:|---:|---:|
| BERT (original) | 95.4% | 2.7% | 0.5% | 0.3% | 0.2% | 1.0% |
| (a) clean | 65.0% | 19.7% | 10.5% | 0.1% | 2.6% | 2.1% |
| (b) clean+noisy | 83.2% | 9.6% | 5.5% | 0.3% | 0.4% | 1.1% |

## Nemotron-PII, EMAIL with a dot (479 gold values)

| Model | exact | shorter | split | longer | other label | missed |
|---|---:|---:|---:|---:|---:|---:|
| BERT (original) | 95.0% | 3.5% | 0.6% | 0.2% | 0.4% | 0.2% |
| (a) clean | 52.9% | 24.1% | 17.3% | 0.0% | 3.8% | 1.9% |
| (b) clean+noisy | 78.1% | 13.4% | 7.4% | 0.1% | 0.7% | 0.3% |

## Gretel, ADDRESS (2322 gold values)

| Model | exact | shorter | split | longer | other label | missed |
|---|---:|---:|---:|---:|---:|---:|
| BERT (original) | 84.3% | 2.3% | 1.3% | 7.8% | 0.8% | 3.5% |
| (a) clean | 14.8% | 52.5% | 22.5% | 0.8% | 0.8% | 8.6% |
| (b) clean+noisy | 14.5% | 50.3% | 24.3% | 0.9% | 0.8% | 9.1% |

## Gretel, EMAIL (837 gold values)

| Model | exact | shorter | split | longer | other label | missed |
|---|---:|---:|---:|---:|---:|---:|
| BERT (original) | 86.0% | 1.1% | 0.2% | 12.2% | 0.0% | 0.5% |
| (a) clean | 71.1% | 14.4% | 7.7% | 0.1% | 0.3% | 6.4% |
| (b) clean+noisy | 81.9% | 11.4% | 3.0% | 0.2% | 0.2% | 3.4% |

## Gretel, EMAIL with a dot (273 gold values)

| Model | exact | shorter | split | longer | other label | missed |
|---|---:|---:|---:|---:|---:|---:|
| BERT (original) | 87.9% | 0.7% | 0.0% | 11.4% | 0.0% | 0.0% |
| (a) clean | 52.7% | 19.2% | 15.8% | 0.0% | 0.9% | 11.5% |
| (b) clean+noisy | 70.0% | 20.9% | 6.3% | 0.0% | 0.4% | 2.4% |
