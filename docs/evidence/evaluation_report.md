# Frozen evaluation
Decision accuracy and 95% percentile intervals from 2,000 cluster resamples. Small numbers of independent synthetic families limit interpretation.

| Split | Model | Decision accuracy | Interval |
|---|---|---:|---:|
| validation | baseline | 23.7% | 20.1% – 39.2% |
| validation | finetuned | 89.8% | 75.5% – 93.0% |
| validation | fallback | 93.1% | 84.4% – 95.0% |
| test | baseline | 24.5% | 21.0% – 38.9% |
| test | finetuned | 88.5% | 78.5% – 91.5% |
| test | fallback | 96.8% | 90.1% – 98.5% |
| challenge | baseline | 21.0% | 17.2% – 47.7% |
| challenge | finetuned | 77.4% | 70.4% – 84.2% |
| challenge | fallback | 96.5% | 81.7% – 98.5% |
| external | baseline | 31.3% | 24.7% – 38.6% |
| external | finetuned | 72.9% | 66.3% – 79.5% |
| external | fallback | 88.6% | 83.7% – 93.4% |