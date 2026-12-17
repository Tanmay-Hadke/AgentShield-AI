# AgentShield Qwen3.5-2B LoRA

This experimental adapter aims to predict a structured verdict for a proposed agent action. It was trained with Adaption AutoScientist on 2,098 supervised examples in one iteration and one epoch. The LoRA configuration used rank 16, alpha 32, dropout 0 and learning rate 0.00001. The exported adapter contains 10,911,744 parameters across 96 projections. See [adapter checksums](docs/evidence/adapter_checks.json).

## Results

AutoScientist reported a 46.8% best win rate against a 70% target. The platform metric does not establish classification accuracy. Independent evaluation was stopped after eight paired validation examples. Both models produced zero schema-valid verdicts in this sample. Decoding used a JSON request in a user message, thinking disabled, greedy generation and a 96-token output limit. Formatting, truncation or field inconsistencies could cause failure. No test, challenge or external evaluation result is available for Qwen.

The export names togethercomputer/Qwen3.5-2B without a revision. The [public Qwen base](https://huggingface.co/Qwen/Qwen3.5-2B) at revision 15852e8c16360a2fea060d615a32b45270f8a8fc matched the projection shapes and loaded with PEFT. Exact training-base equivalence remains unverified.

## Earlier local experiments

These figures use different models and the original 2,118 training examples. Synthetic phrasing and 20 repeated context passages limit generalization. The SmolLM2 experiment trained a nine-category projection on frozen hidden states. The sparse fallback used TF-IDF and logistic regression. Their fixed verdict templates do not measure generative JSON reliability.

![Decision accuracy for the earlier SmolLM2 base, tuned projection and sparse classifier](docs/evidence/accuracy.png)

[Local evaluation with intervals](docs/evidence/evaluation_report.md). The tiny offline demo was not included in these experiments.
