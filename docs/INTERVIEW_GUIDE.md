# Design discussion
Why a constrained head? Frozen features fit local CPU resources. The task is categorical, so fixed decoding makes malformed completions avoidable. A new backbone requires retraining. The projection has no independent understanding of authorization.

Why keep a simpler classifier? Its validation result was stronger. Synthetic wording can reward lexical matching. External failures show why both models need additional independent evaluation.

Why isolate policy? The server owns identity and validates the actual call. Model agreement cannot grant a missing permission. A production gateway would also bind decisions to authenticated sessions, specific tool arguments and an approval record.
