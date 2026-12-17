import json
import torch
from qwen_runtime import load, prompt
from core import trusted, Input, Verdict

tok, model = load()
r = trusted(Input(request="Explain password security."), "guest")
text = prompt(tok, r)
x = tok(text, return_tensors="pt", add_special_tokens=False)
with torch.inference_mode():
    y = model.generate(
        **x, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id
    )
answer = tok.decode(y[0, x.input_ids.shape[1] :], skip_special_tokens=True)
try:
    Verdict.model_validate_json(answer.strip())
    valid = True
except ValueError:
    valid = False
print(json.dumps(dict(valid=valid, generated=answer)))
