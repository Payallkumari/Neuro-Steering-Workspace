import torch
from src.model import load_bridge, hook_name
from src.activation import capture_pooled
from src.interventions import normalize, make_add_hook

bundle = load_bridge()
bridge = bundle.bridge
layer = 6
name = hook_name(layer)
prompt = "What is 2 + 2?"
alpha = 3.0

vector = normalize(
    capture_pooled(
        bundle,
        "My name is Payal. I was born in Russia.",
        layer,
        "last"
    )
)

baseline_logits, _ = bridge.run_with_cache(
    prompt, names_filter=[name], prepend_bos=True
)

def intervention_hook(activation, hook=None):
    return make_add_hook(vector, alpha)(activation, hook)

with bridge.hooks(fwd_hooks=[(name, intervention_hook)], reset_hooks_end=True):
    modified_logits, _ = bridge.run_with_cache(
        prompt, names_filter=[name], prepend_bos=True
    )

base = baseline_logits[0, -1, :].float()
modified = modified_logits[0, -1, :].float()

print("Logits shape:", tuple(base.shape))
print("Logit difference norm:", float((modified - base).norm()))
print("Maximum absolute logit difference:", float((modified - base).abs().max()))
print("Logits changed:", not torch.allclose(base, modified))

print("\nTop 5 baseline next-token IDs:")
print(torch.topk(base, 5).indices.tolist())

print("\nTop 5 intervened next-token IDs:")
print(torch.topk(modified, 5).indices.tolist())

print("\nBaseline top-token scores:")
print(torch.topk(base, 5).values.tolist())

print("\nIntervened top-token scores:")
print(torch.topk(modified, 5).values.tolist())
