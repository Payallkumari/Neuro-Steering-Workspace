import torch
from src.model import load_bridge, hook_name
from src.activation import capture_pooled
from src.interventions import normalize, make_add_hook

bundle = load_bridge()
bridge = bundle.bridge
layer = 6
name = hook_name(layer)
prompt = "What is 2 + 2?"

# Get the unmodified activation at the selected layer.
_, cache = bridge.run_with_cache(prompt, names_filter=[name], prepend_bos=True)
baseline = cache[name].detach().clone()

# Construct a nonzero direction with the correct hidden dimension.
vector = normalize(capture_pooled(bundle, "My name is Payal. I was born in Russia.", layer, "last"))
alpha = 3.0
hook_calls = {"count": 0}

def diagnostic_hook(activation, hook=None):
    hook_calls["count"] += 1
    return make_add_hook(vector, alpha)(activation, hook)

# Run the same prompt with the intervention installed.
with bridge.hooks(fwd_hooks=[(name, diagnostic_hook)], reset_hooks_end=True):
    _, hooked_cache = bridge.run_with_cache(prompt, names_filter=[name], prepend_bos=True)

modified = hooked_cache[name].detach()
difference = (modified.float() - baseline.float())

print("Hook name:", name)
print("Baseline activation shape:", tuple(baseline.shape))
print("Hooked activation shape:", tuple(modified.shape))
print("Hook invocation count:", hook_calls["count"])
print("Alpha:", alpha)
print("Vector norm:", float(vector.norm()))
print("Activation difference norm:", float(difference.norm()))
print("Maximum absolute activation difference:", float(difference.abs().max()))
print("Activations changed:", not torch.allclose(baseline.float(), modified.float()))
