from dataclasses import dataclass
from typing import Optional
import torch

@dataclass
class BridgeBundle:
    bridge: object
    model_id: str
    revision: str
    device: torch.device
    dtype: torch.dtype


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def resolve_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16, "auto": torch.float32}[name]


def load_bridge(model_id="openai-community/gpt2", revision="main", device="auto", dtype="float32") -> BridgeBundle:
    dev = resolve_device(device)
    dt = resolve_dtype(dtype)
    from transformer_lens.model_bridge import TransformerBridge
    bridge = TransformerBridge.boot_transformers(model_id, revision=revision, device=dev, dtype=dt)
    bridge.eval()
    return BridgeBundle(bridge, model_id, revision, dev, dt)


def hook_name(layer: int) -> str:
    return f"blocks.{layer}.hook_out"


def validate_layer(bundle: BridgeBundle, layer: int) -> None:
    n = int(bundle.bridge.cfg.n_layers)
    if layer < 0 or layer >= n:
        raise ValueError(f"Layer {layer} is out of range for {bundle.model_id}; n_layers={n}")
