from dataclasses import dataclass

import torch


@dataclass
class BridgeBundle:
    bridge: object
    model_id: str
    revision: str
    device: torch.device
    dtype: torch.dtype


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    return torch.device(requested)


def resolve_dtype(name: str) -> torch.dtype:
    dtypes = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "auto": torch.float32,
    }

    if name not in dtypes:
        raise ValueError(f"Unsupported dtype: {name}")

    return dtypes[name]


def load_bridge(
    model_id=DEFAULT_MODEL,
    revision="main",
    device="auto",
    dtype="float32",
) -> BridgeBundle:

    dev = resolve_device(device)
    dt = resolve_dtype(dtype)

    from transformer_lens.model_bridge import TransformerBridge

    bridge = TransformerBridge.boot_transformers(
        model_id,
        revision=revision,
        device=dev,
        dtype=dt,
    )

    bridge.eval()

    return BridgeBundle(
        bridge=bridge,
        model_id=model_id,
        revision=revision,
        device=dev,
        dtype=dt,
    )


def hook_name(layer: int) -> str:
    return f"blocks.{layer}.hook_out"


def validate_layer(bundle: BridgeBundle, layer: int) -> None:
    n_layers = int(bundle.bridge.cfg.n_layers)

    if layer < 0 or layer >= n_layers:
        raise ValueError(
            f"Layer {layer} is out of range for "
            f"{bundle.model_id}; available layers: 0 to {n_layers - 1}"
        )