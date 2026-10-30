
from typing import Optional

import torch

from .model import BridgeBundle, hook_name, validate_layer


def pool_activation(
    x: torch.Tensor,
    method: str = "last",
) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(
            "Expected activation shape [batch, position, d_model], "
            f"got {tuple(x.shape)}"
        )

    if x.shape[1] == 0:
        raise ValueError("Cannot pool an activation with zero positions.")

    if method == "last":
        return x[:, -1, :]

    if method == "mean":
        return x.mean(dim=1)

    raise ValueError(
        f"Unknown pooling method {method!r}. Use 'last' or 'mean'."
    )


@torch.inference_mode()
def capture_pooled(
    bundle: BridgeBundle,
    text: str,
    layer: int,
    pooling: str = "last",
    prepend_bos: bool = True,
) -> torch.Tensor:
    validate_layer(bundle, layer)

    name = hook_name(layer)

    _, cache = bundle.bridge.run_with_cache(
        text,
        names_filter=[name],
        prepend_bos=prepend_bos,
    )

    if name not in cache:
        raise KeyError(
            f"Hook {name!r} was not found in the activation cache. "
            "Inspect bundle.bridge.hook_dict to verify the hook name."
        )

    activation = cache[name]
    pooled = pool_activation(activation, pooling)

    return pooled.squeeze(0).detach().float().cpu()


def inspect_hooks(
    bundle: BridgeBundle,
    layer: Optional[int] = None,
):
    names = list(bundle.bridge.hook_dict.keys())

    if layer is None:
        return names

    prefix = f"blocks.{layer}."
    return [name for name in names if name.startswith(prefix)]
