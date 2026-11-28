from dataclasses import dataclass

import torch

from .model import BridgeBundle, hook_name, validate_layer


@dataclass
class InterventionVector:
    vector: torch.Tensor
    source_id: str
    kind: str
    norm: float
    metadata: dict


def normalize(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    v = v.float().flatten()
    norm = v.norm()

    if not torch.isfinite(norm):
        raise ValueError("Vector contains NaN or infinity.")

    if norm.item() < eps:
        raise ValueError("Cannot normalize a near-zero vector.")

    return v / norm


def contrastive_direction(
    positive: torch.Tensor,
    control: torch.Tensor,
    normalize_vector: bool = True,
) -> torch.Tensor:

    if positive.numel() != control.numel():
        raise ValueError(
            "Positive and control activations have different dimensions."
        )

    vector = positive.float().flatten() - control.float().flatten()

    if not torch.isfinite(vector).all():
        raise ValueError("Contrastive vector contains invalid values.")

    return normalize(vector) if normalize_vector else vector


def random_matched_direction(
    reference: torch.Tensor,
    seed: int,
) -> torch.Tensor:

    generator = torch.Generator(device="cpu").manual_seed(seed)

    vector = torch.randn(
        reference.numel(),
        generator=generator,
        dtype=torch.float32,
    )

    return normalize(vector)


def validate_vector(
    bundle: BridgeBundle,
    vector: torch.Tensor,
) -> None:

    d_model = int(bundle.bridge.cfg.d_model)

    if vector.numel() != d_model:
        raise ValueError(
            f"Vector dimension is {vector.numel()}, "
            f"but model hidden dimension is {d_model}."
        )

    if not torch.isfinite(vector).all():
        raise ValueError("Intervention vector contains invalid values.")


def make_add_hook(vector: torch.Tensor, alpha: float):

    def hook(activation, hook=None):

        v = vector.to(
            device=activation.device,
            dtype=activation.dtype,
        )

        if activation.ndim == 3:
            v = v.view(1, 1, -1)

        elif activation.ndim == 2:
            v = v.view(1, -1)

        else:
            raise ValueError(
                f"Unexpected activation shape: {activation.shape}"
            )

        return activation + alpha * v

    return hook


def make_replace_last_hook(vector: torch.Tensor, alpha: float):

    def hook(activation, hook=None):

        if activation.ndim != 3:
            raise ValueError(
                "Expected activation shape [batch, position, hidden]."
            )

        if activation.shape[1] == 0:
            raise ValueError("Activation has no token positions.")

        v = vector.to(
            device=activation.device,
            dtype=activation.dtype,
        ).view(1, -1)

        output = activation.clone()

        output[:, -1, :] += alpha * v

        return output

    return hook


def _set_seed(seed: int) -> None:

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def generate_with_intervention(
    bundle,
    prompt,
    layer,
    vector,
    alpha,
    max_new_tokens=60,
    do_sample=False,
    temperature=1.0,
    top_p=1.0,
    seed=42,
    position_mode="all",
    prepend_bos=True,
):

    validate_layer(bundle, layer)
    validate_vector(bundle, vector)

    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1.")

    if position_mode == "all":
        intervention_hook = make_add_hook(vector, alpha)

    elif position_mode == "last":
        intervention_hook = make_replace_last_hook(vector, alpha)

    else:
        raise ValueError(
            "position_mode must be 'all' or 'last'."
        )

    _set_seed(seed)

    name = hook_name(layer)

    with bundle.bridge.hooks(
        fwd_hooks=[(name, intervention_hook)],
        reset_hooks_end=True,
    ):

        output_tokens, input_tokens = bundle.bridge.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            return_type="tokens",
            return_input_tokens=True,
            verbose=False,
            prepend_bos=prepend_bos,
        )

    return output_tokens, input_tokens


@torch.inference_mode()
def generate_baseline(
    bundle,
    prompt,
    max_new_tokens=60,
    do_sample=False,
    temperature=1.0,
    top_p=1.0,
    seed=42,
    prepend_bos=True,
):

    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1.")

    _set_seed(seed)

    output_tokens, input_tokens = bundle.bridge.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        return_type="tokens",
        return_input_tokens=True,
        verbose=False,
        prepend_bos=prepend_bos,
    )

    return output_tokens, input_tokens