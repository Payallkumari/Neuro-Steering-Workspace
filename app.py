
from pathlib import Path

import streamlit as st
import torch

from src.model import load_bridge
from src.interventions import (
    generate_baseline,
    generate_with_intervention,
    random_matched_direction,
)
from src.evaluation import intervention_metrics


ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Neuro-Steering Workspace",
    page_icon="🧠",
    layout="wide",
)

st.title("Neuro-Steering Workspace")
st.caption(
    "Controlled internal-activation intervention: same prompt, "
    "frozen model, modified hidden state."
)


@st.cache_resource
def get_model():
    return load_bridge()


def decode_token_tensor(tokens, bridge):
    """Decode generated token IDs into readable text."""
    tokens = tokens.detach().cpu()

    # Remove a batch dimension when there is only one sequence.
    if tokens.ndim == 2 and tokens.shape[0] == 1:
        tokens = tokens[0]

    # TransformerLens models commonly support to_string().
    try:
        text = bridge.to_string(tokens)
        if isinstance(text, str):
            return text.strip()
        if isinstance(text, (tuple, list)) and text:
            return str(text[0]).strip()
    except Exception:
        pass

    # Fallback to the Hugging Face tokenizer if available.
    tokenizer = getattr(bridge, "tokenizer", None)
    if tokenizer is not None:
        return tokenizer.decode(
            tokens.reshape(-1).tolist(),
            skip_special_tokens=True,
        ).strip()

    raise TypeError(
        "Could not decode token IDs. Check the model bridge tokenizer "
        "and the generation function's return format."
    )


def to_text(value, bridge):
    """Normalize common generation outputs to a string."""

    if isinstance(value, str):
        return value.strip()

    if torch.is_tensor(value):
        return decode_token_tensor(value, bridge)

    if isinstance(value, dict):
        for key in (
            "text",
            "output_text",
            "generated_text",
            "answer",
            "output",
        ):
            if key in value:
                return to_text(value[key], bridge)

    if isinstance(value, (tuple, list)):
        # Prefer a string if the function returned one.
        for item in value:
            if isinstance(item, str):
                return item.strip()

        # Otherwise look for generated token IDs.
        for item in value:
            if torch.is_tensor(item):
                return decode_token_tensor(item, bridge)

        # Support nested tuples/lists.
        for item in value:
            if isinstance(item, (tuple, list, dict)):
                try:
                    return to_text(item, bridge)
                except (TypeError, ValueError):
                    continue

    raise TypeError(
        f"Unsupported generation result: {type(value).__name__}. "
        "Inspect the return statement in src/interventions.py."
    )


b = get_model()

with st.sidebar:
    st.header("Intervention")

    layer = st.slider(
        "Transformer layer",
        0,
        int(b.bridge.cfg.n_layers) - 1,
        min(6, int(b.bridge.cfg.n_layers) - 1),
    )

    # Preserved your original default of 0.0.
    alpha = st.slider(
        "Intervention strength (α)",
        -5.0,
        5.0,
        0.0,
        0.25,
    )

    seed = st.number_input("Seed", 0, 100000, 42)
    max_new = st.slider("Max new tokens", 10, 120, 40, 5)
    mode = st.selectbox("Position mode", ["all", "last"])

    st.caption(f"Hook: blocks.{layer}.hook_out")


st.subheader("Experiment inputs")

question = st.text_area(
    "Question",
    "What is 2 + 2?",
    height=90,
)

info = st.text_area(
    "Information to inject",
    "My name is Payal. I was born in Russia. I study software engineering.",
    height=110,
)


if st.button("Run controlled experiment", type="primary"):
    try:
        with st.spinner("Generating baseline and interventions..."):

            base_raw = generate_baseline(
                b,
                question,
                max_new_tokens=max_new,
                seed=int(seed),
            )

            from src.activation import capture_pooled
            from src.interventions import normalize

            vector = normalize(
                capture_pooled(b, info, layer, "last")
            )

            injected_raw = generate_with_intervention(
                b,
                question,
                layer,
                vector,
                alpha,
                max_new_tokens=max_new,
                seed=int(seed),
                position_mode=mode,
            )

            random_raw = generate_with_intervention(
                b,
                question,
                layer,
                random_matched_direction(vector, int(seed) + 1000),
                alpha,
                max_new_tokens=max_new,
                seed=int(seed),
                position_mode=mode,
            )

        # Convert outputs to strings BEFORE displaying or evaluating.
        base = to_text(base_raw, b.bridge)
        injected = to_text(injected_raw, b.bridge)
        rnd = to_text(random_raw, b.bridge)

        st.subheader("Generated answers")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("#### Baseline")
            st.text_area(
                "Baseline answer",
                value=base or "(Empty output)",
                height=220,
                disabled=True,
                label_visibility="collapsed",
                key="baseline_output",
            )

        with c2:
            st.markdown("#### Information intervention")
            st.text_area(
                "Intervention answer",
                value=injected or "(Empty output)",
                height=220,
                disabled=True,
                label_visibility="collapsed",
                key="intervention_output",
            )

        with c3:
            st.markdown("#### Matched random control")
            st.text_area(
                "Random control answer",
                value=rnd or "(Empty output)",
                height=220,
                disabled=True,
                label_visibility="collapsed",
                key="random_output",
            )

        st.subheader("Measurements")

        # Basic comparisons can be shown even if advanced metrics fail.
        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Information output changed",
            "Yes" if base != injected else "No",
        )
        m2.metric(
            "Random output changed",
            "Yes" if base != rnd else "No",
        )
        m3.metric("Alpha", f"{alpha:.2f}")

        try:
            info_metrics = intervention_metrics(
                base,
                injected,
                injected_text=info,
            )
            random_metrics = intervention_metrics(base, rnd)

            with st.expander("Detailed evaluation metrics"):
                st.json({
                    "information_vs_baseline": info_metrics,
                    "random_vs_baseline": random_metrics,
                })

        except Exception as metric_error:
            st.warning(
                "Answers were generated, but the detailed metrics failed. "
                "The answers above are still available."
            )
            st.code(
                f"{type(metric_error).__name__}: {metric_error}"
            )

        st.info(
            "A changed answer alone does not prove that the injected "
            "information was successfully transferred. Compare against "
            "the baseline and random control, and test held-out questions."
        )

    except Exception as error:
        st.error("The experiment could not be completed.")
        st.code(f"{type(error).__name__}: {error}")
        st.caption(
            "If this persists, inspect the return values of the generation "
            "functions in src/interventions.py."
        )
