
from pathlib import Path

import streamlit as st
import torch

from src.model import load_bridge
from src.interventions import (
    generate_baseline,
    generate_with_intervention,
    random_matched_direction,
    normalize,
)
from src.activation import capture_pooled
from src.evaluation import intervention_metrics

from src.interventions import (
    generate_baseline,
    generate_with_intervention,
    random_matched_direction,
    normalize,
    contrastive_direction,
)


ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Neuro-Steering | Research Workspace",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# VISUAL DESIGN
# ---------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Libre+Baskerville:wght@400;700&display=swap');

:root {
    --paper: #F5F4EF;
    --surface: #FFFFFF;
    --ink: #252B26;
    --muted: #747B73;
    --line: #DFE2DA;
    --green: #405744;
    --green-soft: #E9EEE7;
    --bronze: #98784C;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--paper);
    color: var(--ink);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1450px;
    padding-top: 2.1rem;
    padding-bottom: 4rem;
}

section[data-testid="stSidebar"] {
    background: #ECEDE7;
    border-right: 1px solid var(--line);
}

section[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

h1, h2, h3 {
    color: var(--ink) !important;
}

h1 {
    font-family: 'Libre Baskerville', serif !important;
    font-size: 2.1rem !important;
    font-weight: 400 !important;
    letter-spacing: -0.8px;
}

h2 {
    font-size: 1.2rem !important;
    font-weight: 700 !important;
}

h3 {
    font-size: 0.98rem !important;
    font-weight: 700 !important;
}

p, label, .stMarkdown {
    color: var(--ink);
}

.small-label {
    color: var(--muted);
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.hero-subtitle {
    color: var(--muted);
    font-size: 0.94rem;
    margin-top: -0.4rem;
}

.section-heading {
    font-family: 'Libre Baskerville', serif;
    font-size: 1.25rem;
    color: var(--ink);
    margin-top: 1.1rem;
    margin-bottom: 0.3rem;
}

.section-note {
    color: var(--muted);
    font-size: 0.82rem;
    margin-bottom: 1rem;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 9px;
}

div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 15px 17px;
}

div[data-testid="stMetricLabel"] {
    color: var(--muted);
}

div[data-testid="stMetricValue"] {
    color: var(--green);
    font-weight: 700;
}

.stButton > button {
    background: var(--green);
    color: white;
    border: 1px solid var(--green);
    border-radius: 5px;
    padding: 0.65rem 1.2rem;
    font-weight: 600;
    min-height: 43px;
}

.stButton > button:hover {
    background: #314535;
    border-color: #314535;
    color: white;
}

.stTextArea textarea, .stTextInput input {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 6px;
    color: var(--ink);
    line-height: 1.6;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: white;
    border-color: var(--line);
}

hr {
    border-color: var(--line);
}

.output-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 700;
    color: var(--muted);
    margin-bottom: 10px;
}

.output-text {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 17px;
    min-height: 145px;
    color: var(--ink);
    font-size: 0.91rem;
    line-height: 1.7;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.output-text.steered {
    border-top: 3px solid var(--green);
}

.output-text.control {
    border-top: 3px solid var(--bronze);
}

.status-line {
    color: var(--muted);
    font-size: 0.78rem;
    border-top: 1px solid var(--line);
    padding-top: 12px;
}

div[data-testid="stExpander"] {
    background: white;
    border: 1px solid var(--line);
    border-radius: 7px;
}

footer {
    visibility: hidden;
}

@media (max-width: 800px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# MODEL
# ---------------------------------------------------------

@st.cache_resource
def get_model():
    return load_bridge()


with st.spinner("Loading research model..."):
    b = get_model()


# ---------------------------------------------------------
# TOKEN DECODING
# ---------------------------------------------------------

def decode_generated(result, bridge):
    """
    Generation returns:
        (full_output_tokens, actual_input_tokens)

    Remove the exact prompt-token prefix and decode only
    the newly generated continuation.
    """

    if isinstance(result, str):
        return result.strip()

    if not isinstance(result, (tuple, list)) or len(result) < 2:
        raise TypeError(
            "Expected (full_output_tokens, actual_input_tokens). "
            f"Received {type(result).__name__}."
        )

    output_tokens, input_tokens = result[0], result[1]

    if not torch.is_tensor(output_tokens):
        raise TypeError("Output tokens are not a tensor.")

    if not torch.is_tensor(input_tokens):
        raise TypeError("Input tokens are not a tensor.")

    output_tokens = output_tokens.detach().cpu()
    input_tokens = input_tokens.detach().cpu()

    if output_tokens.ndim == 2 and output_tokens.shape[0] == 1:
        output_tokens = output_tokens[0]

    if input_tokens.ndim == 2 and input_tokens.shape[0] == 1:
        input_tokens = input_tokens[0]

    if output_tokens.ndim != 1 or input_tokens.ndim != 1:
        raise ValueError("Expected a single token sequence.")

    if not torch.equal(
        output_tokens[:input_tokens.numel()],
        input_tokens
    ):
        raise ValueError(
            "The output does not contain the expected input-token prefix."
        )

    generated_tokens = output_tokens[input_tokens.numel():]

    tokenizer = getattr(bridge, "tokenizer", None)

    if tokenizer is not None:
        return tokenizer.decode(
            generated_tokens.tolist(),
            skip_special_tokens=True,
        ).strip()

    return bridge.to_string(generated_tokens).strip()


# ---------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------

with st.sidebar:

    st.markdown(
        "<div class='small-label'>RESEARCH INSTRUMENT</div>",
        unsafe_allow_html=True,
    )

    st.markdown("## Experiment controls")
    st.caption("Configure the activation intervention.")

    st.divider()

    st.markdown("**01 / Intervention location**")

    layer = st.slider(
        "Transformer layer",
        0,
        int(b.bridge.cfg.n_layers) - 1,
        min(6, int(b.bridge.cfg.n_layers) - 1),
    )

    mode = st.selectbox(
        "Position mode",
        ["all", "last"],
        help="Select whether to intervene across all positions or only the final position.",
    )

    st.divider()

    st.markdown("**02 / Intervention strength**")

    alpha = st.slider(
        "Alpha (α)",
        -5.0,
        5.0,
        1.0,
        0.25,
        help="Controls the strength and direction of the activation intervention.",
    )

    st.divider()

    st.markdown("**03 / Generation settings**")

    seed = st.number_input(
        "Random seed",
        min_value=0,
        max_value=100000,
        value=42,
    )

    max_new = st.slider(
        "Maximum new tokens",
        10,
        120,
        40,
        5,
    )

    st.divider()

    st.markdown("**Model information**")

    st.caption(f"Model: {b.model_id}")
    st.caption(f"Layers: {b.bridge.cfg.n_layers}")
    st.caption(f"Hidden dimension: {b.bridge.cfg.d_model}")
    st.caption(f"Device: {b.device}")
    st.caption(f"Hook: blocks.{layer}.hook_out")


# ---------------------------------------------------------
# MAIN HEADER
# ---------------------------------------------------------

st.markdown(
    "<div class='small-label'>COMPUTATIONAL BEHAVIOUR RESEARCH / 01</div>",
    unsafe_allow_html=True,
)

st.title("Neuro-Steering Workspace")

st.markdown(
    "<div class='hero-subtitle'>"
    "Investigating controlled modifications of internal transformer activations."
    "</div>",
    unsafe_allow_html=True,
)

st.write("")

# Model status row
status1, status2, status3 = st.columns(3)

with status1:
    st.metric("Transformer layers", int(b.bridge.cfg.n_layers))

with status2:
    st.metric("Hidden dimension", int(b.bridge.cfg.d_model))

with status3:
    st.metric("Active layer", layer)


st.divider()


# ---------------------------------------------------------
# EXPERIMENT INPUTS
# ---------------------------------------------------------

st.markdown(
    "<div class='section-heading'>Experiment definition</div>",
    unsafe_allow_html=True,
)

st.markdown(
    "<div class='section-note'>"
    "Specify the question and the information used to construct the intervention vector."
    "</div>",
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1], gap="large")

with left:
    question = st.text_area(
        "Evaluation prompt",
        "What is 2 + 2? Reply with only the number.",
        height=115,
        key="question",
    )

with right:
    info = st.text_area(
        "Information to inject",
        "My name is Payal. I was born in Russia. I study software engineering.",
        height=115,
        key="information",
    )


st.write("")

run_col, note_col = st.columns([1, 2])

with run_col:
    run = st.button(
        "Run controlled experiment",
        type="primary",
        use_container_width=True,
    )

with note_col:
    st.markdown(
        "<div class='status-line'>"
        "Three conditions: baseline · information intervention · matched random control"
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# EXPERIMENT EXECUTION
# ---------------------------------------------------------

if run:

    if not question.strip():
        st.error("Enter an evaluation prompt first.")

    elif not info.strip():
        st.error("Enter information for the intervention vector.")

    else:

        try:

            with st.spinner("Running the three experimental conditions..."):

                base_raw = generate_baseline(
                    b,
                    question,
                    max_new_tokens=max_new,
                    seed=int(seed),
                )

                vector = normalize(
                    capture_pooled(
                        b,
                        info,
                        layer,
                        "last",
                    )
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

                random_vector = random_matched_direction(
                    vector,
                    int(seed) + 1000,
                )

                random_raw = generate_with_intervention(
                    b,
                    question,
                    layer,
                    random_vector,
                    alpha,
                    max_new_tokens=max_new,
                    seed=int(seed),
                    position_mode=mode,
                )

            base = decode_generated(base_raw, b.bridge)
            injected = decode_generated(injected_raw, b.bridge)
            rnd = decode_generated(random_raw, b.bridge)

            st.session_state["experiment_outputs"] = {
                "baseline": base,
                "intervention": injected,
                "random": rnd,
            }

            st.session_state["experiment_metrics"] = None

            st.success("Experiment generation completed.")

        except Exception as error:
            st.error("The experiment could not be completed.")
            st.exception(error)


# ---------------------------------------------------------
# RESULTS
# ---------------------------------------------------------

if "experiment_outputs" in st.session_state:

    outputs = st.session_state["experiment_outputs"]

    st.divider()

    st.markdown(
        "<div class='section-heading'>Generated responses</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='section-note'>"
        "Outputs from the three controlled experimental conditions."
        "</div>",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown(
            "<div class='output-label'>01 / Baseline</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='output-text'>{outputs['baseline'] or '(No generated text)'}</div>",
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            "<div class='output-label'>02 / Information intervention</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='output-text steered'>{outputs['intervention'] or '(No generated text)'}</div>",
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            "<div class='output-label'>03 / Matched random control</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='output-text control'>{outputs['random'] or '(No generated text)'}</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    st.markdown(
        "<div class='section-heading'>Experimental measurements</div>",
        unsafe_allow_html=True,
    )

    base = outputs["baseline"]
    injected = outputs["intervention"]
    rnd = outputs["random"]

    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric(
            "Information output changed",
            "Yes" if base != injected else "No",
        )

    with m2:
        st.metric(
            "Random output changed",
            "Yes" if base != rnd else "No",
        )

    with m3:
        st.metric(
            "Intervention strength",
            f"{alpha:.2f}",
        )

    try:

        info_metrics = intervention_metrics(
            base,
            injected,
            injected_text=info,
        )

        random_metrics = intervention_metrics(
            base,
            rnd,
        )

        with st.expander("Detailed evaluation measurements"):

            st.markdown("**Information intervention vs baseline**")
            st.json(info_metrics)

            st.markdown("**Random control vs baseline**")
            st.json(random_metrics)

    except Exception as metric_error:

        st.warning(
            "Generated responses are available, but the detailed evaluation "
            "could not be calculated."
        )

        st.code(
            f"{type(metric_error).__name__}: {metric_error}"
        )

    st.info(
        "A change in generated text does not by itself demonstrate successful "
        "information transfer. The intervention must be compared with the "
        "baseline and matched random control."
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.write("")
st.divider()

st.markdown(
    "<div class='status-line'>"
    "NEURO-STEERING WORKSPACE &nbsp; / &nbsp; "
    "Activation-level intervention research"
    "</div>",
    unsafe_allow_html=True,
)
