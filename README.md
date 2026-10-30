# Neuro-Steering Workspace — Controlled Internal Activation Intervention

This version implements the clarified research question: **if the prompt and model weights remain fixed, can an intervention on an internal activation change the model's response, and can an information-derived intervention be distinguished from a magnitude-matched random perturbation?**

TransformerLens 3.x is the activation instrumentation layer. Models are loaded with `TransformerBridge.boot_transformers(...)`; activation capture uses `run_with_cache()` and temporary interventions use TransformerLens hook APIs. New TransformerLens 3 code is expected to use TransformerBridge rather than HookedTransformer. See the official references below.

## Core experiment

For a fixed question `Q`:

1. Generate a baseline with no hook.
2. Convert an information text `I` into an activation-derived direction at a selected layer.
3. Generate the same `Q` with `h' = h + alpha*v_I`.
4. Generate the same `Q` with a random vector having the same norm as `v_I`.
5. Compare output change, semantic preservation, task correctness, and possible intrusion of injected information.
6. Repeat across questions, layers, strengths, and seeds.

The project deliberately does **not** claim that an activation vector is automatically a clean representation of a fact. Establishing specificity is part of the experiment.

## Architecture

```text
Same question Q
      |
      v
Frozen TransformerBridge model
      |
      v
Selected TransformerLens hook
      |
      +------------------+-------------------+
      |                  |                   |
   baseline        information vector    random matched vector
      |                  |                   |
      +------------------+-------------------+
                         |
                         v
                    generation
                         |
                         v
               controlled evaluation
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The first model download requires internet access and Hugging Face cache space.

## 1. Inspect TransformerLens hooks

```powershell
python experiments/inspect_hooks.py --layer 6
```

The code uses the canonical bridge hook `blocks.6.hook_out` for GPT-2. Do not generalize that name to another architecture without inspecting its hook registry.

## 2. Build information directions

```powershell
python experiments/build_information_vectors.py --layer 6
```

This uses matched positive/neutral information pairs and stores normalized contrastive directions plus metadata.

## 3. Run the first experiment

```powershell
python experiments/run_information_demo.py --question "What is 2 + 2?" --info-id personal_01 --layer 6 --alpha 2
```

This prints baseline, information intervention, and a matched random control.

## 4. Run a small sweep

```powershell
python experiments/sweep_interventions.py --layer 6 --info-id personal_01
```

Results are written to `results/*.csv`.

## 5. Streamlit

```powershell
streamlit run app.py
```

The UI is intentionally small. It is an experiment front end, not the research engine.

## Research controls

The minimum serious experiment should vary:

- intervention type: none / information / random / behavioral
- layer
- alpha
- question
- seed
- position mode

Keep the model ID, model revision, tokenizer settings, prompt, and decoding settings fixed within a comparison.

## What counts as evidence?

A different answer is evidence only of an **output effect**. To argue for information-specific steering, compare it against a matched random perturbation and repeat across held-out questions and seeds. Also check whether the original task remains correct and whether the injected information appears in the response.

## Official TransformerLens references

- https://transformerlensorg.github.io/TransformerLens/content/getting_started.html
- https://transformerlensorg.github.io/TransformerLens/content/migrating_to_v3.html
- https://transformerlensorg.github.io/TransformerLens/content/model_structure.html
- https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.model_bridge.bridge.html
- https://github.com/TransformerLensOrg/TransformerLens
