import sys
from pathlib import Path

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json

import pandas as pd
import torch

from src.model import load_bridge
from src.interventions import (
    generate_baseline,
    generate_with_intervention,
    random_matched_direction,
)
from src.evaluation import intervention_metrics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # Small diagnostic sweep.
    layers = [4, 6, 8] if args.layer is None else [args.layer]
    alphas = [-5, 0, 5] if args.alpha is None else [args.alpha]

    questions_path = PROJECT_ROOT / "data" / "benchmarks" / "questions.jsonl"
    information_path = PROJECT_ROOT / "data" / "interventions" / "information.jsonl"

    questions = [
        json.loads(line)
        for line in questions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    information = [
        json.loads(line)
        for line in information_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Only three questions for the diagnostic experiment.
    questions = questions[:3]

    # Use the first information example.
    info = information[0]

    bundle = load_bridge()

    rows = []

    for layer in layers:
        print(f"\n========== LAYER {layer} ==========")

        vector_path = (
            PROJECT_ROOT
            / "vectors"
            /  bundle.model_id.replace("/", "_")
            / "information"
            / f"{info['id']}_layer_{layer:02d}.pt"
        )

        if not vector_path.exists():
            print(f"Vector not found: {vector_path}")
            print(
                f"Build it first with:\n"
                f"python experiments/build_information_vectors.py --layer {layer}"
            )
            continue

        vector = torch.load(
            vector_path,
            map_location="cpu",
            weights_only=True,
        )

        random_vector = random_matched_direction(
            vector,
            seed=args.seed,
        )

        for q in questions:
            question = q["question"]

            print(f"\nQuestion: {question}")

            baseline = generate_baseline(
                bundle,
                question,
                max_new_tokens=20,
                do_sample=False,
                seed=args.seed,
            )

            print("Baseline:")
            print(baseline)

            for alpha in alphas:
                print(f"\n--- alpha={alpha} ---")

                information_output = generate_with_intervention(
                    bundle,
                    question,
                    layer,
                    vector,
                    alpha,
                    max_new_tokens=20,
                    do_sample=False,
                    seed=args.seed,
                    position_mode="last",
                )

                random_output = generate_with_intervention(
                    bundle,
                    question,
                    layer,
                    random_vector,
                    alpha,
                    max_new_tokens=20,
                    do_sample=False,
                    seed=args.seed,
                    position_mode="last",
                )

                info_metrics = intervention_metrics(
                    baseline,
                    information_output,
                    injected_text=info.get("positive", ""),
                )

                random_metrics = intervention_metrics(
                    baseline,
                    random_output,
                )

                print("Information:")
                print(information_output)

                print("Random:")
                print(random_output)

                print(
                    "Information changed:",
                    info_metrics["output_changed"],
                )

                print(
                    "Random changed:",
                    random_metrics["output_changed"],
                )

                rows.append(
                    {
                        "layer": layer,
                        "alpha": alpha,
                        "seed": args.seed,
                        "question": question,
                        "baseline": baseline,
                        "information": information_output,
                        "random": random_output,
                        "information_output_changed":
                            info_metrics["output_changed"],
                        "random_output_changed":
                            random_metrics["output_changed"],
                        "information_semantic_similarity":
                            info_metrics["semantic_similarity"],
                        "random_semantic_similarity":
                            random_metrics["semantic_similarity"],
                    }
                )

    output_dir = PROJECT_ROOT / "results"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "diagnostic_sweep.csv"

    pd.DataFrame(rows).to_csv(
        output_path,
        index=False,
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()