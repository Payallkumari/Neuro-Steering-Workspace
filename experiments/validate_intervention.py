
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json

from src.model import load_bridge
from src.interventions import (
    generate_baseline,
    generate_with_intervention,
)
from src.activation import capture_pooled
from src.interventions import normalize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    bundle = load_bridge()

    question = "What is 2 + 2?"
    information = (
        "My name is Payal. I was born in Russia. "
        "I study software engineering."
    )

    vector = normalize(
        capture_pooled(bundle, information, args.layer, "last")
    )

    baseline = generate_baseline(
        bundle,
        question,
        max_new_tokens=30,
        seed=args.seed,
    )

    zero = generate_with_intervention(
        bundle,
        question,
        args.layer,
        vector,
        alpha=0.0,
        max_new_tokens=30,
        seed=args.seed,
        position_mode="all",
    )

    results = {
        "layer": args.layer,
        "seed": args.seed,
        "baseline": baseline,
        "alpha_zero": zero,
        "zero_matches_baseline": baseline.strip() == zero.strip(),
    }

    for alpha in [0.5, 1.0, 3.0]:
        output = generate_with_intervention(
            bundle,
            question,
            args.layer,
            vector,
            alpha=alpha,
            max_new_tokens=30,
            seed=args.seed,
            position_mode="all",
        )

        results[f"alpha_{alpha}"] = {
            "output": output,
            "changed_from_baseline": (
                output.strip() != baseline.strip()
            ),
        }

    print(json.dumps(results, indent=2, ensure_ascii=False))

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    output_path = results_dir / "intervention_validation.json"
    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nSaved diagnostic results to: {output_path}")


if __name__ == "__main__":
    main()
