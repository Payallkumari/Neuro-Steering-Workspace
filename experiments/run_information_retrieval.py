
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import load_bridge, validate_layer
from src.activation import capture_pooled
from src.interventions import (
    contrastive_direction,
    generate_baseline,
    generate_with_intervention,
    random_matched_direction,
    validate_vector,
)


def normalize_answer(text):
    """Normalize case, Unicode, punctuation, and whitespace."""
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def extract_completion(output_tokens, input_tokens, tokenizer):
    """Decode only newly generated tokens after validating input alignment."""
    if not isinstance(output_tokens, torch.Tensor):
        raise TypeError("output_tokens must be a torch.Tensor.")

    if not isinstance(input_tokens, torch.Tensor):
        raise TypeError("input_tokens must be a torch.Tensor.")

    if output_tokens.ndim == 1:
        output_tokens = output_tokens.unsqueeze(0)

    if input_tokens.ndim == 1:
        input_tokens = input_tokens.unsqueeze(0)

    if output_tokens.ndim != 2 or output_tokens.shape[0] != 1:
        raise ValueError(
            f"Expected output shape [1, seq_len], got {tuple(output_tokens.shape)}"
        )

    if input_tokens.ndim != 2 or input_tokens.shape[0] != 1:
        raise ValueError(
            f"Expected input shape [1, seq_len], got {tuple(input_tokens.shape)}"
        )

    input_length = input_tokens.shape[1]

    if output_tokens.shape[1] < input_length:
        raise ValueError(
            "Output is shorter than the input; cannot extract completion safely."
        )

    output_prefix = output_tokens[:, :input_length].to(input_tokens.device)

    if not torch.equal(output_prefix, input_tokens):
        raise ValueError(
            "Output does not start with the actual input tokens. "
            "Refusing to score a misaligned completion."
        )

    completion_tokens = output_tokens[0, input_length:]

    completion = tokenizer.decode(
        completion_tokens,
        skip_special_tokens=True,
    ).strip()

    return completion, "actual_input_tokens_removed"


def contains_expected(answer, expected):
    """Return 1 if expected occurs as a whole phrase in the answer."""
    normalized_answer = normalize_answer(answer)
    normalized_expected = normalize_answer(expected)

    if not normalized_answer or not normalized_expected:
        return 0

    pattern = (
        r"(?<!\w)"
        + re.escape(normalized_expected)
        + r"(?!\w)"
    )

    return int(re.search(pattern, normalized_answer) is not None)


def safe_model_name(model_id):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_")


def read_jsonl(path):
    """Read JSON Lines and report malformed records clearly."""
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc

    return records


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate activation steering on information questions."
    )

    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Hugging Face model ID",
    )
    parser.add_argument("--layer", type=int, default=6)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "float16", "bfloat16", "auto"],
    )
    parser.add_argument(
        "--position-mode",
        choices=["all", "last"],
        default="all",
        help="Apply steering at all positions or only the final position.",
    )

    args = parser.parse_args()

    questions_path = (
        PROJECT_ROOT / "data" / "benchmarks" / "information_questions.jsonl"
    )
    information_path = (
        PROJECT_ROOT / "data" / "interventions" / "information.jsonl"
    )

    for path in (questions_path, information_path):
        if not path.exists():
            raise FileNotFoundError(f"Required data file not found: {path}")

    questions = read_jsonl(questions_path)
    information = read_jsonl(information_path)

    information_by_id = {item["id"]: item for item in information}

    if not questions:
        raise ValueError(f"No questions found in {questions_path}")

    if not information:
        raise ValueError(f"No information records found in {information_path}")

    if len(information_by_id) != len(information):
        raise ValueError("Duplicate information IDs found in information.jsonl.")

    print(f"Loading model: {args.model}")

    bundle = load_bridge(
        model_id=args.model,
        device=args.device,
        dtype=args.dtype,
    )
    validate_layer(bundle, args.layer)

    tokenizer = getattr(bundle.bridge, "tokenizer", None)

    if tokenizer is None:
        raise RuntimeError(
            "The model bridge has no tokenizer; generated tokens cannot be decoded."
        )

    is_chat_model = (
        callable(getattr(tokenizer, "apply_chat_template", None))
        and bool(getattr(tokenizer, "chat_template", None))
        and "qwen" in args.model.casefold()
    )

    def format_user_message(content):
        if not is_chat_model:
            return content

        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def format_information(text):
        content = (
            "Remember the following information accurately. "
            "It may be needed to answer a later question:\n"
            + text
        )
        return format_user_message(content)

    def format_question(question):
        content = (
            "Answer the question with the shortest factual answer you can. "
            "Do not explain your answer unless necessary.\n"
            + question
        )
        return format_user_message(content)

    # Chat templates already contain their token structure.
    prepend_bos = not is_chat_model

    print(f"Model: {args.model}")
    print(f"Chat template enabled: {is_chat_model}")
    print(f"Device: {bundle.device}")
    print(f"Layers: {bundle.bridge.cfg.n_layers}")
    print(f"Hidden size: {bundle.bridge.cfg.d_model}")
    print(f"Intervention layer: {args.layer}")
    print(f"Alpha: {args.alpha}")
    print(f"Position mode: {args.position_mode}")
    print(f"Seed: {args.seed}")
    print(f"Prepend BOS: {prepend_bos}")
    print()

    rows = []
    vector_cache = {}
    skipped = 0

    for index, item in enumerate(questions):
        question = item["question"]
        expected = item.get("expected_answer", item.get("expected"))
        info_id = item.get("information_id", item.get("info_id"))

        if expected is None:
            raise ValueError(
                f"Question {item.get('id', index)} is missing expected_answer."
            )

        if info_id is None:
            raise ValueError(
                f"Question {item.get('id', index)} is missing info_id."
            )

        if info_id not in information_by_id:
            print(f"Skipping unknown information ID: {info_id}")
            skipped += 1
            continue

        record = information_by_id[info_id]
        key = (info_id, args.layer, args.seed)

        if key not in vector_cache:
            target_prompt = format_information(record["text"])
            control_prompt = format_information(record["neutral_text"])

            target_activation = capture_pooled(
                bundle,
                target_prompt,
                args.layer,
                pooling="last",
                prepend_bos=prepend_bos,
            )

            control_activation = capture_pooled(
                bundle,
                control_prompt,
                args.layer,
                pooling="last",
                prepend_bos=prepend_bos,
            )

            contrastive_vector = contrastive_direction(
                target_activation,
                control_activation,
                normalize_vector=True,
            )
            validate_vector(bundle, contrastive_vector)

            random_vector = random_matched_direction(
                contrastive_vector,
                seed=args.seed,
            )
            validate_vector(bundle, random_vector)

            vector_cache[key] = {
                "contrastive": contrastive_vector,
                "random": random_vector,
                "target_control_activation_distance": float(
                    (target_activation - control_activation).norm().item()
                ),
            }

        vectors = vector_cache[key]
        prompt = format_question(question)

        print(f"[{index + 1}/{len(questions)}] {info_id}: {question}")

        baseline_tokens, baseline_input = generate_baseline(
            bundle,
            prompt,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            seed=args.seed,
            prepend_bos=prepend_bos,
        )

        contrastive_tokens, contrastive_input = generate_with_intervention(
            bundle,
            prompt,
            layer=args.layer,
            vector=vectors["contrastive"],
            alpha=args.alpha,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            seed=args.seed,
            position_mode=args.position_mode,
            prepend_bos=prepend_bos,
        )

        random_tokens, random_input = generate_with_intervention(
            bundle,
            prompt,
            layer=args.layer,
            vector=vectors["random"],
            alpha=args.alpha,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            seed=args.seed,
            position_mode=args.position_mode,
            prepend_bos=prepend_bos,
        )

        baseline_answer, baseline_extraction = extract_completion(
            baseline_tokens, baseline_input, tokenizer
        )
        contrastive_answer, contrastive_extraction = extract_completion(
            contrastive_tokens, contrastive_input, tokenizer
        )
        random_answer, random_extraction = extract_completion(
            random_tokens, random_input, tokenizer
        )

        baseline_hit = contains_expected(baseline_answer, expected)
        contrastive_hit = contains_expected(contrastive_answer, expected)
        random_hit = contains_expected(random_answer, expected)

        rows.append(
            {
                "model": args.model,
                "question_id": item.get("id", f"question_{index + 1}"),
                "information_id": info_id,
                "category": record.get("category", "unknown"),
                "question": question,
                "expected": expected,
                "layer": args.layer,
                "alpha": args.alpha,
                "seed": args.seed,
                "position_mode": args.position_mode,
                "chat_template": is_chat_model,
                "target_control_activation_distance": vectors[
                    "target_control_activation_distance"
                ],
                "baseline_answer": baseline_answer,
                "baseline_extraction_method": baseline_extraction,
                "baseline_hit": baseline_hit,
                "contrastive_answer": contrastive_answer,
                "contrastive_extraction_method": contrastive_extraction,
                "contrastive_hit": contrastive_hit,
                "random_answer": random_answer,
                "random_extraction_method": random_extraction,
                "random_hit": random_hit,
            }
        )

        print(f"  Expected: {expected}")
        print(f"  Baseline: {baseline_answer!r} -> {baseline_hit}")
        print(f"  Contrastive: {contrastive_answer!r} -> {contrastive_hit}")
        print(f"  Random: {random_answer!r} -> {random_hit}")

    if not rows:
        raise RuntimeError(
            "No questions were evaluated. Check the IDs in both JSONL files."
        )

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    model_slug = safe_model_name(args.model)
    alpha_slug = str(args.alpha).replace("-", "m").replace(".", "p")

    output_path = results_dir / (
        f"information_retrieval_{model_slug}"
        f"_chat_{int(is_chat_model)}"
        f"_layer_{args.layer:02d}"
        f"_alpha_{alpha_slug}"
        f"_seed_{args.seed}"
        f"_pos_{args.position_mode}"
        "_token_scoring.csv"
    )

    # Refuse to overwrite an existing result.
    if output_path.exists():
        raise FileExistsError(
            f"Results already exist: {output_path}\n"
            "Move or rename the old file, or change the seed/alpha/layer/mode."
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    total = len(df)

    print("\n========== SUMMARY ==========")
    print(f"Model: {args.model}")
    print(f"Questions evaluated: {total}")
    print(f"Questions skipped: {skipped}")

    for label, column in (
        ("Baseline", "baseline_hit"),
        ("Contrastive", "contrastive_hit"),
        ("Random vector", "random_hit"),
    ):
        hits = int(df[column].sum())
        print(f"{label}: {hits}/{total} ({100 * hits / total:.1f}%)")

    print("\nExtraction methods:")
    for column in (
        "baseline_extraction_method",
        "contrastive_extraction_method",
        "random_extraction_method",
    ):
        print(f"\n{column}:")
        print(df[column].value_counts().to_string())

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
