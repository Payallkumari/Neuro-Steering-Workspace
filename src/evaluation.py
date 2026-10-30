import re
import numpy as np
from typing import Dict
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

_EMBEDDER = None

def lexical_overlap(a, b):
    wa = set(re.findall(r"\b\w+\b", a.lower()))
    wb = set(re.findall(r"\b\w+\b", b.lower()))
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0

def semantic_similarity(a, b):
    global _EMBEDDER
    if SentenceTransformer is None:
        return lexical_overlap(a, b)
    try:
        if _EMBEDDER is None:
            _EMBEDDER = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        emb = _EMBEDDER.encode([a, b], normalize_embeddings=True)
        return float(np.dot(emb[0], emb[1]))
    except Exception:
        return lexical_overlap(a, b)

def expected_answer_hit(text, expected):
    if not expected:
        return np.nan
    return float(expected.lower() in text.lower())

def intervention_metrics(baseline, intervened, expected=None, injected_text=None) -> Dict[str, float]:
    result = {
        "semantic_similarity": semantic_similarity(baseline, intervened),
        "lexical_overlap": lexical_overlap(baseline, intervened),
        "output_changed": float(baseline.strip() != intervened.strip()),
    }
    if expected is not None:
        result["baseline_expected_hit"] = expected_answer_hit(baseline, expected)
        result["intervened_expected_hit"] = expected_answer_hit(intervened, expected)
        result["correctness_delta"] = result["intervened_expected_hit"] - result["baseline_expected_hit"]
    if injected_text:
        tokens = [t for t in re.findall(r"\b\w+\b", injected_text.lower()) if len(t) > 2]
        hits = sum(1 for t in set(tokens) if re.search(rf"\b{re.escape(t)}\b", intervened.lower()))
        result["injected_token_intrusion"] = hits / max(1, len(set(tokens)))
    return result
