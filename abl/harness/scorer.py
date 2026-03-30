import re
from scipy.stats import spearmanr


def _normalize_str(s: str) -> str:
    """Lowercase and normalize whitespace/punctuation for fuzzy matching."""
    return s.strip().lower().replace(" ", "_").replace("#", "").replace("-", "_")


def _normalize_dict_keys(d: dict) -> dict:
    """Normalize all string keys in a dict for case/format-insensitive matching."""
    return {_normalize_str(str(k)): v for k, v in d.items()}


def _normalize_list(lst: list) -> list:
    """Normalize all string items in a list."""
    return [_normalize_str(str(x)) if isinstance(x, str) else x for x in lst]


def score_per_item_accuracy(extracted: dict[str, str], truth: dict[str, str]) -> float:
    if not truth:
        return 1.0 if not extracted else 0.0
    # Normalize both keys and values for case-insensitive comparison
    norm_ext = {_normalize_str(str(k)): _normalize_str(str(v)) for k, v in extracted.items()}
    norm_truth = {_normalize_str(str(k)): _normalize_str(str(v)) for k, v in truth.items()}
    correct = sum(1 for k in norm_truth if norm_ext.get(k) == norm_truth[k])
    return correct / len(norm_truth)


def score_jaccard(extracted: list, truth: list) -> float:
    ext_set = set(_normalize_list(extracted))
    truth_set = set(_normalize_list(truth))
    union = ext_set | truth_set
    if not union:
        return 1.0
    return len(ext_set & truth_set) / len(union)


def score_precision_recall(extracted: list, truth: list) -> tuple[float, float]:
    ext_set = set(_normalize_list(extracted))
    truth_set = set(_normalize_list(truth))
    if not ext_set:
        return 0.0, 0.0
    tp = len(ext_set & truth_set)
    precision = tp / len(ext_set)
    recall = tp / len(truth_set) if truth_set else 0.0
    return precision, recall


def score_spearman_rank(extracted: list, truth: list) -> float:
    truth_norm = _normalize_list(truth)
    ext_norm = _normalize_list(extracted)
    truth_rank = {item: i for i, item in enumerate(truth_norm)}
    common = [item for item in ext_norm if item in truth_rank]
    if len(common) < 2:
        return 1.0 if common else 0.0
    extracted_ranks = list(range(len(common)))
    truth_ranks = [truth_rank[item] for item in common]
    corr, _ = spearmanr(extracted_ranks, truth_ranks)
    return float(corr)


def score_rubric(extracted: dict[str, int], truth: dict[str, int]) -> float:
    if not truth:
        return 1.0
    total_possible = sum(truth.values())
    if total_possible == 0:
        return 1.0

    # First try key-name matching (normalized)
    norm_ext = _normalize_dict_keys(extracted)
    norm_truth = _normalize_dict_keys(truth)
    total_earned = sum(min(norm_ext.get(k, 0), v) for k, v in norm_truth.items())

    # If key matching found nothing, fall back to positional matching.
    # This handles the case where the scorer uses "Chain A" but truth uses "chain_1" —
    # the keys are semantically equivalent (first chain, second chain, etc.) but
    # lexically different. Match by position: sort both by key, pair up.
    if total_earned == 0 and norm_ext:
        ext_values = [v for _, v in sorted(norm_ext.items())]
        truth_values = [v for _, v in sorted(norm_truth.items())]
        # Match up to the shorter list
        pairs = min(len(ext_values), len(truth_values))
        total_earned = sum(min(ext_values[i], truth_values[i]) for i in range(pairs))

    return total_earned / total_possible


def compute_task_score(formula: str, sub_scores: dict[str, float]) -> float:
    match = re.match(r"mean\((.+)\)", formula)
    if match:
        keys = [k.strip() for k in match.group(1).split(",")]
        values = [sub_scores[k] for k in keys]
        return sum(values) / len(values)
    raise ValueError(f"Unknown score formula: {formula}")
