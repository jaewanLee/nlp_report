"""Extract SNLI test contrast cases for target hypothesis tokens."""

import os
import sys
import json
import re
from collections import defaultdict, Counter
from typing import List, Dict, Set

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)


def load_filtered_tokens(filtered_tokens_path: str) -> Set[str]:
    """Load filtered high-error tokens from JSON file."""
    with open(filtered_tokens_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    filtered_tokens = data.get("filtered_tokens", [])
    tokens = {
        token_info.get("token", "").lower()
        for token_info in filtered_tokens
        if token_info.get("token")
    }
    return tokens


# Label name mapping
LABEL_NAMES = {0: "Entailment", 1: "Neutral", 2: "Contradiction"}


def tokenize_text(text: str) -> Set[str]:
    """Lowercase tokenize with alphanumeric filtering."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    return set(tokens)


def load_predictions(predictions_path: str) -> List[Dict]:
    """Load predictions JSONL file."""
    predictions = []
    with open(predictions_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            predictions.append(json.loads(line))
    return predictions


def extract_contrast_cases(
    predictions: List[Dict], target_tokens: Set[str]
) -> Dict[str, List[Dict]]:
    """
    Extract contrast cases where target tokens appear and prediction != label.

    Args:
        predictions: List of prediction dictionaries
        target_tokens: Set of target tokens to look for

    Returns:
        Dict containing:
            - "contrast_cases": list of contrast examples
            - "stats": token-level statistics
    """
    contrast_cases = []
    token_total_counts = Counter()
    token_contrast_counts = Counter()

    for pred in predictions:
        hypothesis = pred.get("hypothesis", "")
        label = pred.get("label")
        predicted_label = pred.get("predicted_label")

        if hypothesis is None or label is None or predicted_label is None:
            continue

        hypothesis_tokens = tokenize_text(hypothesis)
        matched_tokens = list(hypothesis_tokens & target_tokens)

        if not matched_tokens:
            continue

        # Update total counts even if not contrast case
        for token in matched_tokens:
            token_total_counts[token] += 1

        if label == predicted_label:
            continue  # Not a contrast case (model correct)

        # Contrast case: prediction incorrect
        contrast_example = {
            "premise": pred.get("premise", ""),
            "hypothesis": hypothesis,
            "label": label,
            "label_name": LABEL_NAMES.get(label, str(label)),
            "predicted_label": predicted_label,
            "predicted_label_name": LABEL_NAMES.get(
                predicted_label, str(predicted_label)
            ),
            "matched_tokens": matched_tokens,
        }
        contrast_cases.append(contrast_example)

        for token in matched_tokens:
            token_contrast_counts[token] += 1

    stats = []
    for token in sorted(target_tokens):
        total = token_total_counts.get(token, 0)
        contrast = token_contrast_counts.get(token, 0)
        rate = contrast / total if total > 0 else 0.0
        stats.append(
            {
                "token": token,
                "total_cases": total,
                "contrast_cases": contrast,
                "contrast_rate": rate,
            }
        )

    summary = {
        "total_contrast_cases": len(contrast_cases),
        "token_stats": stats,
    }

    return {"contrast_cases": contrast_cases, "summary": summary}


def save_results(contrast_cases: List[Dict], summary: Dict):
    """Save contrast cases and summary to files."""
    data_dir = os.path.join(script_dir, "data")
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    contrast_path = os.path.join(data_dir, "snli_test_token_contrast_cases.jsonl")
    summary_path = os.path.join(results_dir, "snli_test_token_contrast_summary.json")

    with open(contrast_path, "w", encoding="utf-8") as f:
        for case in contrast_cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(contrast_cases):,} contrast cases to: {contrast_path}")
    print(f"Saved summary to: {summary_path}")


def main():
    print("=" * 60)
    print("Extract SNLI Test Token Contrast Cases")
    print("=" * 60)

    # Paths
    predictions_path = os.path.join(
        parent_dir,
        "01_train_baseline_model",
        "results",
        "eval_predictions_test.jsonl",
    )
    filtered_tokens_path = os.path.join(
        script_dir,
        "results",
        "filtered_high_error_tokens.json",
    )

    if not os.path.exists(predictions_path):
        print(f"Error: Predictions file not found: {predictions_path}")
        print("Please run 01_train_baseline_model/eval_baseline.py first.")
        sys.exit(1)

    if not os.path.exists(filtered_tokens_path):
        print(f"Error: Filtered tokens file not found: {filtered_tokens_path}")
        print("Please run filter_high_error_tokens.py first.")
        sys.exit(1)

    # Load filtered tokens
    print(f"Loading filtered tokens from: {filtered_tokens_path}")
    target_tokens = load_filtered_tokens(filtered_tokens_path)
    print(f"Loaded {len(target_tokens)} target tokens")
    print(f"Target tokens: {sorted(list(target_tokens))[:20]}...")
    print()

    print(f"Loading predictions from: {predictions_path}")
    predictions = load_predictions(predictions_path)
    print(f"Loaded {len(predictions):,} predictions")

    results = extract_contrast_cases(predictions, target_tokens)

    print("\nSummary:")
    print(f"Total contrast cases: {results['summary']['total_contrast_cases']:,}")
    for token_stat in results["summary"]["token_stats"]:
        token = token_stat["token"]
        total = token_stat["total_cases"]
        contrast = token_stat["contrast_cases"]
        rate = token_stat["contrast_rate"] * 100
        print(
            f"  {token:10s} - total: {total:5d}, contrast: {contrast:5d}, rate: {rate:6.2f}%"
        )

    save_results(results["contrast_cases"], results["summary"])

    print("\nDone!")


if __name__ == "__main__":
    main()
