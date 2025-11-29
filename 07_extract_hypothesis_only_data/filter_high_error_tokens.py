"""Filter tokens that appear in both hypothesis-only correct cases and inoculated model error cases."""

import os
import sys
import json
import re
from typing import List, Dict, Set
from collections import defaultdict, Counter

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)


def tokenize_text(text: str) -> Set[str]:
    """Simple tokenization: lowercase and split by whitespace/punctuation."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    return set(tokens)


def load_hypothesis_only_tokens(hypothesis_tokens_path: str) -> Dict:
    """Load tokens from hypothesis-only correct cases."""
    with open(hypothesis_tokens_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def load_inoculated_predictions(predictions_path: str) -> List[Dict]:
    """
    Load inoculated model predictions.

    Returns:
        List of prediction dictionaries
    """
    predictions = []
    with open(predictions_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            predictions.append(json.loads(line))
    return predictions


def extract_tokens_from_error_cases(predictions: List[Dict]) -> Dict[str, int]:
    """
    Extract tokens from error cases (where predicted_label != label).

    Args:
        predictions: List of prediction dictionaries

    Returns:
        Dict mapping token -> count in error cases
    """
    error_tokens = Counter()

    for pred in predictions:
        label = pred.get("label")
        predicted_label = pred.get("predicted_label")

        # Only process error cases
        if label is None or predicted_label is None or label == predicted_label:
            continue

        # Extract tokens from hypothesis (since we're looking for hypothesis-only bias)
        hypothesis = pred.get("hypothesis", "")
        tokens = tokenize_text(hypothesis)

        # Count tokens in error cases
        for token in tokens:
            error_tokens[token] += 1

    return dict(error_tokens)


def analyze_token_error_labels(
    predictions: List[Dict], tokens: Set[str]
) -> Dict[str, int]:
    """
    Analyze which label causes errors for each token.

    For each token, find the most common label in error cases where the token appears.
    This determines which label examples to extract for adversarial training/evaluation.

    Args:
        predictions: List of all predictions from inoculated model
        tokens: Set of tokens to analyze

    Returns:
        Dict mapping token -> label (most common error label for that token)
    """
    token_error_labels = defaultdict(Counter)

    for pred in predictions:
        label = pred.get("label")
        predicted_label = pred.get("predicted_label")

        # Only process error cases
        if label is None or predicted_label is None or label == predicted_label:
            continue

        hypothesis = pred.get("hypothesis", "")
        hypothesis_tokens = tokenize_text(hypothesis)

        # For each matching token, record the actual label (where error occurred)
        for token in tokens:
            if token in hypothesis_tokens:
                token_error_labels[token][label] += 1

    # Get most common error label for each token
    token_to_error_label = {}
    for token, label_counts in token_error_labels.items():
        if label_counts:
            most_common_label = label_counts.most_common(1)[0][0]
            token_to_error_label[token] = most_common_label

    return token_to_error_label


def calculate_token_error_rates(
    all_predictions: List[Dict], tokens: Set[str]
) -> Dict[str, Dict]:
    """
    Calculate error rate for each token.

    For each token:
    - Count total cases where token appears in hypothesis
    - Count error cases where token appears in hypothesis
    - Calculate error rate = error_count / total_count

    Args:
        all_predictions: List of all predictions
        tokens: Set of tokens to analyze

    Returns:
        Dict mapping token -> {"total_count": int, "error_count": int, "error_rate": float}
    """
    token_stats = defaultdict(lambda: {"total_count": 0, "error_count": 0})

    for pred in all_predictions:
        hypothesis = pred.get("hypothesis", "")
        label = pred.get("label")
        predicted_label = pred.get("predicted_label")

        if hypothesis is None or label is None or predicted_label is None:
            continue

        # Tokenize hypothesis only
        hypothesis_tokens = tokenize_text(hypothesis)

        is_error = label != predicted_label

        # Update stats for each matching token
        for token in tokens:
            if token in hypothesis_tokens:
                token_stats[token]["total_count"] += 1
                if is_error:
                    token_stats[token]["error_count"] += 1

    # Calculate error rates
    token_error_rates = {}
    for token, stats in token_stats.items():
        total = stats["total_count"]
        errors = stats["error_count"]
        error_rate = errors / total if total > 0 else 0.0
        token_error_rates[token] = {
            "total_count": total,
            "error_count": errors,
            "error_rate": error_rate,
        }

    return token_error_rates


def calculate_model_average_error_rate(all_predictions: List[Dict]) -> float:
    """
    Calculate overall model error rate.

    Args:
        all_predictions: List of all predictions

    Returns:
        Average error rate (float)
    """
    total = len(all_predictions)
    errors = sum(
        1 for p in all_predictions if p.get("label") != p.get("predicted_label")
    )
    return errors / total if total > 0 else 0.0


def filter_high_error_tokens(
    hypothesis_tokens_data: Dict,
    error_tokens: Dict[str, int],
    all_predictions: List[Dict],
    min_error_rate: float = None,
    min_total_count: int = 5,
) -> Dict:
    """
    Filter tokens that:
    1. Appear in both hypothesis-only correct cases and error cases
    2. Have error rate > model average error rate
    3. Have total_count >= min_total_count (for statistical significance)

    Args:
        hypothesis_tokens_data: Data from hypothesis_only_tokens.json
        error_tokens: Dict of tokens from error cases (token -> count)
        all_predictions: All predictions from inoculated model evaluation
        min_error_rate: Minimum error rate threshold (if None, uses model average)
        min_total_count: Minimum total count for a token to be included (default: 5)

    Returns:
        Dict with filtered tokens and statistics
    """
    # Extract tokens from hypothesis-only correct cases
    hypothesis_tokens = {
        token.lower(): count
        for token, count in hypothesis_tokens_data.get("top_tokens", [])
    }

    # Find overlapping tokens (appear in both hypothesis-only correct and error cases)
    overlapping_tokens = set(hypothesis_tokens.keys()) & set(error_tokens.keys())

    print(f"Hypothesis-only tokens: {len(hypothesis_tokens)}")
    print(f"Error case tokens: {len(error_tokens)}")
    print(f"Overlapping tokens: {len(overlapping_tokens)}")
    print()

    if not overlapping_tokens:
        print("No overlapping tokens found!")
        return {
            "filtered_tokens": [],
            "overlapping_tokens": [],
            "model_average_error_rate": 0.0,
            "summary": {},
        }

    # Calculate model average error rate
    model_avg_error_rate = calculate_model_average_error_rate(all_predictions)
    print(
        f"Model average error rate: {model_avg_error_rate:.4f} ({model_avg_error_rate*100:.2f}%)"
    )
    print()

    # Use model average as minimum if not specified
    if min_error_rate is None:
        min_error_rate = model_avg_error_rate

    # Calculate error rates for overlapping tokens
    print("Calculating error rates for overlapping tokens...")
    token_error_rates = calculate_token_error_rates(all_predictions, overlapping_tokens)

    # Analyze error labels for filtered tokens (before filtering)
    print("Analyzing error labels for overlapping tokens...")
    token_error_label_map = analyze_token_error_labels(
        all_predictions, overlapping_tokens
    )
    print(f"Found error label mapping for {len(token_error_label_map)} tokens")
    print()

    # Filter tokens with error rate > model average AND total_count >= min_total_count
    filtered_tokens = []
    for token in overlapping_tokens:
        stats = token_error_rates.get(token, {})
        error_rate = stats.get("error_rate", 0.0)
        total_count = stats.get("total_count", 0)

        if error_rate > min_error_rate and total_count >= min_total_count:
            error_label = token_error_label_map.get(token, None)
            error_label_name = (
                {0: "Entailment", 1: "Neutral", 2: "Contradiction"}.get(
                    error_label, None
                )
                if error_label is not None
                else None
            )

            filtered_tokens.append(
                {
                    "token": token,
                    "hypothesis_only_count": hypothesis_tokens.get(token, 0),
                    "error_case_count": error_tokens.get(token, 0),
                    "total_count": total_count,
                    "error_count": stats.get("error_count", 0),
                    "error_rate": error_rate,
                    "error_label": error_label,  # Label where this token causes most errors
                    "error_label_name": error_label_name,
                }
            )

    # Sort by error rate (descending)
    filtered_tokens.sort(key=lambda x: x["error_rate"], reverse=True)

    # Prepare overlapping tokens info (for reference)
    overlapping_tokens_info = []
    for token in overlapping_tokens:
        stats = token_error_rates.get(token, {})
        overlapping_tokens_info.append(
            {
                "token": token,
                "hypothesis_only_count": hypothesis_tokens.get(token, 0),
                "error_case_count": error_tokens.get(token, 0),
                "total_count": stats.get("total_count", 0),
                "error_count": stats.get("error_count", 0),
                "error_rate": stats.get("error_rate", 0.0),
            }
        )
    overlapping_tokens_info.sort(key=lambda x: x["error_rate"], reverse=True)

    # Analyze error labels for filtered tokens
    print("Analyzing error labels for filtered tokens...")
    token_error_label_map = analyze_token_error_labels(
        all_predictions,
        set(
            filtered_tokens_info["token"]
            for filtered_tokens_info in [
                {
                    "token": token,
                    "hypothesis_only_count": hypothesis_tokens.get(token, 0),
                    "error_case_count": error_tokens.get(token, 0),
                    "total_count": token_error_rates.get(token, {}).get(
                        "total_count", 0
                    ),
                    "error_count": token_error_rates.get(token, {}).get(
                        "error_count", 0
                    ),
                    "error_rate": token_error_rates.get(token, {}).get(
                        "error_rate", 0.0
                    ),
                }
                for token in overlapping_tokens
                if token_error_rates.get(token, {}).get("error_rate", 0.0)
                > min_error_rate
                and token_error_rates.get(token, {}).get("total_count", 0)
                >= min_total_count
            ]
        ),
    )

    # Add error_label to filtered_tokens
    for token_info in filtered_tokens:
        token = token_info["token"]
        token_info["error_label"] = token_error_label_map.get(token, None)
        token_info["error_label_name"] = {
            0: "Entailment",
            1: "Neutral",
            2: "Contradiction",
        }.get(token_info["error_label"], None)

    return {
        "filtered_tokens": filtered_tokens,
        "overlapping_tokens": overlapping_tokens_info,
        "model_average_error_rate": model_avg_error_rate,
        "min_error_rate_threshold": min_error_rate,
        "min_total_count_threshold": min_total_count,
        "summary": {
            "total_overlapping": len(overlapping_tokens),
            "filtered_count": len(filtered_tokens),
            "filtered_percentage": (
                len(filtered_tokens) / len(overlapping_tokens) * 100
                if overlapping_tokens
                else 0
            ),
        },
    }


def main():
    # ============================================
    # Configuration
    # ============================================
    IS_DEBUG = False  # Set to True for debug mode

    # Minimum total count for a token to be included (for statistical significance)
    MIN_TOTAL_COUNT = 5  # Tokens with fewer than 5 occurrences are excluded

    # Paths
    hypothesis_tokens_path = os.path.join(
        script_dir, "results", "hypothesis_only_tokens.json"
    )
    inoculated_predictions_path = os.path.join(
        parent_dir,
        "06_eval_inoculated_model",
        "results",
        "eval_predictions_snli_test.jsonl",
    )

    # ============================================

    print("=" * 60)
    print("Filter High Error Rate Tokens")
    print("=" * 60)
    print(f"Debug mode: {IS_DEBUG}")
    print()

    # Check if files exist
    if not os.path.exists(hypothesis_tokens_path):
        print(f"Error: Hypothesis tokens file not found: {hypothesis_tokens_path}")
        print("Please run extract_hypothesis_only_tokens.py first.")
        sys.exit(1)

    if not os.path.exists(inoculated_predictions_path):
        print(
            f"Error: Inoculated model predictions file not found: {inoculated_predictions_path}"
        )
        print("Please run 06_eval_inoculated_model/eval_inoculated_model.py first.")
        sys.exit(1)

    # Load data
    print("Loading data...")
    hypothesis_tokens_data = load_hypothesis_only_tokens(hypothesis_tokens_path)
    all_predictions = load_inoculated_predictions(inoculated_predictions_path)
    print(f"Loaded {len(all_predictions):,} predictions")
    print()

    # Extract tokens from error cases
    print("Extracting tokens from error cases...")
    error_tokens = extract_tokens_from_error_cases(all_predictions)
    print(f"Found {len(error_tokens)} unique tokens in error cases")
    print()

    # Filter high error tokens
    print("=" * 60)
    print("Filtering High Error Rate Tokens")
    print("=" * 60)
    print(f"Minimum total count threshold: {MIN_TOTAL_COUNT}")
    print()
    results = filter_high_error_tokens(
        hypothesis_tokens_data,
        error_tokens,
        all_predictions,
        min_total_count=MIN_TOTAL_COUNT,
    )

    # Display results
    print("\n" + "=" * 60)
    print("Filtering Results")
    print("=" * 60)
    print(
        f"Model average error rate: {results['model_average_error_rate']:.4f} ({results['model_average_error_rate']*100:.2f}%)"
    )
    print(f"Overlapping tokens: {results['summary']['total_overlapping']}")
    print(
        f"Filtered tokens (error rate > {results['min_error_rate_threshold']:.4f} AND total_count >= {results['min_total_count_threshold']}): {results['summary']['filtered_count']}"
    )
    print(f"Filtered percentage: {results['summary']['filtered_percentage']:.2f}%")
    print()

    if results["filtered_tokens"]:
        print("Top 20 filtered tokens (by error rate):")
        for i, token_info in enumerate(results["filtered_tokens"][:20], 1):
            print(
                f"  {i:2d}. {token_info['token']:20s} - "
                f"error_rate: {token_info['error_rate']:.4f} ({token_info['error_rate']*100:.2f}%), "
                f"total: {token_info['total_count']:4d}, "
                f"errors: {token_info['error_count']:4d}"
            )
    else:
        print("No tokens found with error rate above threshold.")

    # Save results
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    output_path = os.path.join(results_dir, "filtered_high_error_tokens.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_path}")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
