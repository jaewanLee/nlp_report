"""Filter bias words based on error rate in contrast cases."""

import os
import sys
import json
import re
from typing import List, Dict, Set
from collections import defaultdict

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)


def tokenize_text(text: str) -> Set[str]:
    """Simple tokenization: lowercase and split by whitespace/punctuation."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    return set(tokens)


def load_bias_words(bias_words_path: str) -> List[Dict]:
    """Load bias words from JSON file."""
    with open(bias_words_path, "r", encoding="utf-8") as f:
        bias_words = json.load(f)
    return bias_words


def load_error_cases(error_cases_path: str) -> List[Dict]:
    """Load error cases from JSONL file."""
    error_cases = []
    with open(error_cases_path, "r", encoding="utf-8") as f:
        for line in f:
            error_cases.append(json.loads(line))
    return error_cases


def calculate_contrast_case_error_rate(
    error_cases: List[Dict],
    all_predictions: List[Dict],
    bias_words: List[Dict],
) -> Dict:
    """Calculate error rate in contrast cases for each bias word."""
    label_names = {0: "Entailment", 1: "Neutral", 2: "Contradiction"}

    # Create mapping from word (lowercase) to bias word info
    bias_word_map = {}
    for word_info in bias_words:
        word = word_info["word"]
        word_lower = word.lower()
        if word_lower not in bias_word_map:
            bias_word_map[word_lower] = []
        bias_word_map[word_lower].append(word_info)

    # Create set of error case indices for fast lookup
    # We'll use premise+hypothesis as key
    error_case_set = set()
    for error_case in error_cases:
        key = (
            error_case["premise"].lower(),
            error_case["hypothesis"].lower(),
        )
        error_case_set.add(key)

    # Calculate overall model error rate
    if all_predictions:
        total_examples = len(all_predictions)
        total_errors = len(error_cases)
        overall_error_rate = (
            total_errors / total_examples if total_examples > 0 else 0.0
        )
    else:
        # Estimate from error cases (conservative estimate)
        # We don't know total, so we'll use a different approach
        print(
            "Warning: Cannot calculate exact overall error rate without full predictions."
        )
        print("Will use error cases to estimate contrast case error rates.")
        overall_error_rate = None

    # Statistics for each bias word
    word_stats = {}

    # Process all error cases to find which contain bias words
    for error_case in error_cases:
        premise = error_case["premise"]
        hypothesis = error_case["hypothesis"]
        actual_label = error_case["actual_label"]

        # Tokenize
        premise_tokens = tokenize_text(premise)
        hypothesis_tokens = tokenize_text(hypothesis)
        all_tokens = premise_tokens | hypothesis_tokens

        # Find matching bias words
        for word_lower in all_tokens:
            if word_lower in bias_word_map:
                for word_info in bias_word_map[word_lower]:
                    word = word_info["word"]
                    bias_label = word_info["bias_label"]

                    if actual_label != bias_label:
                        if word not in word_stats:
                            word_stats[word] = {
                                "word": word,
                                "bias_label": bias_label,
                                "bias_label_name": label_names[bias_label],
                                "contrast_cases": 0,
                                "contrast_errors": 0,
                            }
                        word_stats[word]["contrast_cases"] += 1
                        word_stats[word]["contrast_errors"] += 1

    # Also need to count total contrast cases (including correct ones)
    # We need to process all predictions, not just error cases
    if all_predictions:
        for pred in all_predictions:
            premise = pred.get("premise", "")
            hypothesis = pred.get("hypothesis", "")
            actual_label = pred.get("label")

            # Tokenize
            premise_tokens = tokenize_text(premise)
            hypothesis_tokens = tokenize_text(hypothesis)
            all_tokens = premise_tokens | hypothesis_tokens

            # Find matching bias words
            for word_lower in all_tokens:
                if word_lower in bias_word_map:
                    for word_info in bias_word_map[word_lower]:
                        word = word_info["word"]
                        bias_label = word_info["bias_label"]

                        if actual_label != bias_label:
                            if word not in word_stats:
                                word_stats[word] = {
                                    "word": word,
                                    "bias_label": bias_label,
                                    "bias_label_name": label_names[bias_label],
                                    "contrast_cases": 0,
                                    "contrast_errors": 0,
                                }
                            word_stats[word]["contrast_cases"] += 1
                            # Check if it's an error
                            predicted_label = pred.get("predicted_label")
                            if actual_label != predicted_label:
                                word_stats[word]["contrast_errors"] += 1

    # Calculate error rates
    for word, stats in word_stats.items():
        contrast_cases = stats["contrast_cases"]
        contrast_errors = stats["contrast_errors"]
        stats["contrast_error_rate"] = (
            contrast_errors / contrast_cases if contrast_cases > 0 else 0.0
        )

    return word_stats, overall_error_rate


def filter_high_error_words(
    word_stats: Dict, overall_error_rate: float, min_examples: int = 5
) -> List[Dict]:
    """
    Filter bias words where contrast case error rate > overall error rate.

    Args:
        word_stats: Dictionary of word statistics
        overall_error_rate: Overall model error rate
        min_examples: Minimum number of contrast cases required

    Returns:
        List of filtered bias word dictionaries
    """
    if overall_error_rate is None:
        print("Warning: Cannot filter without overall error rate.")
        print("Will return all words with contrast cases.")
        return [
            stats
            for stats in word_stats.values()
            if stats["contrast_cases"] >= min_examples
        ]

    filtered_words = []
    for word, stats in word_stats.items():
        if (
            stats["contrast_cases"] >= min_examples
            and stats["contrast_error_rate"] > overall_error_rate
        ):
            filtered_words.append(stats)

    # Sort by contrast_error_rate (descending)
    filtered_words.sort(key=lambda x: x["contrast_error_rate"], reverse=True)

    return filtered_words


def save_filtered_words(
    filtered_words: List[Dict],
    overall_error_rate: float,
    output_path: str,
):
    """
    Save filtered bias words to JSON file.

    Args:
        filtered_words: List of filtered bias word dictionaries
        overall_error_rate: Overall model error rate
        output_path: Path to output JSON file
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    result = {
        "filtered_words": filtered_words,
        "summary": {
            "total_bias_words_analyzed": len(filtered_words),
            "overall_model_error_rate": overall_error_rate,
            "filtering_criterion": "contrast_error_rate > overall_error_rate",
            "min_contrast_cases": 5,
            "selected_count": len(filtered_words),
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(filtered_words)} filtered bias words to: {output_path}")


def main():
    # ============================================
    # Manual Configuration
    # ============================================
    # Set debug mode: True for debug, False for full
    IS_DEBUG = False

    # Minimum number of contrast cases required
    MIN_EXAMPLES = 5

    # ============================================

    print("=" * 60)
    print("Filter High Error Rate Bias Words")
    print("=" * 60)
    print(f"Debug mode: {IS_DEBUG}")
    print(f"Min contrast cases: {MIN_EXAMPLES}")
    print()

    # Load bias words
    bias_words_path = os.path.join(
        parent_dir, "02_detect_bias", "results", "bias_words_latest.json"
    )

    if not os.path.exists(bias_words_path):
        print(f"Error: Bias words file not found: {bias_words_path}")
        sys.exit(1)

    print("1. Loading bias words...")
    bias_words = load_bias_words(bias_words_path)
    print(f"   Loaded {len(bias_words)} bias words")
    print()

    # Load error cases from test set evaluation
    # Use test set results (from 01_train_baseline_model/eval_baseline.py)
    error_cases_path = os.path.join(
        parent_dir, "01_train_baseline_model", "results", "error_cases_test.jsonl"
    )

    if not os.path.exists(error_cases_path):
        print(f"Error: Error cases file not found: {error_cases_path}")
        print("Please run 01_train_baseline_model/eval_baseline.py first.")
        sys.exit(1)

    print("2. Loading error cases from test set...")
    error_cases = load_error_cases(error_cases_path)
    print(f"   Loaded {len(error_cases):,} error cases")
    print()

    # Try to load all predictions for overall error rate calculation
    # Use test set results (from 01_train_baseline_model/eval_baseline.py)
    print("3. Loading all predictions from test set (for overall error rate)...")
    test_predictions_path = os.path.join(
        parent_dir, "01_train_baseline_model", "results", "all_predictions_test.jsonl"
    )

    if os.path.exists(test_predictions_path):
        all_predictions = []
        with open(test_predictions_path, "r", encoding="utf-8") as f:
            for line in f:
                all_predictions.append(json.loads(line))
        print(f"   Loaded {len(all_predictions):,} predictions from test set")
    else:
        print("   Warning: Test set predictions not found, will estimate")
        all_predictions = None
    print()

    # Calculate contrast case error rates
    print("4. Calculating contrast case error rates...")
    word_stats, overall_error_rate = calculate_contrast_case_error_rate(
        error_cases, all_predictions, bias_words
    )

    if overall_error_rate is not None:
        print(f"   Overall model error rate: {overall_error_rate*100:.2f}%")
    print(f"   Analyzed {len(word_stats)} bias words with contrast cases")
    print()

    # Filter high error rate words
    print("5. Filtering high error rate words...")
    filtered_words = filter_high_error_words(
        word_stats, overall_error_rate, MIN_EXAMPLES
    )

    print(f"   Selected {len(filtered_words)} words")
    print(f"   (Contrast error rate > {overall_error_rate*100:.2f}% if available)")
    print()

    # Print summary
    print("=" * 60)
    print("Filtered Bias Words Summary")
    print("=" * 60)
    for i, word_stats in enumerate(filtered_words[:10], 1):
        print(
            f"{i}. {word_stats['word']:15s} "
            f"(bias → {word_stats['bias_label_name']:15s}) "
            f"Contrast Error Rate: {word_stats['contrast_error_rate']*100:>6.2f}% "
            f"({word_stats['contrast_cases']} cases)"
        )
    if len(filtered_words) > 10:
        print(f"... and {len(filtered_words) - 10} more")
    print()

    # Save results
    output_path = os.path.join(script_dir, "results", "filtered_bias_words.json")
    save_filtered_words(filtered_words, overall_error_rate, output_path)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)
    print(f"Filtered words saved to: {output_path}")


if __name__ == "__main__":
    main()
