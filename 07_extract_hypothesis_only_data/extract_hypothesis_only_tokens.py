"""Extract tokens from hypothesis-only correct predictions."""

import os
import sys
import json
import subprocess
import tempfile
import re
from collections import Counter
from typing import List, Dict

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from data.data_loader import load_snli_dataset
except ImportError:
    model_dir = os.path.dirname(script_dir)
    parent_dir = os.path.dirname(model_dir)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from data.data_loader import load_snli_dataset

# Common stopwords to exclude
STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "by",
    "from",
    "as",
    "is",
    "was",
    "are",
    "were",
    "been",
    "be",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "could",
    "should",
    "may",
    "might",
    "must",
    "can",
    "this",
    "that",
    "these",
    "those",
    "i",
    "you",
    "he",
    "she",
    "it",
    "we",
    "they",
    "me",
    "him",
    "her",
    "us",
    "them",
    "my",
    "your",
    "his",
    "her",
    "its",
    "our",
    "their",
    "what",
    "which",
    "who",
    "whom",
    "whose",
    "where",
    "when",
    "why",
    "how",
    "all",
    "each",
    "every",
    "both",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "no",
    "nor",
    "not",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "s",
    "t",
    "can",
    "will",
    "just",
    "don",
    "should",
    "now",
}


def extract_tokens(text: str) -> List[str]:
    """Simple tokenization: lowercase and split by whitespace/punctuation."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    return [
        token for token in tokens if token.isalpha()
    ]  # Only include alphabetic tokens


def load_snli_test_split(is_debug=False, sample_ratio=0.1):
    """Load SNLI test split."""
    print("Loading SNLI test split...")
    dataset = load_snli_dataset(is_debug=is_debug, sample_ratio=sample_ratio)
    return dataset["test"]


def create_hypothesis_only_dataset(dataset, output_path):
    """
    Create dataset with empty premise (hypothesis only).
    """
    print(f"Creating hypothesis-only dataset...")
    print("  (Setting premise to empty string)")

    with open(output_path, "w", encoding="utf-8") as f:
        for example in dataset:
            json_line = {
                "premise": "",  # Set premise to empty string
                "hypothesis": example["hypothesis"],
                "label": example["label"],
            }
            f.write(json.dumps(json_line, ensure_ascii=False) + "\n")

    print(f"Saved {len(dataset):,} examples to: {output_path}")


def run_evaluation(
    model_path, dataset_path, output_dir, batch_size=32, max_length=128, seed=42
):
    """Run evaluation using run.py."""
    print(f"\nEvaluating model (hypothesis only)...")

    run_py_path = os.path.join(parent_dir, "run.py")
    cmd = [
        sys.executable,
        run_py_path,
        "--do_eval",
        "--task",
        "nli",
        "--dataset",
        dataset_path,
        "--model",
        model_path,
        "--output_dir",
        output_dir,
        "--per_device_eval_batch_size",
        str(batch_size),
        "--max_length",
        str(max_length),
        "--seed",
        str(seed),
    ]

    print(f"Running: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd, check=True, cwd=parent_dir, capture_output=True, text=True
        )
        metrics_file = os.path.join(output_dir, "eval_metrics.json")
        predictions_file = os.path.join(output_dir, "eval_predictions.jsonl")
        return metrics_file, predictions_file
    except subprocess.CalledProcessError as e:
        print(f"Error during evaluation: {e}")
        print(f"stdout: {e.stdout}")
        print(f"stderr: {e.stderr}")
        return None, None


def extract_tokens_from_correct_cases(predictions_file: str) -> Dict:
    """
    Extract tokens from cases where model correctly predicted with hypothesis only.
    """
    print("\nExtracting tokens from correct cases (hypothesis only)...")

    correct_cases = []
    all_cases = []

    with open(predictions_file, "r", encoding="utf-8") as f:
        for line in f:
            pred = json.loads(line)
            all_cases.append(pred)

            if pred.get("label") == pred.get("predicted_label"):
                correct_cases.append(pred)

    print(f"Total cases: {len(all_cases):,}")
    print(
        f"Correct cases: {len(correct_cases):,} ({len(correct_cases)/len(all_cases)*100:.2f}%)"
    )

    # Extract tokens from correct cases (hypothesis only, since premise is empty)
    tokens = []
    for case in correct_cases:
        hypothesis = case.get("hypothesis", "")
        tokens.extend(extract_tokens(hypothesis))

    # Count tokens (excluding stopwords)
    token_counts = Counter(tokens)
    filtered_token_counts = {
        token: count for token, count in token_counts.items() if token not in STOPWORDS
    }

    # Get top tokens
    top_tokens = sorted(filtered_token_counts.items(), key=lambda x: x[1], reverse=True)

    return {
        "total_cases": len(all_cases),
        "correct_cases": len(correct_cases),
        "accuracy": len(correct_cases) / len(all_cases) if len(all_cases) > 0 else 0,
        "top_tokens": top_tokens,  # All tokens (no limit)
        "summary": {
            "total_tokens": len(tokens),
            "unique_tokens": len(token_counts),
            "unique_tokens_no_stopwords": len(filtered_token_counts),
        },
    }


def main():
    # ============================================
    # Configuration
    # ============================================
    IS_DEBUG = False  # Set to True for 10% sampling

    # Model path
    model_path = os.path.join(parent_dir, "01_train_baseline_model", "checkpoint")

    # ============================================

    print("=" * 60)
    print("Extract Tokens from Hypothesis-Only Correct Cases")
    print("=" * 60)
    print(f"Debug mode: {IS_DEBUG}")
    print(f"Model path: {model_path}")
    print()

    if not os.path.exists(model_path):
        print(f"Error: Model path not found: {model_path}")
        sys.exit(1)

    # Load SNLI test split
    test_dataset = load_snli_test_split(is_debug=IS_DEBUG, sample_ratio=0.1)

    # Create hypothesis-only dataset
    temp_dataset_file = tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, dir=script_dir
    )
    temp_dataset_path = temp_dataset_file.name
    temp_dataset_file.close()

    create_hypothesis_only_dataset(test_dataset, temp_dataset_path)
    print()

    # Create output directory (save predictions for later use)
    output_dir = os.path.join(script_dir, "temp_eval_hypothesis_only")
    os.makedirs(output_dir, exist_ok=True)

    # Also create results directory
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Run evaluation
    metrics_file, predictions_file = run_evaluation(
        model_path=model_path,
        dataset_path=temp_dataset_path,
        output_dir=output_dir,
        batch_size=32,
        max_length=128,
        seed=42,
    )

    if not predictions_file or not os.path.exists(predictions_file):
        print("Error: Failed to generate predictions")
        if os.path.exists(temp_dataset_path):
            os.remove(temp_dataset_path)
        sys.exit(1)

    # Load and display metrics
    if metrics_file and os.path.exists(metrics_file):
        with open(metrics_file, "r") as f:
            metrics = json.load(f)
        accuracy = metrics.get("eval_accuracy", 0)
        print(f"\nModel accuracy (hypothesis only): {accuracy*100:.2f}%")
        print(f"Total predictions: {metrics.get('eval_samples', 0):,}")

    # Extract tokens from correct cases
    print("\n" + "=" * 60)
    print("Token Extraction from Correct Cases")
    print("=" * 60)
    token_analysis = extract_tokens_from_correct_cases(predictions_file)

    print(
        f"\nCorrect cases: {token_analysis['correct_cases']:,} / {token_analysis['total_cases']:,}"
    )
    print(f"Accuracy: {token_analysis['accuracy']*100:.2f}%")
    print(
        f"Total tokens in correct cases: {token_analysis['summary']['total_tokens']:,}"
    )
    print(
        f"Unique tokens (no stopwords): {token_analysis['summary']['unique_tokens_no_stopwords']:,}"
    )
    print()

    print("Top 30 tokens (excluding stopwords):")
    for i, (token, count) in enumerate(token_analysis["top_tokens"][:30], 1):
        freq = (
            count / token_analysis["correct_cases"]
            if token_analysis["correct_cases"] > 0
            else 0
        )
        print(f"  {i:2d}. {token:20s} - count: {count:5d}, freq: {freq:.4f}")

    # Save results
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    results = {
        "accuracy": token_analysis["accuracy"],
        "total_cases": token_analysis["total_cases"],
        "correct_cases": token_analysis["correct_cases"],
        "top_tokens": token_analysis["top_tokens"],
        "summary": token_analysis["summary"],
    }

    results_path = os.path.join(results_dir, "hypothesis_only_tokens.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {results_path}")

    # Copy predictions file to results directory for later use
    if predictions_file and os.path.exists(predictions_file):
        saved_predictions_path = os.path.join(
            results_dir, "hypothesis_only_predictions.jsonl"
        )
        import shutil

        shutil.copy2(predictions_file, saved_predictions_path)
        print(f"Predictions saved to: {saved_predictions_path}")

    # Clean up temp dataset file
    if os.path.exists(temp_dataset_path):
        os.remove(temp_dataset_path)

    # Keep output_dir for now (contains predictions that might be needed)
    # Will be cleaned up in next run or manually

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
