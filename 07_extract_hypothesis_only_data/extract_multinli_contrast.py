"""Extract MultiNLI train contrast cases based on filtered high-error tokens."""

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

try:
    from data.data_loader import load_snli_dataset
    import datasets
except ImportError:
    model_dir = os.path.dirname(script_dir)
    parent_dir = os.path.dirname(model_dir)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from data.data_loader import load_snli_dataset
    import datasets


def tokenize_text(text: str) -> Set[str]:
    """Simple tokenization: lowercase and split by whitespace/punctuation."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    return set(tokens)


def load_filtered_tokens(filtered_tokens_path: str) -> Dict[str, int]:
    """
    Load filtered high-error tokens and extract token -> error_label mapping.

    Returns:
        Dict mapping token -> error_label (label where this token causes most errors)
    """
    with open(filtered_tokens_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    filtered_tokens_list = data.get("filtered_tokens", [])
    token_to_error_label = {}

    for token_info in filtered_tokens_list:
        token = token_info.get("token", "").lower()
        error_label = token_info.get("error_label")
        if token and error_label is not None:
            token_to_error_label[token] = error_label

    return token_to_error_label


def extract_matching_tokens(
    token_to_error_label: Dict[str, int], hypothesis_tokens_path: str
) -> Dict[str, int]:
    """
    Extract tokens that appear in both filtered_high_error_tokens.json and hypothesis_only_tokens.json,
    along with their error labels.

    Args:
        token_to_error_label: Dict mapping token -> error_label
        hypothesis_tokens_path: Path to hypothesis_only_tokens.json

    Returns:
        Dict mapping token -> error_label (only tokens that appear in both files)
    """
    # Load hypothesis-only tokens
    with open(hypothesis_tokens_path, "r", encoding="utf-8") as f:
        hypothesis_data = json.load(f)

    # Extract tokens from hypothesis_only_tokens.json
    hypothesis_tokens_set = {
        token.lower() for token, _ in hypothesis_data.get("top_tokens", [])
    }

    # Extract tokens from filtered_high_error_tokens.json that also appear in hypothesis_only_tokens.json
    matching_tokens = {}
    for token, error_label in token_to_error_label.items():
        if token in hypothesis_tokens_set:
            matching_tokens[token] = error_label

    print(f"Found {len(matching_tokens)} tokens that appear in both files")
    print(f"Matching tokens (first 10): {list(matching_tokens.keys())[:10]}...")

    return matching_tokens


def load_multinli_dataset(split: str = "train"):
    """
    Load MultiNLI dataset.

    Args:
        split: Dataset split to load ("train", "validation_matched", "validation_mismatched")

    Returns:
        Dataset
    """
    print(f"Loading MultiNLI {split} split...")
    try:
        dataset = datasets.load_dataset("nyu-mll/multi_nli", split=split)
    except Exception as e:
        print(f"Error loading MultiNLI: {e}")
        print("Trying alternative method...")
        # Alternative: try loading via GLUE
        try:
            dataset = datasets.load_dataset("glue", "mnli", split=split)
        except Exception as e2:
            print(f"Error loading via GLUE: {e2}")
            raise

    print(f"Loaded {len(dataset):,} examples")
    return dataset


def filter_multinli_contrast_examples(
    dataset,
    token_to_error_label: Dict[str, int],
    split: str = "train",
) -> List[Dict]:
    """
    Filter MultiNLI adversarial examples where matching tokens appear with their error labels.

    An adversarial example is one where:
    - A matching token appears in premise or hypothesis
    - The example's label matches the token's error_label (where the token causes most errors)
    - Only Entailment/Contradiction labels (Neutral excluded, unless error_label is Neutral)

    Args:
        dataset: MultiNLI dataset
        token_to_error_label: Dict mapping token -> error_label
        split: Dataset split name

    Returns:
        List of adversarial examples
    """
    contrast_examples = []
    label_names = {0: "Entailment", 1: "Neutral", 2: "Contradiction"}

    # Create set of tokens for fast lookup
    tokens_set = set(token_to_error_label.keys())

    print(
        f"Processing {len(token_to_error_label)} matching tokens with error labels..."
    )
    print(f"Tokens (first 10): {list(token_to_error_label.keys())[:10]}...")
    print()

    # Track statistics
    stats = {token: 0 for token in token_to_error_label.keys()}

    print(f"Processing {split} split ({len(dataset)} examples)...")
    processed_count = 0

    for example in dataset:
        # Skip examples with invalid labels
        label = example.get("label")
        if label == -1:
            continue

        premise = example.get("premise", "")
        hypothesis = example.get("hypothesis", "")

        # Tokenize both premise and hypothesis
        premise_tokens = tokenize_text(premise)
        hypothesis_tokens = tokenize_text(hypothesis)
        all_tokens = premise_tokens | hypothesis_tokens

        # Find matching tokens
        found_tokens = all_tokens & tokens_set

        # For each matching token, check if the example's label matches the token's error_label
        for token in found_tokens:
            error_label = token_to_error_label.get(token)
            if error_label is not None and label == error_label:
                contrast_example = {
                    "premise": premise,
                    "hypothesis": hypothesis,
                    "label": label,
                    "label_name": label_names[label],
                    "token": token,
                    "error_label": error_label,
                    "error_label_name": label_names[error_label],
                    "split": split,
                }
                contrast_examples.append(contrast_example)
                stats[token] += 1
                break  # Only count once per example (first matching token with correct label)

        processed_count += 1
        # Progress indicator
        if processed_count % 50000 == 0:
            print(f"  Processed {processed_count:,} examples...")

    # Print statistics
    print("\n" + "=" * 60)
    print("MultiNLI Train Adversarial Examples Statistics:")
    print("=" * 60)
    total_found = sum(stats.values())
    print(f"Total adversarial examples found: {total_found:,}")
    print(f"\nExamples per token (with error_label):")
    for token in sorted(token_to_error_label.keys()):
        count = stats[token]
        error_label = token_to_error_label[token]
        if count > 0:
            print(
                f"  {token:20s} (error_label={label_names[error_label]}): {count:4d} examples"
            )

    return contrast_examples


def save_contrast_examples(contrast_examples: List[Dict], output_path: str):
    """
    Save adversarial examples to JSONL file.

    Args:
        contrast_examples: List of adversarial example dictionaries
        output_path: Path to output JSONL file
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for example in contrast_examples:
            # Save only essential fields for training
            training_example = {
                "premise": example["premise"],
                "hypothesis": example["hypothesis"],
                "label": example["label"],
            }
            f.write(json.dumps(training_example, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(contrast_examples):,} adversarial examples to: {output_path}")


def main():
    # ============================================
    # Configuration
    # ============================================
    IS_DEBUG = False  # Set to True for debug mode

    # Paths
    filtered_tokens_path = os.path.join(
        script_dir, "results", "filtered_high_error_tokens.json"
    )
    hypothesis_tokens_path = os.path.join(
        script_dir, "results", "hypothesis_only_tokens.json"
    )
    output_path = os.path.join(
        script_dir, "data", "multinli_contrast_set_hypothesis_only.jsonl"
    )

    # ============================================

    print("=" * 60)
    print("Extract MultiNLI Train Contrast Cases (Hypothesis-Only Tokens)")
    print("=" * 60)
    print(f"Debug mode: {IS_DEBUG}")
    print()

    # Check if files exist
    if not os.path.exists(filtered_tokens_path):
        print(f"Error: Filtered tokens file not found: {filtered_tokens_path}")
        print("Please run filter_high_error_tokens.py first.")
        sys.exit(1)

    if not os.path.exists(hypothesis_tokens_path):
        print(f"Error: Hypothesis tokens file not found: {hypothesis_tokens_path}")
        print("Please run extract_hypothesis_only_tokens.py first.")
        sys.exit(1)

    # Load filtered tokens with error labels
    print("Loading filtered tokens with error labels...")
    token_to_error_label = load_filtered_tokens(filtered_tokens_path)
    print(f"Loaded {len(token_to_error_label)} tokens with error labels")
    print()

    if not token_to_error_label:
        print("Error: No filtered tokens found!")
        sys.exit(1)

    # Extract matching tokens (appear in both files) with their error labels
    print("Extracting matching tokens with error labels...")
    matching_tokens = extract_matching_tokens(
        token_to_error_label, hypothesis_tokens_path
    )
    print()

    if not matching_tokens:
        print("Error: No matching tokens found!")
        sys.exit(1)

    # Load MultiNLI train dataset
    train_dataset = load_multinli_dataset(split="train")

    # Filter adversarial examples (only examples with error_label for each token)
    print("\n" + "=" * 60)
    print("Filtering Adversarial Examples")
    print("=" * 60)
    print("Only extracting examples where label matches token's error_label")
    print()
    contrast_examples = filter_multinli_contrast_examples(
        train_dataset, matching_tokens, split="train"
    )

    # Save contrast examples
    save_contrast_examples(contrast_examples, output_path)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
