"""Extract contrast sets from SNLI and MultiNLI using filtered bias words."""

import os
import sys
import json
import re
import random
import numpy as np
from typing import List, Dict, Set
from collections import defaultdict
import datasets

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from data.data_loader import load_snli_dataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


def tokenize_text(text: str) -> Set[str]:
    """Simple tokenization: lowercase and split by whitespace/punctuation."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    return set(tokens)


def load_filtered_bias_words(filtered_words_path: str) -> List[Dict]:
    """Load filtered bias words from JSON file."""
    with open(filtered_words_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "filtered_words" in data:
        return data["filtered_words"]
    elif isinstance(data, list):
        return data
    else:
        return data


def filter_snli_contrast_examples(
    dataset,
    bias_words: List[Dict],
    split: str = "train",
    is_debug: bool = False,
    max_examples_per_word: int = None,
) -> List[Dict]:
    """Filter SNLI examples that contain bias words but have opposite labels."""
    contrast_examples = []
    label_names = {0: "Entailment", 1: "Neutral", 2: "Contradiction"}

    # Create optimized data structures for fast lookup
    bias_word_lower_to_info = {}
    bias_words_lower_set = set()
    for word_info in bias_words:
        word = word_info["word"]
        word_lower = word.lower()
        bias_word_lower_to_info[word_lower] = word_info
        bias_words_lower_set.add(word_lower)

    print(f"Processing {len(bias_words)} filtered bias words...")
    print(f"Bias words: {[w['word'] for w in bias_words[:10]]}...")
    print()

    # Track statistics
    stats = {word_info["word"]: 0 for word_info in bias_words}

    if split not in dataset:
        print(f"Warning: Split '{split}' not found in dataset, skipping...")
        return contrast_examples

    print(f"Processing {split} split ({len(dataset[split])} examples)...")
    processed_count = 0

    for example in dataset[split]:
        # Skip examples with invalid labels
        if example["label"] == -1:
            continue

        premise = example["premise"]
        hypothesis = example["hypothesis"]
        label = example["label"]

        # Tokenize both premise and hypothesis (only once per example)
        premise_tokens = tokenize_text(premise)
        hypothesis_tokens = tokenize_text(hypothesis)
        all_tokens = premise_tokens | hypothesis_tokens

        # OPTIMIZATION: Find intersection of bias words and example tokens in one operation
        matching_bias_words = all_tokens & bias_words_lower_set

        # Process only matching bias words (much faster!)
        for word_lower in matching_bias_words:
            word_info = bias_word_lower_to_info[word_lower]
            word = word_info["word"]
            bias_label = word_info["bias_label"]

            # Skip if we've already collected enough examples for this word
            if max_examples_per_word and stats[word] >= max_examples_per_word:
                continue

            # Contradiction (2) bias -> Entailment (0) only
            # Entailment (0) bias -> Contradiction (2) only
            # Neutral (1) bias -> Entailment (0) or Contradiction (2)
            is_contrast = False
            if bias_label == 2:  # Contradiction bias -> Entailment only
                is_contrast = label == 0
            elif bias_label == 0:  # Entailment bias -> Contradiction only
                is_contrast = label == 2
            elif bias_label == 1:  # Neutral bias -> Entailment or Contradiction
                is_contrast = label == 0 or label == 2

            if is_contrast:
                contrast_example = {
                    "premise": premise,
                    "hypothesis": hypothesis,
                    "label": label,
                    "label_name": label_names[label],
                    "bias_word": word,
                    "bias_label": bias_label,
                    "bias_label_name": label_names[bias_label],
                }
                contrast_examples.append(contrast_example)
                stats[word] += 1
                break  # Only count once per example (first matching word)

        processed_count += 1
        # Progress indicator for large datasets
        if processed_count % 50000 == 0:
            print(f"  Processed {processed_count:,} examples...")

    # Print statistics
    print("\n" + "=" * 60)
    print("SNLI Contrast Examples Statistics:")
    print("=" * 60)
    total_found = sum(stats.values())
    print(f"Total contrast examples found: {total_found:,}")
    print(f"\nExamples per bias word:")
    for word_info in bias_words:
        word = word_info["word"]
        count = stats[word]
        if count > 0:
            print(
                f"  {word:15s} (bias → {label_names[word_info['bias_label']]:15s}): {count:4d} examples"
            )

    return contrast_examples


def filter_multinli_contrast_examples(
    dataset,
    bias_words: List[Dict],
    splits: List[str] = ["train", "validation_matched", "validation_mismatched"],
    max_examples_per_word: int = None,
) -> List[Dict]:
    """Filter MultiNLI examples that contain bias words but have opposite labels."""
    contrast_examples = []
    label_names = {0: "Entailment", 1: "Neutral", 2: "Contradiction"}

    # Create optimized data structures for fast lookup
    bias_word_lower_to_info = {}
    bias_words_lower_set = set()
    for word_info in bias_words:
        word = word_info["word"]
        word_lower = word.lower()
        bias_word_lower_to_info[word_lower] = word_info
        bias_words_lower_set.add(word_lower)

    print(f"Processing {len(bias_words)} filtered bias words...")
    print(f"Bias words: {[w['word'] for w in bias_words[:10]]}...")
    print()

    # Track statistics
    stats = {word_info["word"]: 0 for word_info in bias_words}

    for split in splits:
        if split not in dataset:
            print(f"Warning: Split '{split}' not found in dataset, skipping...")
            continue

        print(f"Processing {split} split ({len(dataset[split])} examples)...")
        processed_count = 0

        for example in dataset[split]:
            # Skip examples with invalid labels
            if example["label"] == -1:
                continue

            premise = example["premise"]
            hypothesis = example["hypothesis"]
            label = example["label"]

            # IMPORTANT: Skip Neutral labels - only include Entailment (0) or Contradiction (2)
            if label == 1:  # Neutral
                continue

            # Tokenize both premise and hypothesis (only once per example)
            premise_tokens = tokenize_text(premise)
            hypothesis_tokens = tokenize_text(hypothesis)
            all_tokens = premise_tokens | hypothesis_tokens

            # OPTIMIZATION: Find intersection of bias words and example tokens in one operation
            matching_bias_words = all_tokens & bias_words_lower_set

            # Process only matching bias words (much faster!)
            for word_lower in matching_bias_words:
                word_info = bias_word_lower_to_info[word_lower]
                word = word_info["word"]
                bias_label = word_info["bias_label"]

                # Skip if we've already collected enough examples for this word
                if max_examples_per_word and stats[word] >= max_examples_per_word:
                    continue

                # Contradiction (2) bias -> Entailment (0) only
                # Entailment (0) bias -> Contradiction (2) only
                # Neutral (1) bias -> Entailment (0) or Contradiction (2) - but Neutral labels are excluded above
                is_contrast = False
                if bias_label == 2:  # Contradiction bias -> Entailment only
                    is_contrast = label == 0
                elif bias_label == 0:  # Entailment bias -> Contradiction only
                    is_contrast = label == 2
                elif (
                    bias_label == 1
                ):  # Neutral bias -> Entailment or Contradiction (Neutral excluded)
                    is_contrast = label == 0 or label == 2

                if is_contrast:
                    contrast_example = {
                        "premise": premise,
                        "hypothesis": hypothesis,
                        "label": label,
                        "label_name": label_names[label],
                        "bias_word": word,
                        "bias_label": bias_label,
                        "bias_label_name": label_names[bias_label],
                        "split": split,
                    }
                    contrast_examples.append(contrast_example)
                    stats[word] += 1
                    break  # Only count once per example (first matching word)

            processed_count += 1
            # Progress indicator for large datasets
            if processed_count % 50000 == 0:
                print(f"  Processed {processed_count:,} examples...")

    # Print statistics
    print("\n" + "=" * 60)
    print("MultiNLI Contrast Examples Statistics:")
    print("=" * 60)
    total_found = sum(stats.values())
    print(f"Total contrast examples found: {total_found:,}")
    print(f"\nExamples per bias word:")
    for word_info in bias_words:
        word = word_info["word"]
        count = stats[word]
        if count > 0:
            print(
                f"  {word:15s} (bias → {label_names[word_info['bias_label']]:15s}): {count:4d} examples"
            )

    return contrast_examples


def separate_by_split(contrast_examples: List[Dict]) -> tuple:
    """Separate contrast examples by split (train vs validation)."""
    train_examples = []
    eval_examples = []

    for example in contrast_examples:
        split = example.get("split", "")
        if split == "train":
            train_examples.append(example)
        elif split in ["validation_matched", "validation_mismatched"]:
            eval_examples.append(example)

    return train_examples, eval_examples


def save_contrast_examples(
    contrast_examples: List[Dict],
    output_path: str,
):
    """Save contrast examples to JSONL file."""
    os.makedirs(
        os.path.dirname(output_path) if os.path.dirname(output_path) else ".",
        exist_ok=True,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        for example in contrast_examples:
            example_to_save = {k: v for k, v in example.items() if k != "split"}
            f.write(json.dumps(example_to_save, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(contrast_examples):,} contrast examples to: {output_path}")


def main():
    IS_DEBUG = False

    print("=" * 60)
    print("Extract Contrast Sets from SNLI and MultiNLI")
    print("=" * 60)
    print(f"Debug mode: {IS_DEBUG}")
    print(f"Random seed: {SEED}")
    print()

    # Load filtered bias words
    filtered_words_path = os.path.join(
        script_dir, "results", "filtered_bias_words.json"
    )

    if not os.path.exists(filtered_words_path):
        print(f"Error: Filtered bias words file not found: {filtered_words_path}")
        print("Please run filter_high_error_bias_words.py first.")
        sys.exit(1)

    print("1. Loading filtered bias words...")
    bias_words = load_filtered_bias_words(filtered_words_path)
    print(f"   Loaded {len(bias_words)} filtered bias words")
    print()

    # Extract SNLI contrast cases
    print("=" * 60)
    print("2. Extracting SNLI Contrast Cases")
    print("=" * 60)

    if IS_DEBUG:
        print("Loading SNLI dataset with 10% stratified sampling...")
        dataset = load_snli_dataset(is_debug=True, sample_ratio=0.1)
    else:
        print("Loading full SNLI dataset...")
        dataset = load_snli_dataset(is_debug=False)

    snli_contrast_examples = filter_snli_contrast_examples(
        dataset=dataset,
        bias_words=bias_words,
        split="test",  # Use test set to match the filtering step (test set evaluation)
        is_debug=IS_DEBUG,
        max_examples_per_word=None,
    )
    print()

    # Save SNLI contrast cases
    # Ensure data directory is in 03_extract_and_compose_data/data
    data_dir = os.path.join(script_dir, "data")
    snli_output_path = os.path.join(
        data_dir,
        "snli_contrast_set_debug.jsonl" if IS_DEBUG else "snli_contrast_set_full.jsonl",
    )
    save_contrast_examples(snli_contrast_examples, snli_output_path)
    print()

    # Extract MultiNLI contrast cases
    print("=" * 60)
    print("3. Extracting MultiNLI Contrast Cases")
    print("=" * 60)
    print("Loading MultiNLI dataset...")
    multinli_dataset = datasets.load_dataset("nyu-mll/multi_nli")

    # Remove examples with invalid labels
    for split in multinli_dataset:
        multinli_dataset[split] = multinli_dataset[split].filter(
            lambda ex: ex["label"] != -1
        )

    print(f"Loaded MultiNLI dataset:")
    for split in multinli_dataset:
        print(f"  {split}: {len(multinli_dataset[split])} examples")
    print()

    multinli_contrast_examples = filter_multinli_contrast_examples(
        dataset=multinli_dataset,
        bias_words=bias_words,
        splits=["train", "validation_matched", "validation_mismatched"],
        max_examples_per_word=None,
    )
    print()

    # Separate MultiNLI by split (train vs eval)
    print("4. Separating MultiNLI contrast examples by split...")
    train_examples, eval_examples = separate_by_split(multinli_contrast_examples)
    print(f"   Train examples: {len(train_examples):,}")
    print(
        f"   Eval examples (validation_matched + validation_mismatched): {len(eval_examples):,}"
    )
    print()

    # Save MultiNLI contrast cases
    print("5. Saving MultiNLI contrast examples...")
    # data_dir is already defined above
    multinli_train_path = os.path.join(data_dir, "multinli_contrast_set_train.jsonl")
    multinli_eval_path = os.path.join(data_dir, "multinli_contrast_set_eval.jsonl")

    save_contrast_examples(train_examples, multinli_train_path)
    save_contrast_examples(eval_examples, multinli_eval_path)
    print()

    print("=" * 60)
    print("Done!")
    print("=" * 60)
    print(f"SNLI contrast examples: {len(snli_contrast_examples):,}")
    print(f"  - Saved to: {snli_output_path}")
    print(f"\nMultiNLI contrast examples: {len(multinli_contrast_examples):,}")
    print(f"  - Train: {len(train_examples):,} examples -> {multinli_train_path}")
    print(f"  - Eval: {len(eval_examples):,} examples -> {multinli_eval_path}")


if __name__ == "__main__":
    main()
