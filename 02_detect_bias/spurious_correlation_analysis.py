from typing import Any


import numpy as np
from collections import defaultdict, Counter
from scipy.stats import chi2_contingency
import math
import re
import json
import os
from datetime import datetime


def tokenize_text(text):
    """
    simple tokenization, lowercase and split by whitespace/punctuation.
    """
    tokens = re.findall(r"\b\w+\b", text.lower())
    return tokens


def compute_word_label_correlation(dataset, text_field="hypothesis", split="train"):
    data = dataset[split]

    # Count overall label distribution
    total_label_counts = Counter()  # 라벨 자체를 카운팅함
    total_examples = 0  # 총 예제 수를 카운팅함

    # Count word-label co-occurrences
    word_label_counts = defaultdict(
        lambda: defaultdict(int)
    )  # 단어와 라벨이 함께 출현한 횟수를 카운팅함
    word_counts = Counter()  # 출현한 단어 자체를 카운팅함

    print(f"Analyzing premise + hypothesis in {split} split...")

    for example in data:
        label = example["label"]
        premise = example.get("premise", "")
        hypothesis = example.get("hypothesis", "")

        # Combine premise and hypothesis
        combined_text = f"{premise} {hypothesis}"

        # Count overall label distribution
        total_label_counts[label] += 1
        total_examples += 1

        # Tokenize and count word-label co-occurrences
        tokens = tokenize_text(combined_text)
        unique_tokens = set(tokens)  # Count each word only once per example

        for token in unique_tokens:
            word_label_counts[token][label] += 1
            word_counts[token] += 1

    # Calculate overall label probabilities
    total_label_probs = {
        label: count / total_examples for label, count in total_label_counts.items()
    }

    # Calculate word-specific statistics
    word_stats = {}

    for word, word_count in word_counts.items():
        label_counts = dict(word_label_counts[word])

        # Calculate conditional probabilities P(Label | Word)
        label_probs = {
            label: count / word_count for label, count in label_counts.items()
        }

        # Fill in missing labels with 0
        for label in [0, 1, 2]:
            if label not in label_probs:
                label_probs[label] = 0.0
            if label not in label_counts:
                label_counts[label] = 0

        word_stats[word] = {
            "count": word_count,
            "label_counts": label_counts,
            "label_probs": label_probs,
            "total_label_probs": total_label_probs,
        }

    print(f"Analyzed {len(word_stats)} unique words")
    print(f"Overall label distribution: {total_label_probs}")

    return {
        "word_stats": word_stats,
        "total_label_counts": dict(total_label_counts),
        "total_examples": total_examples,
        "total_label_probs": total_label_probs,
    }


def compute_bias_strength(word_stat, target_label=None):
    """
    Bias Strength : 특정 단어가 있을 때 라벨 분포와 전체 데이터셋의 라벨 분포 차이로 편향 강도를 측정함
    |P(Label | Word) - P(Label | 전체)|
    0에 가까울수록 편약이 약함
    """
    label_probs = word_stat["label_probs"]
    total_label_probs = word_stat["total_label_probs"]

    if target_label is not None:
        bias = abs(label_probs[target_label] - total_label_probs[target_label])
        return bias, target_label
    else:
        max_bias = 0
        max_label = None
        for label in [0, 1, 2]:
            bias = abs(label_probs[label] - total_label_probs[label])
            if bias > max_bias:
                max_bias = bias
                max_label = label
        return max_bias, max_label


def compute_bias_score(word_stat, bias_strength):
    """
    Compute bias score: 편향이 강하고 자주 나타나는 단어를 우선적으로 찾도록 함
    Bias Strength × log(frequency)
    """
    frequency = word_stat["count"]
    bias_score = bias_strength * math.log(frequency + 1)
    return bias_score


def verify_chi_square_test(word_stat, total_label_counts):
    """
    chi-sqaure test : 두 범주형 번수간의 독립성 검증
    편향이 실제인지 우연인지 검증, bias strength가 커도 통계적으로 유의하지 않으면 제외
    """

    word_label_counts = word_stat["label_counts"]

    a = word_label_counts.get(0, 0)
    b = word_label_counts.get(1, 0)
    c = word_label_counts.get(2, 0)

    d = total_label_counts[0] - a
    e = total_label_counts[1] - b
    f = total_label_counts[2] - c

    contingency_table = np.array([[a, b, c], [d, e, f]])

    try:
        _, p_value, _, _ = chi2_contingency(contingency_table)
        p_value = float(p_value)
        is_significant = bool(p_value < 0.05)
        return p_value, is_significant
    except ValueError:
        return 1.0, False


def select_bias_words(
    correlation_results,
    top_k=None,
    min_freq=10,
    min_bias_strength=0.4,
    use_statistical_test=True,
):
    """
    최소 빈도(>=10), 최소 편향 강도(>=0.4), Bias Score, 통계적 유의성(p<0.05) 검증 후
    조건을 만족하는 모든 단어 선택 (top_k가 None이면 모두 반환, 지정되면 상위 k개만)
    """
    # Extract components from correlation_results
    if isinstance(correlation_results, dict) and "word_stats" in correlation_results:
        word_stats_dict = correlation_results["word_stats"]
        total_label_counts = correlation_results["total_label_counts"]
        total_examples = correlation_results["total_examples"]
    else:
        # Backward compatibility: if old format (just word_stats dict)
        word_stats_dict = correlation_results
        # Estimate from first word stat (less accurate)
        first_word_stat = next(iter(word_stats_dict.values()))
        total_label_probs = first_word_stat["total_label_probs"]
        total_examples = (
            sum(first_word_stat["label_counts"].values())
            / sum(first_word_stat["label_probs"].values())
            if sum(first_word_stat["label_probs"].values()) > 0
            else 10000
        )
        total_label_counts = {
            label: int(total_label_probs[label] * total_examples) for label in [0, 1, 2]
        }

    bias_words = []

    for word, word_stat in word_stats_dict.items():
        # Filter by minimum frequency
        if word_stat["count"] < min_freq:
            continue

        # Compute bias strength and identify bias label
        bias_strength, bias_label = compute_bias_strength(word_stat)

        # Filter by minimum bias strength
        if bias_strength < min_bias_strength:
            continue

        # Compute bias score
        bias_score = compute_bias_score(word_stat, bias_strength)

        # Statistical significance test
        if use_statistical_test:
            p_value, is_significant = verify_chi_square_test(
                word_stat, total_label_counts
            )
            # Only include statistically significant words
            if not is_significant:
                continue
        else:
            p_value = None
            is_significant = None

        bias_words.append(
            {
                "word": word,
                "bias_score": float(bias_score),  # Ensure Python float
                "bias_strength": float(bias_strength),  # Ensure Python float
                "bias_label": int(bias_label),  # Ensure Python int
                "p_value": (
                    float(p_value) if p_value is not None else None
                ),  # Ensure Python float
                "is_significant": (
                    bool(is_significant) if is_significant is not None else None
                ),  # Ensure Python bool
                "word_stat": word_stat,
            }
        )

    # Sort by bias score (descending)
    bias_words.sort(key=lambda x: x["bias_score"], reverse=True)

    # Return top k if specified, otherwise return all
    if top_k is not None:
        return bias_words[:top_k]
    else:
        return bias_words


def get_bias_pattern(bias_words):
    """
    formatter
    """
    label_names = {0: "Entailment", 1: "Neutral", 2: "Contradiction"}

    patterns = {}
    for bias_info in bias_words:
        word = bias_info["word"]
        bias_label = bias_info["bias_label"]
        word_stat = bias_info["word_stat"]

        bias_prob = word_stat["label_probs"][bias_label]
        overall_prob = word_stat["total_label_probs"][bias_label]

        patterns[word] = {
            "pattern": f"{word} → {label_names[bias_label]} ({bias_prob:.2%})",
            "bias_label": bias_label,
            "bias_prob": bias_prob,
            "overall_prob": overall_prob,
            "bias_strength": bias_info["bias_strength"],
            "bias_score": bias_info["bias_score"],
        }

    return patterns


def save_analysis_results(
    bias_words,
    patterns,
    output_dir=None,
):
    """
    Save analysis results to files.

    Args:
        bias_words: List of bias word info from select_bias_words
        patterns: Bias patterns from get_bias_pattern
        output_dir: Directory to save results (default: 02_detect_bias/results relative to script location)
    """
    # Set default output directory if not provided
    if output_dir is None:
        # Get script directory - results should be saved in 02_detect_bias/results
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, "results")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Prepare data for JSON export
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. Save bias words (detailed)
    bias_words_export = []
    label_names = {0: "Entailment", 1: "Neutral", 2: "Contradiction"}

    for bias_info in bias_words:
        word_stat = bias_info["word_stat"]
        export_item = {
            "word": bias_info["word"],
            "bias_label": bias_info["bias_label"],
            "bias_label_name": label_names[bias_info["bias_label"]],
            "bias_strength": bias_info["bias_strength"],
            "bias_score": bias_info["bias_score"],
            "p_value": bias_info["p_value"],
            "is_significant": bias_info["is_significant"],
            "frequency": word_stat["count"],
            "label_counts": word_stat["label_counts"],
            "label_probs": {k: float(v) for k, v in word_stat["label_probs"].items()},
            "overall_label_probs": {
                k: float(v) for k, v in word_stat["total_label_probs"].items()
            },
        }
        bias_words_export.append(export_item)

    # Save bias words JSON
    bias_words_file = os.path.join(output_dir, f"bias_words_{timestamp}.json")
    with open(bias_words_file, "w", encoding="utf-8") as f:
        json.dump(bias_words_export, f, indent=2, ensure_ascii=False)
    print(f"\nSaved bias words to: {bias_words_file}")

    # 2. Save bias patterns (simplified)
    patterns_export = {}
    for word, pattern_info in patterns.items():
        patterns_export[word] = {
            "pattern": pattern_info["pattern"],
            "bias_label": pattern_info["bias_label"],
            "bias_label_name": label_names[pattern_info["bias_label"]],
            "bias_prob": float(pattern_info["bias_prob"]),
            "overall_prob": float(pattern_info["overall_prob"]),
            "bias_strength": float(pattern_info["bias_strength"]),
            "bias_score": float(pattern_info["bias_score"]),
        }

    patterns_file = os.path.join(output_dir, f"bias_patterns_{timestamp}.json")
    with open(patterns_file, "w", encoding="utf-8") as f:
        json.dump(patterns_export, f, indent=2, ensure_ascii=False)
    print(f"Saved bias patterns to: {patterns_file}")

    # 3. Save summary (human-readable text)
    summary_file = os.path.join(output_dir, f"summary_{timestamp}.txt")
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("Bias Analysis Summary\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Bias Words Found: {len(bias_words)}\n\n")

        f.write("Top Bias Words:\n")
        f.write("-" * 60 + "\n")
        for i, bias_info in enumerate(bias_words, 1):
            word = bias_info["word"]
            bias_label = bias_info["bias_label"]
            bias_strength = bias_info["bias_strength"]
            bias_score = bias_info["bias_score"]
            p_value = bias_info["p_value"]
            freq = bias_info["word_stat"]["count"]

            f.write(f"{i}. {word}\n")
            f.write(
                f"   Bias: → {label_names[bias_label]} (strength: {bias_strength:.3f})\n"
            )
            f.write(f"   Score: {bias_score:.3f}, p-value: {p_value:.4f}\n")
            f.write(f"   Frequency: {freq}\n")
            f.write(f"   Pattern: {patterns[word]['pattern']}\n\n")

        f.write("\n" + "=" * 60 + "\n")
        f.write("Bias Patterns:\n")
        f.write("=" * 60 + "\n")
        for word, pattern_info in patterns.items():
            f.write(f"{pattern_info['pattern']}\n")

    print(f"Saved summary to: {summary_file}")

    # 4. Save latest results (for easy access)
    latest_bias_words = os.path.join(output_dir, "bias_words_latest.json")
    latest_patterns = os.path.join(output_dir, "bias_patterns_latest.json")
    latest_summary = os.path.join(output_dir, "summary_latest.txt")

    with open(latest_bias_words, "w", encoding="utf-8") as f:
        json.dump(bias_words_export, f, indent=2, ensure_ascii=False)
    with open(latest_patterns, "w", encoding="utf-8") as f:
        json.dump(patterns_export, f, indent=2, ensure_ascii=False)
    with open(latest_summary, "w", encoding="utf-8") as f:
        with open(summary_file, "r", encoding="utf-8") as src:
            f.write(src.read())

    print(f"\nAlso saved as 'latest' versions for easy access:")
    print(f"  - {latest_bias_words}")
    print(f"  - {latest_patterns}")
    print(f"  - {latest_summary}")


if __name__ == "__main__":
    # ============================================
    # Manual Configuration
    # ============================================
    # Set debug mode: True for 10% data, False for full data
    IS_DEBUG = False  # Change to False for Colab (full dataset)

    # ============================================

    # Test the analysis functions
    import sys
    import os

    # Add parent directory to path to allow importing from fp-dataset-artifacts
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)  # fp-dataset-artifacts directory
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    from data.data_loader import load_snli_dataset

    print("=" * 60)
    print("Bias Detection Analysis")
    print("=" * 60)
    print(f"Debug mode: {IS_DEBUG}")
    print()

    # Load dataset
    if IS_DEBUG:
        print("Loading dataset with 10% stratified sampling...")
        dataset = load_snli_dataset(is_debug=True, sample_ratio=0.1)
    else:
        print("Loading full dataset...")
        dataset = load_snli_dataset(is_debug=False)

    # Compute word-label correlations
    print("\n1. Computing word-label correlations...")
    correlation_data = compute_word_label_correlation(dataset)
    correlation_results = correlation_data[
        "word_stats"
    ]  # For backward compatibility in display

    # Select bias words
    print("\n2. Selecting bias words...")
    print("   Criteria: min_freq >= 10, min_bias_strength >= 0.4, p-value < 0.05")
    bias_words = select_bias_words(
        correlation_data,  # Pass full correlation data (includes total_label_counts)
        top_k=None,  # No limit - return all words that meet the criteria
        min_freq=10 if not IS_DEBUG else 5,  # Higher threshold for full dataset
        min_bias_strength=0.4,  # Minimum bias strength threshold
        use_statistical_test=True,
    )

    # Display results
    print(f"\n3. Found {len(bias_words)} bias words (all words meeting criteria):")
    print("-" * 50)
    for i, bias_info in enumerate(bias_words, 1):
        word = bias_info["word"]
        bias_label = bias_info["bias_label"]
        bias_strength = bias_info["bias_strength"]
        bias_score = bias_info["bias_score"]
        p_value = bias_info["p_value"]

        label_names = {0: "Entailment", 1: "Neutral", 2: "Contradiction"}

        print(f"{i}. {word}")
        print(f"   Bias: → {label_names[bias_label]} (strength: {bias_strength:.3f})")
        print(f"   Score: {bias_score:.3f}, p-value: {p_value:.4f}")
        print(f"   Frequency: {bias_info['word_stat']['count']}")
        print()

    # Get bias patterns
    print("4. Bias patterns:")
    patterns = get_bias_pattern(bias_words)
    for word, pattern_info in patterns.items():
        print(f"   {pattern_info['pattern']}")

    # Save results to files
    print("\n5. Saving results to files...")
    # Calculate output directory based on script location (02_detect_bias/results)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, "results")
    save_analysis_results(bias_words, patterns, output_dir=output_dir)
