"""Evaluate Baseline and Hypothesis-Only models on Part 2 token contrast datasets."""

import os
import sys
import subprocess
import argparse
import shutil
import json

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)


def run_evaluation(
    model_path,
    dataset_path_or_name,
    output_dir,
    batch_size=32,
    max_length=128,
    seed=42,
    dataset_name="dataset",
):
    """Run evaluation using run.py."""
    print(f"\nEvaluating on {dataset_name}...")
    print(f"  Dataset: {dataset_path_or_name}")

    run_py_path = os.path.join(parent_dir, "run.py")
    cmd = [
        sys.executable,
        run_py_path,
        "--do_eval",
        "--task",
        "nli",
        "--dataset",
        dataset_path_or_name,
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


def eval_on_token_contrast(
    baseline_model_path=None,
    hypothesis_only_model_path=None,
    batch_size=32,
    max_length=128,
    seed=42,
):
    """Evaluate Baseline and Hypothesis-Only models on Part 2 token contrast datasets."""
    print("=" * 60)
    print("Evaluating Models on Part 2 Token Contrast Datasets")
    print("=" * 60)
    print(f"Random seed: {seed}")
    print()

    # Determine model paths
    if baseline_model_path is None:
        baseline_model_path = os.path.join(
            parent_dir, "01_train_baseline_model", "checkpoint"
        )

    if hypothesis_only_model_path is None:
        hypothesis_only_model_path = os.path.join(
            parent_dir, "08_train_hypothesis_only_model", "checkpoint"
        )

    if not os.path.exists(baseline_model_path):
        print(f"Error: Baseline model path not found: {baseline_model_path}")
        print(
            "Please train the baseline model first using 01_train_baseline_model/train_baseline.py"
        )
        sys.exit(1)

    if not os.path.exists(hypothesis_only_model_path):
        print(
            f"Error: Hypothesis-only model path not found: {hypothesis_only_model_path}"
        )
        print(
            "Please train the hypothesis-only model first using 08_train_hypothesis_only_model/train_hypothesis_only.py"
        )
        sys.exit(1)

    print(f"Baseline model path: {baseline_model_path}")
    print(f"Hypothesis-only model path: {hypothesis_only_model_path}")
    print()

    # Create results directory
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Create temporary output directory for evaluations
    temp_base_dir = os.path.join(script_dir, "temp_eval")
    os.makedirs(temp_base_dir, exist_ok=True)

    results_summary = {
        "baseline": {},
        "hypothesis_only": {},
        "comparison": {},
    }

    # Dataset paths
    snli_token_contrast_path = os.path.join(
        parent_dir,
        "07_extract_hypothesis_only_data",
        "data",
        "snli_test_token_contrast_cases.jsonl",
    )

    multinli_hypothesis_only_eval_path = os.path.join(
        parent_dir,
        "07_extract_hypothesis_only_data",
        "data",
        "multinli_contrast_set_hypothesis_only_eval.jsonl",
    )

    # Check if datasets exist
    if not os.path.exists(snli_token_contrast_path):
        print(
            f"Error: SNLI token contrast dataset not found: {snli_token_contrast_path}"
        )
        print(
            "Please run 07_extract_hypothesis_only_data/extract_snli_test_token_contrast.py first."
        )
        sys.exit(1)

    if not os.path.exists(multinli_hypothesis_only_eval_path):
        print(
            f"Error: MultiNLI hypothesis-only contrast dataset not found: {multinli_hypothesis_only_eval_path}"
        )
        print(
            "Please run 07_extract_hypothesis_only_data/extract_multinli_contrast_eval.py first."
        )
        sys.exit(1)

    # ============================================
    # 1. SNLI Token Contrast Set
    # ============================================
    print("=" * 60)
    print("1. SNLI Token Contrast Set")
    print("=" * 60)

    # 1-1. Baseline model evaluation
    print("\n1-1. Baseline Model Evaluation")
    temp_output_dir = os.path.join(temp_base_dir, "snli_token_contrast_baseline")
    os.makedirs(temp_output_dir, exist_ok=True)

    metrics_file, predictions_file = run_evaluation(
        model_path=baseline_model_path,
        dataset_path_or_name=snli_token_contrast_path,
        output_dir=temp_output_dir,
        batch_size=batch_size,
        max_length=max_length,
        seed=seed,
        dataset_name="SNLI Token Contrast Set (Baseline)",
    )

    baseline_snli_metrics = None
    if metrics_file and os.path.exists(metrics_file):
        output_metrics = os.path.join(
            results_dir, "eval_metrics_snli_token_contrast_baseline.json"
        )
        shutil.copy2(metrics_file, output_metrics)
        print(f"Saved to: {output_metrics}")

        with open(metrics_file, "r") as f:
            baseline_snli_metrics = json.load(f)
            results_summary["baseline"]["snli_token_contrast"] = baseline_snli_metrics

        if predictions_file and os.path.exists(predictions_file):
            output_predictions = os.path.join(
                results_dir, "eval_predictions_snli_token_contrast_baseline.jsonl"
            )
            shutil.copy2(predictions_file, output_predictions)
            print(f"Saved to: {output_predictions}")
    else:
        error_msg = "Baseline evaluation failed for SNLI token contrast set"
        print(f"Error: {error_msg}")
        results_summary["baseline"]["snli_token_contrast"] = {
            "error": error_msg,
            "status": "evaluation_failed",
        }

    # 1-2. Hypothesis-only model evaluation
    print("\n1-2. Hypothesis-Only Model Evaluation")
    temp_output_dir = os.path.join(temp_base_dir, "snli_token_contrast_hypothesis_only")
    os.makedirs(temp_output_dir, exist_ok=True)

    metrics_file, predictions_file = run_evaluation(
        model_path=hypothesis_only_model_path,
        dataset_path_or_name=snli_token_contrast_path,
        output_dir=temp_output_dir,
        batch_size=batch_size,
        max_length=max_length,
        seed=seed,
        dataset_name="SNLI Token Contrast Set (Hypothesis-Only)",
    )

    hypothesis_only_snli_metrics = None
    if metrics_file and os.path.exists(metrics_file):
        output_metrics = os.path.join(
            results_dir, "eval_metrics_snli_token_contrast_hypothesis_only.json"
        )
        shutil.copy2(metrics_file, output_metrics)
        print(f"Saved to: {output_metrics}")

        with open(metrics_file, "r") as f:
            hypothesis_only_snli_metrics = json.load(f)
            results_summary["hypothesis_only"][
                "snli_token_contrast"
            ] = hypothesis_only_snli_metrics

        if predictions_file and os.path.exists(predictions_file):
            output_predictions = os.path.join(
                results_dir,
                "eval_predictions_snli_token_contrast_hypothesis_only.jsonl",
            )
            shutil.copy2(predictions_file, output_predictions)
            print(f"Saved to: {output_predictions}")
    else:
        error_msg = "Hypothesis-only evaluation failed for SNLI token contrast set"
        print(f"Error: {error_msg}")
        results_summary["hypothesis_only"]["snli_token_contrast"] = {
            "error": error_msg,
            "status": "evaluation_failed",
        }

    # 1-3. Comparison
    if baseline_snli_metrics and hypothesis_only_snli_metrics:
        baseline_acc = baseline_snli_metrics.get("eval_accuracy", 0)
        hypothesis_only_acc = hypothesis_only_snli_metrics.get("eval_accuracy", 0)
        improvement = hypothesis_only_acc - baseline_acc

        results_summary["comparison"]["snli_token_contrast"] = {
            "baseline_accuracy": baseline_acc,
            "hypothesis_only_accuracy": hypothesis_only_acc,
            "improvement": improvement,
            "improvement_percentage": improvement * 100,
        }

        print("\n1-3. Comparison:")
        print(f"  Baseline accuracy: {baseline_acc:.4f} ({baseline_acc*100:.2f}%)")
        print(
            f"  Hypothesis-only accuracy: {hypothesis_only_acc:.4f} ({hypothesis_only_acc*100:.2f}%)"
        )
        print(f"  Improvement: {improvement:+.4f} ({improvement*100:+.2f}%p)")

    # ============================================
    # 2. MultiNLI Contrast Set (Hypothesis-Only, Eval)
    # ============================================
    print("\n" + "=" * 60)
    print("2. MultiNLI Contrast Set (Hypothesis-Only, Eval)")
    print("=" * 60)

    # 2-1. Baseline model evaluation
    print("\n2-1. Baseline Model Evaluation")
    temp_output_dir = os.path.join(
        temp_base_dir, "multinli_hypothesis_only_eval_baseline"
    )
    os.makedirs(temp_output_dir, exist_ok=True)

    metrics_file, predictions_file = run_evaluation(
        model_path=baseline_model_path,
        dataset_path_or_name=multinli_hypothesis_only_eval_path,
        output_dir=temp_output_dir,
        batch_size=batch_size,
        max_length=max_length,
        seed=seed,
        dataset_name="MultiNLI Contrast (Hypothesis-Only, Eval) - Baseline",
    )

    baseline_multinli_metrics = None
    if metrics_file and os.path.exists(metrics_file):
        output_metrics = os.path.join(
            results_dir,
            "eval_metrics_multinli_hypothesis_only_eval_baseline.json",
        )
        shutil.copy2(metrics_file, output_metrics)
        print(f"Saved to: {output_metrics}")

        with open(metrics_file, "r") as f:
            baseline_multinli_metrics = json.load(f)
            results_summary["baseline"][
                "multinli_hypothesis_only_eval"
            ] = baseline_multinli_metrics

        if predictions_file and os.path.exists(predictions_file):
            output_predictions = os.path.join(
                results_dir,
                "eval_predictions_multinli_hypothesis_only_eval_baseline.jsonl",
            )
            shutil.copy2(predictions_file, output_predictions)
            print(f"Saved to: {output_predictions}")
    else:
        error_msg = (
            "Baseline evaluation failed for MultiNLI hypothesis-only contrast set"
        )
        print(f"Error: {error_msg}")
        results_summary["baseline"]["multinli_hypothesis_only_eval"] = {
            "error": error_msg,
            "status": "evaluation_failed",
        }

    # 2-2. Hypothesis-only model evaluation
    print("\n2-2. Hypothesis-Only Model Evaluation")
    temp_output_dir = os.path.join(
        temp_base_dir, "multinli_hypothesis_only_eval_hypothesis_only"
    )
    os.makedirs(temp_output_dir, exist_ok=True)

    metrics_file, predictions_file = run_evaluation(
        model_path=hypothesis_only_model_path,
        dataset_path_or_name=multinli_hypothesis_only_eval_path,
        output_dir=temp_output_dir,
        batch_size=batch_size,
        max_length=max_length,
        seed=seed,
        dataset_name="MultiNLI Contrast (Hypothesis-Only, Eval) - Hypothesis-Only",
    )

    hypothesis_only_multinli_metrics = None
    if metrics_file and os.path.exists(metrics_file):
        output_metrics = os.path.join(
            results_dir,
            "eval_metrics_multinli_hypothesis_only_eval_hypothesis_only.json",
        )
        shutil.copy2(metrics_file, output_metrics)
        print(f"Saved to: {output_metrics}")

        with open(metrics_file, "r") as f:
            hypothesis_only_multinli_metrics = json.load(f)
            results_summary["hypothesis_only"][
                "multinli_hypothesis_only_eval"
            ] = hypothesis_only_multinli_metrics

        if predictions_file and os.path.exists(predictions_file):
            output_predictions = os.path.join(
                results_dir,
                "eval_predictions_multinli_hypothesis_only_eval_hypothesis_only.jsonl",
            )
            shutil.copy2(predictions_file, output_predictions)
            print(f"Saved to: {output_predictions}")
    else:
        error_msg = "Hypothesis-only evaluation failed for MultiNLI hypothesis-only contrast set"
        print(f"Error: {error_msg}")
        results_summary["hypothesis_only"]["multinli_hypothesis_only_eval"] = {
            "error": error_msg,
            "status": "evaluation_failed",
        }

    # 2-3. Comparison
    if baseline_multinli_metrics and hypothesis_only_multinli_metrics:
        baseline_acc = baseline_multinli_metrics.get("eval_accuracy", 0)
        hypothesis_only_acc = hypothesis_only_multinli_metrics.get("eval_accuracy", 0)
        improvement = hypothesis_only_acc - baseline_acc

        results_summary["comparison"]["multinli_hypothesis_only_eval"] = {
            "baseline_accuracy": baseline_acc,
            "hypothesis_only_accuracy": hypothesis_only_acc,
            "improvement": improvement,
            "improvement_percentage": improvement * 100,
        }

        print("\n2-3. Comparison:")
        print(f"  Baseline accuracy: {baseline_acc:.4f} ({baseline_acc*100:.2f}%)")
        print(
            f"  Hypothesis-only accuracy: {hypothesis_only_acc:.4f} ({hypothesis_only_acc*100:.2f}%)"
        )
        print(f"  Improvement: {improvement:+.4f} ({improvement*100:+.2f}%p)")

    # Save summary
    summary_path = os.path.join(results_dir, "token_contrast_evaluation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": seed,
                "baseline_model_path": baseline_model_path,
                "hypothesis_only_model_path": hypothesis_only_model_path,
                "results": results_summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved evaluation summary to: {summary_path}")

    # Print overall summary
    print("\n" + "=" * 60)
    print("Overall Summary")
    print("=" * 60)
    if "snli_token_contrast" in results_summary["comparison"]:
        comp = results_summary["comparison"]["snli_token_contrast"]
        print(
            f"SNLI Token Contrast: {comp['improvement']*100:+.2f}%p improvement "
            f"({comp['baseline_accuracy']*100:.2f}% → {comp['hypothesis_only_accuracy']*100:.2f}%)"
        )
    if "multinli_hypothesis_only_eval" in results_summary["comparison"]:
        comp = results_summary["comparison"]["multinli_hypothesis_only_eval"]
        print(
            f"MultiNLI Hypothesis-Only Eval: {comp['improvement']*100:+.2f}%p improvement "
            f"({comp['baseline_accuracy']*100:.2f}% → {comp['hypothesis_only_accuracy']*100:.2f}%)"
        )

    # Clean up temporary directory
    if os.path.exists(temp_base_dir):
        shutil.rmtree(temp_base_dir)
        print(f"\nCleaned up temporary directory: {temp_base_dir}")

    print("\n" + "=" * 60)
    print("Evaluation completed!")
    print("=" * 60)
    print(f"Results saved to: {results_dir}")

    return results_dir


def main():
    # ============================================
    # Manual Configuration
    # ============================================
    # Random seed for reproducibility
    RANDOM_SEED = 42

    # ============================================

    parser = argparse.ArgumentParser(
        description="Evaluate Baseline and Hypothesis-Only models on Part 2 token contrast datasets"
    )
    parser.add_argument(
        "--baseline_model_path",
        type=str,
        default=None,
        help="Path to baseline model checkpoint (default: 01_train_baseline_model/checkpoint)",
    )
    parser.add_argument(
        "--hypothesis_only_model_path",
        type=str,
        default=None,
        help="Path to hypothesis-only model checkpoint (default: 08_train_hypothesis_only_model/checkpoint)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Evaluation batch size"
    )
    parser.add_argument(
        "--max_length", type=int, default=128, help="Maximum sequence length"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )

    args = parser.parse_args()

    eval_on_token_contrast(
        baseline_model_path=args.baseline_model_path,
        hypothesis_only_model_path=args.hypothesis_only_model_path,
        batch_size=args.batch_size,
        max_length=args.max_length,
        seed=args.seed if args.seed != 42 else RANDOM_SEED,
    )


if __name__ == "__main__":
    main()
