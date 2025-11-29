"""Evaluate hypothesis-only model on multiple test sets."""

import os
import sys
import subprocess
import argparse
import shutil
import json
import tempfile
import datasets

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


def eval_hypothesis_only_with_contrast(
    is_debug=False,
    model_path=None,
    batch_size=32,
    max_length=128,
    seed=42,
):
    """
    Evaluate hypothesis-only model on multiple test sets.

    Args:
        is_debug: If True, use debug contrast set. If False, use full contrast set.
        model_path: Path to hypothesis-only model checkpoint (default: 08_train_hypothesis_only_model/checkpoint)
        batch_size: Evaluation batch size
        max_length: Maximum sequence length
        seed: Random seed for reproducibility
    """
    print("=" * 60)
    print("Evaluating Hypothesis-Only Model")
    print("=" * 60)
    print(f"Debug mode: {is_debug}")
    print(f"Random seed: {seed}")
    print()

    # Determine model path
    if model_path is None:
        # Use checkpoint from 08_train_hypothesis_only_model directory
        model_path = os.path.join(
            parent_dir, "08_train_hypothesis_only_model", "checkpoint"
        )

    if not os.path.exists(model_path):
        print(f"Error: Model path not found: {model_path}")
        print(
            "Please train the hypothesis-only model first using 08_train_hypothesis_only_model/train_hypothesis_only.py"
        )
        sys.exit(1)

    print(f"Model path: {model_path}")
    print()

    # Create results directory
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Create temporary output directory for evaluations
    temp_base_dir = os.path.join(script_dir, "temp_eval")
    os.makedirs(temp_base_dir, exist_ok=True)

    results_summary = {}

    # 1. Evaluate on standard SNLI test set (same as 04, 06)
    print("=" * 60)
    print("1. Standard SNLI Test Set")
    print("=" * 60)
    temp_output_dir = os.path.join(temp_base_dir, "snli_test")
    os.makedirs(temp_output_dir, exist_ok=True)

    # Load SNLI test split and convert to JSONL (same as eval_base_model.py)
    print("Loading SNLI test split...")
    snli_dataset = datasets.load_dataset("snli")
    if "test" not in snli_dataset:
        print("Error: SNLI dataset does not have 'test' split")
        sys.exit(1)

    test_dataset = snli_dataset["test"].filter(lambda ex: ex["label"] != -1)
    print(f"Loaded {len(test_dataset):,} test examples")

    # Create temporary JSONL file
    temp_test_file = tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, dir=temp_output_dir
    )
    temp_test_file_path = temp_test_file.name

    for example in test_dataset:
        json_line = {
            "premise": example["premise"],
            "hypothesis": example["hypothesis"],
            "label": example["label"],
        }
        temp_test_file.write(json.dumps(json_line, ensure_ascii=False) + "\n")
    temp_test_file.close()
    print(f"Saved test split to temporary file: {temp_test_file_path}")

    metrics_file, predictions_file = run_evaluation(
        model_path=model_path,
        dataset_path_or_name=temp_test_file_path,
        output_dir=temp_output_dir,
        batch_size=batch_size,
        max_length=max_length,
        seed=seed,
        dataset_name="SNLI Test",
    )

    if metrics_file and os.path.exists(metrics_file):
        output_metrics = os.path.join(results_dir, "eval_metrics_snli_test.json")
        shutil.copy2(metrics_file, output_metrics)
        print(f"Saved to: {output_metrics}")

        # Load metrics for summary
        with open(metrics_file, "r") as f:
            results_summary["snli_test"] = json.load(f)

        if predictions_file and os.path.exists(predictions_file):
            output_predictions = os.path.join(
                results_dir, "eval_predictions_snli_test.jsonl"
            )
            shutil.copy2(predictions_file, output_predictions)
            print(f"Saved to: {output_predictions}")

        # Clean up temporary test file
        if os.path.exists(temp_test_file_path):
            os.remove(temp_test_file_path)
    else:
        error_msg = f"Evaluation failed or metrics file not generated for SNLI test"
        print(f"Error: {error_msg}")
        results_summary["snli_test"] = {
            "error": error_msg,
            "status": "evaluation_failed",
        }

    # 2. Evaluate on SNLI contrast set
    print("\n" + "=" * 60)
    print("2. SNLI Contrast Set")
    print("=" * 60)
    temp_output_dir = os.path.join(temp_base_dir, "snli_contrast_set")
    os.makedirs(temp_output_dir, exist_ok=True)

    snli_contrast_path = os.path.join(
        parent_dir,
        "03_extract_and_compose_data",
        "data",
        "snli_contrast_set_debug.jsonl" if is_debug else "snli_contrast_set_full.jsonl",
    )

    if not os.path.exists(snli_contrast_path):
        error_msg = f"SNLI contrast set not found: {snli_contrast_path}"
        print(f"Warning: {error_msg}")
        results_summary["snli_contrast_set"] = {
            "error": error_msg,
            "status": "file_not_found",
        }
    else:
        metrics_file, predictions_file = run_evaluation(
            model_path=model_path,
            dataset_path_or_name=snli_contrast_path,
            output_dir=temp_output_dir,
            batch_size=batch_size,
            max_length=max_length,
            seed=seed,
            dataset_name=f"SNLI Contrast Set ({'Debug' if is_debug else 'Full'})",
        )

        if metrics_file and os.path.exists(metrics_file):
            output_metrics = os.path.join(
                results_dir, "eval_metrics_snli_contrast_set.json"
            )
            shutil.copy2(metrics_file, output_metrics)
            print(f"Saved to: {output_metrics}")

            with open(metrics_file, "r") as f:
                results_summary["snli_contrast_set"] = json.load(f)

            if predictions_file and os.path.exists(predictions_file):
                output_predictions = os.path.join(
                    results_dir, "eval_predictions_snli_contrast_set.jsonl"
                )
                shutil.copy2(predictions_file, output_predictions)
                print(f"Saved to: {output_predictions}")
        else:
            error_msg = (
                f"Evaluation failed or metrics file not generated for SNLI contrast set"
            )
            print(f"Error: {error_msg}")
            results_summary["snli_contrast_set"] = {
                "error": error_msg,
                "status": "evaluation_failed",
            }

    # 3. Evaluate on standard MultiNLI validation set (matched + mismatched combined)
    print("\n" + "=" * 60)
    print("3. Standard MultiNLI Validation Set (Matched + Mismatched)")
    print("=" * 60)
    temp_output_dir = os.path.join(temp_base_dir, "multinli_validation")
    os.makedirs(temp_output_dir, exist_ok=True)

    # Load MultiNLI validation_matched and validation_mismatched, combine them
    print("Loading MultiNLI validation_matched and validation_mismatched...")
    multinli_dataset = datasets.load_dataset("nyu-mll/multi_nli")

    # Filter invalid labels and combine matched + mismatched
    matched = multinli_dataset["validation_matched"].filter(
        lambda ex: ex["label"] != -1
    )
    mismatched = multinli_dataset["validation_mismatched"].filter(
        lambda ex: ex["label"] != -1
    )

    print(f"  validation_matched: {len(matched):,} examples")
    print(f"  validation_mismatched: {len(mismatched):,} examples")

    # Create temporary JSONL file with combined validation sets
    temp_val_file = tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, dir=temp_output_dir
    )
    temp_val_file_path = temp_val_file.name

    for example in matched:
        json_line = {
            "premise": example["premise"],
            "hypothesis": example["hypothesis"],
            "label": example["label"],
        }
        temp_val_file.write(json.dumps(json_line, ensure_ascii=False) + "\n")

    for example in mismatched:
        json_line = {
            "premise": example["premise"],
            "hypothesis": example["hypothesis"],
            "label": example["label"],
        }
        temp_val_file.write(json.dumps(json_line, ensure_ascii=False) + "\n")
    temp_val_file.close()
    print(f"Combined validation sets: {len(matched) + len(mismatched):,} examples")
    print(f"Saved to temporary file: {temp_val_file_path}")

    metrics_file, predictions_file = run_evaluation(
        model_path=model_path,
        dataset_path_or_name=temp_val_file_path,
        output_dir=temp_output_dir,
        batch_size=batch_size,
        max_length=max_length,
        seed=seed,
        dataset_name="MultiNLI Validation (Matched + Mismatched)",
    )

    if metrics_file and os.path.exists(metrics_file):
        output_metrics = os.path.join(
            results_dir, "eval_metrics_multinli_validation.json"
        )
        shutil.copy2(metrics_file, output_metrics)
        print(f"Saved to: {output_metrics}")

        with open(metrics_file, "r") as f:
            results_summary["multinli_validation"] = json.load(f)

        if predictions_file and os.path.exists(predictions_file):
            output_predictions = os.path.join(
                results_dir, "eval_predictions_multinli_validation.jsonl"
            )
            shutil.copy2(predictions_file, output_predictions)
            print(f"Saved to: {output_predictions}")

        # Clean up temporary validation file
        if os.path.exists(temp_val_file_path):
            os.remove(temp_val_file_path)
    else:
        error_msg = (
            f"Evaluation failed or metrics file not generated for MultiNLI validation"
        )
        print(f"Error: {error_msg}")
        results_summary["multinli_validation"] = {
            "error": error_msg,
            "status": "evaluation_failed",
        }

    # 4. Evaluate on MultiNLI contrast set (eval split)
    print("\n" + "=" * 60)
    print("4. MultiNLI Contrast Set (Eval)")
    print("=" * 60)
    temp_output_dir = os.path.join(temp_base_dir, "multinli_contrast_set")
    os.makedirs(temp_output_dir, exist_ok=True)

    multinli_contrast_path = os.path.join(
        parent_dir,
        "03_extract_and_compose_data",
        "data",
        "multinli_contrast_set_eval.jsonl",
    )

    if not os.path.exists(multinli_contrast_path):
        error_msg = f"MultiNLI contrast set (eval) not found: {multinli_contrast_path}"
        print(f"Warning: {error_msg}")
        results_summary["multinli_contrast_set"] = {
            "error": error_msg,
            "status": "file_not_found",
        }
    else:
        metrics_file, predictions_file = run_evaluation(
            model_path=model_path,
            dataset_path_or_name=multinli_contrast_path,
            output_dir=temp_output_dir,
            batch_size=batch_size,
            max_length=max_length,
            seed=seed,
            dataset_name="MultiNLI Contrast Set (Eval)",
        )

        if metrics_file and os.path.exists(metrics_file):
            output_metrics = os.path.join(
                results_dir, "eval_metrics_multinli_contrast_set.json"
            )
            shutil.copy2(metrics_file, output_metrics)
            print(f"Saved to: {output_metrics}")

            with open(metrics_file, "r") as f:
                results_summary["multinli_contrast_set"] = json.load(f)

            if predictions_file and os.path.exists(predictions_file):
                output_predictions = os.path.join(
                    results_dir, "eval_predictions_multinli_contrast_set.jsonl"
                )
                shutil.copy2(predictions_file, output_predictions)
                print(f"Saved to: {output_predictions}")
        else:
            error_msg = f"Evaluation failed or metrics file not generated for MultiNLI contrast set"
            print(f"Error: {error_msg}")
            results_summary["multinli_contrast_set"] = {
                "error": error_msg,
                "status": "evaluation_failed",
            }

    # Save summary
    summary_path = os.path.join(results_dir, "evaluation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "debug_mode": is_debug,
                "seed": seed,
                "model_path": model_path,
                "results": results_summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved evaluation summary to: {summary_path}")

    # Clean up temporary directory
    if os.path.exists(temp_base_dir):
        shutil.rmtree(temp_base_dir)
        print(f"Cleaned up temporary directory: {temp_base_dir}")

    print("\n" + "=" * 60)
    print("Evaluation completed!")
    print("=" * 60)
    print(f"Results saved to: {results_dir}")

    return results_dir


def main():
    # ============================================
    # Manual Configuration
    # ============================================
    # Set debug mode: True for debug contrast set, False for full contrast set
    IS_DEBUG = False

    # Random seed for reproducibility
    RANDOM_SEED = 42

    # ============================================

    parser = argparse.ArgumentParser(
        description="Evaluate hypothesis-only model on multiple test sets"
    )
    parser.add_argument(
        "--model_path",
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

    eval_hypothesis_only_with_contrast(
        is_debug=IS_DEBUG,
        model_path=args.model_path,
        batch_size=args.batch_size,
        max_length=args.max_length,
        seed=args.seed if args.seed != 42 else RANDOM_SEED,
    )


if __name__ == "__main__":
    main()
