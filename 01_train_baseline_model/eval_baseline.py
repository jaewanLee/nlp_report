"""Evaluate baseline model on SNLI test set."""

import os
import sys
import subprocess
import json
import shutil
import tempfile

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)


def load_snli_test_split(is_debug=False, sample_ratio=0.1):
    """Load SNLI test split and convert to JSONL format."""
    try:
        import datasets
    except ImportError:
        print(
            "Error: 'datasets' module not found. Please install: pip install datasets"
        )
        sys.exit(1)

    print("Loading SNLI test split...")
    dataset = datasets.load_dataset("snli")

    if "test" not in dataset:
        print("Error: SNLI dataset does not have 'test' split")
        sys.exit(1)

    test_dataset = dataset["test"].filter(lambda ex: ex["label"] != -1)

    if is_debug:
        print(f"Performing stratified sampling ({sample_ratio*100:.1f}%)...")
        test_sampled = test_dataset.train_test_split(
            test_size=1 - sample_ratio,
            stratify_by_column="label",
            seed=42,
        )
        test_dataset = test_sampled["train"]
        print(
            f"Sampled {len(test_dataset):,} test examples ({sample_ratio*100:.1f}% of original)"
        )
    else:
        print(
            f"Loaded {len(test_dataset):,} test examples (after filtering invalid labels)"
        )

    temp_file = tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, dir=script_dir
    )
    temp_file_path = temp_file.name

    for example in test_dataset:
        json_line = {
            "premise": example["premise"],
            "hypothesis": example["hypothesis"],
            "label": example["label"],
        }
        temp_file.write(json.dumps(json_line, ensure_ascii=False) + "\n")

    temp_file.close()
    print(f"Saved test split to temporary file: {temp_file_path}")

    return temp_file_path


def run_evaluation(
    model_path,
    test_jsonl_path,
    output_dir,
    batch_size=32,
    max_length=128,
    seed=42,
):
    """Run evaluation using run.py on test JSONL file."""
    print(f"\nEvaluating on SNLI test set...")
    print(f"  Test file: {test_jsonl_path}")

    run_py_path = os.path.join(parent_dir, "run.py")
    cmd = [
        sys.executable,
        run_py_path,
        "--do_eval",
        "--task",
        "nli",
        "--dataset",
        test_jsonl_path,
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


def main():
    IS_DEBUG = False
    RANDOM_SEED = 42

    print("=" * 60)
    print("Evaluate Baseline Model on SNLI Test Set")
    print("=" * 60)
    print(f"Debug mode: {IS_DEBUG}")
    print(f"Random seed: {RANDOM_SEED}")
    print()

    # Determine model path
    model_path = os.path.join(script_dir, "checkpoint")

    if not os.path.exists(model_path):
        print(f"Error: Model path not found: {model_path}")
        print("Please train the baseline model first using train_baseline.py")
        sys.exit(1)

    print(f"Model path: {model_path}")
    print()

    # Create results directory
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Load SNLI test split and save to temporary JSONL
    print("=" * 60)
    print("Loading SNLI Test Split")
    print("=" * 60)
    test_jsonl_path = load_snli_test_split(is_debug=IS_DEBUG, sample_ratio=0.1)
    print()

    # Create temporary output directory for evaluation
    temp_output_dir = os.path.join(script_dir, "temp_eval_test")
    os.makedirs(temp_output_dir, exist_ok=True)

    # Evaluate on SNLI test set
    print("=" * 60)
    print("Evaluating on SNLI Test Set")
    print("=" * 60)

    metrics_file, predictions_file = run_evaluation(
        model_path=model_path,
        test_jsonl_path=test_jsonl_path,
        output_dir=temp_output_dir,
        batch_size=32,
        max_length=128,
        seed=RANDOM_SEED,
    )

    if not metrics_file or not os.path.exists(metrics_file):
        print("Error: Failed to generate metrics file")
        # Clean up
        if os.path.exists(test_jsonl_path):
            os.remove(test_jsonl_path)
        sys.exit(1)

    # Load and display metrics
    with open(metrics_file, "r") as f:
        metrics = json.load(f)

    print("\n" + "=" * 60)
    print("Test Set Evaluation Results")
    print("=" * 60)
    accuracy = metrics.get("eval_accuracy", 0)
    loss = metrics.get("eval_loss", 0)
    samples = metrics.get("eval_samples", 0)

    print(f"Accuracy: {accuracy*100:.2f}%")
    print(f"Loss: {loss:.4f}")
    print(f"Total samples: {samples:,}")
    print()

    # Save test results to results directory
    suffix = "_debug" if IS_DEBUG else ""
    test_metrics_path = os.path.join(results_dir, f"eval_metrics_test{suffix}.json")
    test_predictions_path = os.path.join(
        results_dir, f"eval_predictions_test{suffix}.jsonl"
    )
    test_error_cases_path = os.path.join(results_dir, f"error_cases_test{suffix}.jsonl")
    test_all_predictions_path = os.path.join(
        results_dir, f"all_predictions_test{suffix}.jsonl"
    )

    shutil.copy2(metrics_file, test_metrics_path)
    print(f"Saved test metrics to: {test_metrics_path}")

    if predictions_file and os.path.exists(predictions_file):
        shutil.copy2(predictions_file, test_predictions_path)
        print(f"Saved test predictions to: {test_predictions_path}")

        # Extract and save error cases
        label_names = {0: "Entailment", 1: "Neutral", 2: "Contradiction"}
        error_cases = []
        all_predictions = []

        with open(predictions_file, "r", encoding="utf-8") as f:
            for line in f:
                pred = json.loads(line)
                all_predictions.append(pred)

                if pred.get("label") != pred.get("predicted_label"):
                    error_cases.append(
                        {
                            "premise": pred.get("premise", ""),
                            "hypothesis": pred.get("hypothesis", ""),
                            "actual_label": pred.get("label"),
                            "predicted_label": pred.get("predicted_label"),
                            "actual_label_name": label_names.get(
                                pred.get("label"), "Unknown"
                            ),
                            "predicted_label_name": label_names.get(
                                pred.get("predicted_label"), "Unknown"
                            ),
                        }
                    )

        # Save error cases
        with open(test_error_cases_path, "w", encoding="utf-8") as f:
            for error_case in error_cases:
                f.write(json.dumps(error_case, ensure_ascii=False) + "\n")
        print(f"Saved {len(error_cases):,} error cases to: {test_error_cases_path}")

        # Save all predictions
        with open(test_all_predictions_path, "w", encoding="utf-8") as f:
            for pred in all_predictions:
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
        print(
            f"Saved {len(all_predictions):,} all predictions to: {test_all_predictions_path}"
        )

    # Clean up temporary files
    if os.path.exists(temp_output_dir):
        shutil.rmtree(temp_output_dir)
        print(f"\nCleaned up temporary directory: {temp_output_dir}")

    if os.path.exists(test_jsonl_path):
        os.remove(test_jsonl_path)
        print(f"Cleaned up temporary test JSONL file: {test_jsonl_path}")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)
    print(f"Test set evaluation results saved to: {results_dir}")
    print(f"  - Metrics: {test_metrics_path}")
    print(f"  - Predictions: {test_predictions_path}")
    print(f"  - Error cases: {test_error_cases_path}")
    print(f"  - All predictions: {test_all_predictions_path}")


if __name__ == "__main__":
    main()
