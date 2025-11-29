"""Train a baseline model on SNLI dataset."""

import os
import sys
import subprocess
import argparse
import json
import tempfile
import shutil

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(script_dir))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from data.data_loader import load_snli_dataset


def train_baseline_model(
    is_debug=False,
    output_dir="./checkpoint",
    num_epochs=3,
    batch_size=8,
    max_length=128,
    max_train_samples=None,
):
    """Train a baseline ELECTRA-small model on SNLI dataset."""
    print("=" * 60)
    print("Training Baseline Model")
    print("=" * 60)
    print(f"Debug mode: {is_debug}")
    print(f"Output directory: {output_dir}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {batch_size}")
    print()

    if not os.path.isabs(output_dir):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, output_dir)

    os.makedirs(output_dir, exist_ok=True)

    dataset_arg = "snli"
    temp_train_file = None

    if is_debug:
        print("Loading dataset with 10% stratified sampling...")
        dataset = load_snli_dataset(is_debug=True, sample_ratio=0.1)
        temp_train_file = os.path.join(output_dir, "train_data.jsonl")
        with open(temp_train_file, "w", encoding="utf-8") as f:
            for example in dataset["train"]:
                json_line = {
                    "premise": example["premise"],
                    "hypothesis": example["hypothesis"],
                    "label": example["label"],
                }
                f.write(json.dumps(json_line, ensure_ascii=False) + "\n")
        print(
            f"Saved sampled training data ({len(dataset['train'])} examples) to: {temp_train_file}"
        )
        print("Note: Validation will use full SNLI dataset")
        dataset_arg = temp_train_file
    else:
        print("Using full SNLI dataset...")

    run_py_path = os.path.join(parent_dir, "run.py")
    cmd = [
        sys.executable,
        run_py_path,
        "--do_train",
        "--do_eval",
        "--task",
        "nli",
        "--dataset",
        dataset_arg,
        "--model",
        "google/electra-small-discriminator",
        "--output_dir",
        output_dir,
        "--num_train_epochs",
        str(num_epochs),
        "--per_device_train_batch_size",
        str(batch_size),
        "--per_device_eval_batch_size",
        str(batch_size),
        "--max_length",
        str(max_length),
    ]

    if max_train_samples is not None:
        cmd.extend(["--max_train_samples", str(max_train_samples)])

    print("Running training command:")
    print(" ".join(cmd))
    print()

    try:
        result = subprocess.run(cmd, check=True, cwd=parent_dir)
        print("\n" + "=" * 60)
        print("Baseline model training completed!")
        print(f"Model saved to: {output_dir}")
        print("=" * 60)

        results_dir = os.path.join(parent_dir, "results", "02_train_base_model")
        os.makedirs(results_dir, exist_ok=True)

        eval_metrics_file = os.path.join(output_dir, "eval_metrics.json")
        eval_predictions_file = os.path.join(output_dir, "eval_predictions.jsonl")

        if os.path.exists(eval_metrics_file):
            shutil.copy2(
                eval_metrics_file, os.path.join(results_dir, "eval_metrics.json")
            )
            print(f"Copied eval_metrics.json to: {results_dir}")

        if os.path.exists(eval_predictions_file):
            shutil.copy2(
                eval_predictions_file,
                os.path.join(results_dir, "eval_predictions.jsonl"),
            )
            print(f"Copied eval_predictions.jsonl to: {results_dir}")

        if temp_train_file and os.path.exists(temp_train_file):
            os.remove(temp_train_file)
            print(f"Cleaned up temporary file: {temp_train_file}")

        return output_dir
    except subprocess.CalledProcessError as e:
        print(f"\nError during training: {e}")
        sys.exit(1)


def main(is_debug=False):
    IS_DEBUG = is_debug

    parser = argparse.ArgumentParser(description="Train baseline model on SNLI")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./checkpoint",
        help="Directory to save the trained model",
    )
    parser.add_argument(
        "--num_epochs", type=float, default=3.0, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Training batch size"
    )
    parser.add_argument(
        "--max_length", type=int, default=128, help="Maximum sequence length"
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Limit number of training samples (for debug mode)",
    )

    args = parser.parse_args()

    train_baseline_model(
        is_debug=IS_DEBUG,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_train_samples=args.max_train_samples,
    )


if __name__ == "__main__":
    main()
