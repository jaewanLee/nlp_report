"""Train an inoculated model on SNLI + MultiNLI contrast set."""

import os
import sys
import subprocess
import argparse
import json
import tempfile
import shutil
import random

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


def load_jsonl(path: str):
    """Load JSONL file."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def prepare_combined_dataset(is_debug=False):
    """Prepare combined dataset: SNLI + MultiNLI contrast set."""
    print("=" * 60)
    print("Preparing Combined Dataset")
    print("=" * 60)

    # Load SNLI dataset
    if is_debug:
        print("Loading SNLI dataset (10% stratified sampling)...")
        dataset = load_snli_dataset(is_debug=True, sample_ratio=0.1)
    else:
        print("Loading SNLI dataset (full)...")
        dataset = load_snli_dataset(is_debug=False)

    # Convert SNLI train to list of dicts
    snli_examples = []
    for example in dataset["train"]:
        snli_examples.append(
            {
                "premise": example["premise"],
                "hypothesis": example["hypothesis"],
                "label": example["label"],
            }
        )

    print(f"SNLI examples: {len(snli_examples):,}")

    multinli_contrast_path = os.path.join(
        parent_dir,
        "03_extract_and_compose_data",
        "data",
        "multinli_contrast_set_train.jsonl",
    )

    if not os.path.exists(multinli_contrast_path):
        print(
            f"Error: MultiNLI contrast set (train) not found: {multinli_contrast_path}"
        )
        print(
            "Please run 03_extract_and_compose_data/extract_contrast_sets.py first (step 03-2)."
        )
        sys.exit(1)

    print(f"Loading MultiNLI contrast set (train) from: {multinli_contrast_path}")
    multinli_contrast = load_jsonl(multinli_contrast_path)

    # Convert MultiNLI contrast to SNLI format (remove extra fields)
    multinli_examples = []
    for example in multinli_contrast:
        multinli_examples.append(
            {
                "premise": example["premise"],
                "hypothesis": example["hypothesis"],
                "label": example["label"],
            }
        )

    # Sample MultiNLI contrast set if debug mode
    if is_debug:
        sample_ratio = 0.1
        sample_count = max(1, int(len(multinli_examples) * sample_ratio))
        multinli_examples = random.sample(multinli_examples, sample_count)
        print(f"MultiNLI contrast examples (10% sampled): {len(multinli_examples):,}")
    else:
        print(f"MultiNLI contrast examples: {len(multinli_examples):,}")

    # Combine datasets
    combined = snli_examples + multinli_examples

    # Shuffle combined dataset
    random.shuffle(combined)

    print(f"Total combined examples: {len(combined):,}")
    print(f"  - SNLI: {len(snli_examples):,}")
    print(f"  - MultiNLI contrast: {len(multinli_examples):,}")
    print()

    return combined


def train_inoculated_model(
    is_debug=False,
    output_dir="./checkpoint",
    num_epochs=3,
    batch_size=32,
    max_length=128,
    max_train_samples=None,
    fp16=True,
    dataloader_num_workers=4,
    gradient_accumulation_steps=1,
):
    """Train an inoculated ELECTRA-small model on SNLI + MultiNLI contrast set."""
    print("=" * 60)
    print("Training Inoculated Model")
    print("=" * 60)
    print(f"Debug mode: {is_debug}")
    print(f"Output directory: {output_dir}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {batch_size}")
    if not is_debug:
        print(f"FP16 (mixed precision): {fp16}")
        print(f"DataLoader workers: {dataloader_num_workers}")
        print(f"Gradient accumulation steps: {gradient_accumulation_steps}")
    else:
        print("GPU optimizations: Disabled (debug mode for local development)")
    print()

    # Convert output_dir to absolute path if it's relative
    if not os.path.isabs(output_dir):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, output_dir)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Prepare combined dataset
    combined_examples = prepare_combined_dataset(is_debug=is_debug)

    # Save combined dataset to temporary JSONL file for run.py to use
    temp_train_file = os.path.join(output_dir, "train_data.jsonl")
    with open(temp_train_file, "w", encoding="utf-8") as f:
        for example in combined_examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(
        f"Saved combined training data ({len(combined_examples):,} examples) to: {temp_train_file}"
    )
    print("Note: Validation will use full SNLI dataset")
    print()

    # Build command to run run.py
    run_py_path = os.path.join(parent_dir, "run.py")
    cmd = [
        sys.executable,
        run_py_path,
        "--do_train",
        "--do_eval",
        "--task",
        "nli",
        "--dataset",
        temp_train_file,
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

    # GPU optimization settings for Colab T5 (only when not in debug mode)
    # Debug mode is for local development, so skip GPU optimizations
    if not is_debug:
        if fp16:
            cmd.extend(["--fp16"])

        if dataloader_num_workers > 0:
            cmd.extend(["--dataloader_num_workers", str(dataloader_num_workers)])

        if gradient_accumulation_steps > 1:
            cmd.extend(
                ["--gradient_accumulation_steps", str(gradient_accumulation_steps)]
            )
    else:
        print("Debug mode: GPU optimizations disabled (for local development)")

    # Add max_train_samples if specified (for additional limiting)
    if max_train_samples is not None:
        cmd.extend(["--max_train_samples", str(max_train_samples)])

    print("Running training command:")
    print(" ".join(cmd))
    print()

    # Run training from parent directory (where run.py is located)
    try:
        result = subprocess.run(cmd, check=True, cwd=parent_dir)
        print("\n" + "=" * 60)
        print("Inoculated model training completed!")
        print(f"Model saved to: {output_dir}")
        print("=" * 60)

        # Copy evaluation results to results directory
        results_dir = os.path.join(parent_dir, "results", "04_train_inoculated_model")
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

        # Clean up temporary file if created
        if temp_train_file and os.path.exists(temp_train_file):
            # Keep train_data.jsonl for reference, but could remove if needed
            # os.remove(temp_train_file)
            print(f"Training data saved at: {temp_train_file}")

        return output_dir
    except subprocess.CalledProcessError as e:
        print(f"\nError during training: {e}")
        sys.exit(1)


def main():
    # ============================================
    # Manual Configuration
    # ============================================
    # Set debug mode: True for 10% SNLI + full MultiNLI contrast, False for full SNLI + full MultiNLI contrast
    IS_DEBUG = False

    # ============================================

    parser = argparse.ArgumentParser(
        description="Train inoculated model on SNLI + MultiNLI contrast set"
    )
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
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=True,
        help="Enable FP16 mixed precision training (GPU optimization)",
    )
    parser.add_argument(
        "--no_fp16",
        dest="fp16",
        action="store_false",
        help="Disable FP16 mixed precision training",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=4,
        help="Number of workers for data loading (GPU optimization, default: 4)",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of gradient accumulation steps (default: 1)",
    )

    args = parser.parse_args()

    train_inoculated_model(
        is_debug=IS_DEBUG,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_train_samples=args.max_train_samples,
        fp16=args.fp16,
        dataloader_num_workers=args.dataloader_num_workers,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )


if __name__ == "__main__":
    main()
