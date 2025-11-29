import datasets


def load_snli_dataset(is_debug=False, sample_ratio=0.1):
    """Load SNLI dataset with optional stratified sampling."""
    dataset = datasets.load_dataset("snli")
    dataset = dataset.filter(lambda ex: ex["label"] != -1)

    if is_debug:
        train_dataset = dataset["train"]
        train_sampled = train_dataset.train_test_split(
            test_size=1 - sample_ratio,
            stratify_by_column="label",
            seed=42,
        )
        sampled_train = train_sampled["train"]
        dataset = datasets.DatasetDict(
            {"train": sampled_train, "validation": dataset["validation"]}
        )

        print(f"Loaded SNLI dataset with stratified sampling:")
        print(
            f"  Train: {len(sampled_train)} examples ({sample_ratio*100:.1f}% of original)"
        )
        print(f"  Validation: {len(dataset['validation'])} examples (full)")
    else:
        print(f"Loaded SNLI dataset (full):")
        print(f"  Train: {len(dataset['train'])} examples")
        print(f"  Validation: {len(dataset['validation'])} examples")

    return dataset


def get_label_distribution(dataset, split="train"):
    """Get label distribution for a dataset split."""
    label_counts = {}
    for example in dataset[split]:
        label = example["label"]
        label_counts[label] = label_counts.get(label, 0) + 1

    label_names = {0: "Entailment", 1: "Neutral", 2: "Contradiction"}
    return {label_names.get(k, k): v for k, v in label_counts.items()}


if __name__ == "__main__":
    print("Testing data_loader.py\n")
    print("=" * 50)
    print("Test 1: Debug mode (10% sampling)")
    print("=" * 50)
    dataset_debug = load_snli_dataset(is_debug=True, sample_ratio=0.1)
    print(f"\nLabel distribution (train):")
    train_dist = get_label_distribution(dataset_debug, "train")
    for label, count in train_dist.items():
        print(f"  {label}: {count}")

    print("\n" + "=" * 50)
    print("Test 2: Full dataset")
    print("=" * 50)
    dataset_full = load_snli_dataset(is_debug=False)
    print(f"\nLabel distribution (train):")
    train_dist_full = get_label_distribution(dataset_full, "train")
    for label, count in train_dist_full.items():
        print(f"  {label}: {count}")
