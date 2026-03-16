"""Train/validation/test splitting with stratification."""

import pandas as pd
from sklearn.model_selection import train_test_split


def create_splits(
    df: pd.DataFrame,
    label_col: str = "label",
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified train/val/test splits.

    Stratifies by both label and source to avoid data leakage.

    Args:
        df: Full dataset DataFrame with text, label, source columns
        label_col: Column to use for labels ("label" for 5-class, "binary_label" for binary)
        test_size: Fraction for test set
        val_size: Fraction for validation set
        random_seed: Random seed for reproducibility

    Returns:
        (train_df, val_df, test_df) tuple
    """
    # Create a stratification key combining label and source
    df = df.copy()
    df["_strat_key"] = df[label_col].astype(str) + "_" + df["source"].astype(str)

    # Check minimum class sizes for stratification
    min_count = df["_strat_key"].value_counts().min()
    stratify_col = "_strat_key" if min_count >= 3 else label_col

    # First split: train+val vs test
    train_val, test = train_test_split(
        df,
        test_size=test_size,
        random_state=random_seed,
        stratify=df[stratify_col],
    )

    # Second split: train vs val
    val_fraction = val_size / (1 - test_size)

    # Recompute stratify for the smaller set
    min_count_tv = train_val[stratify_col].value_counts().min()
    strat_col_tv = stratify_col if min_count_tv >= 2 else label_col

    train, val = train_test_split(
        train_val,
        test_size=val_fraction,
        random_state=random_seed,
        stratify=train_val[strat_col_tv],
    )

    # Clean up
    for split in [train, val, test]:
        split.drop(columns=["_strat_key"], inplace=True, errors="ignore")

    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def print_split_stats(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, label_col: str = "label"):
    """Print distribution stats for each split."""
    for name, split in [("Train", train), ("Val", val), ("Test", test)]:
        print(f"\n{name}: {len(split)} samples")
        dist = split[label_col].value_counts(normalize=True)
        for label, pct in dist.items():
            print(f"  {label}: {pct:.1%} ({split[label_col].eq(label).sum()})")
