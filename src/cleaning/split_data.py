from pathlib import Path
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_COL = "category_name"
CROP_COL = "crop_path"
PROCESSED_ROOT = Path("data/processed")


def copy_split_crops_to_processed(
    df: pd.DataFrame,
    split_name: str,
    processed_root: Path = PROCESSED_ROOT,
    crop_col: str = CROP_COL,
    label_col: str = LABEL_COL,
) -> pd.DataFrame:
    """Copy crop files for a split into processed_root/<split_name>/<category_name>/
    for ImageFolder compatibility and return a DataFrame with crop_path updated.
    """
    if crop_col not in df.columns:
        raise KeyError(f"Column '{crop_col}' not found in DataFrame for split '{split_name}'.")
    if label_col not in df.columns:
        raise KeyError(f"Column '{label_col}' not found in DataFrame for split '{split_name}'.")

    split_dir = Path(processed_root) / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    updated = df.copy().reset_index(drop=True)
    new_paths: list[str] = []

    for idx, row in updated.iterrows():
        src = Path(str(row[crop_col]))
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"[{split_name}] Crop file not found at row {idx}: {src}")

        cls_name = str(row[label_col]).strip()
        if not cls_name or cls_name.lower() == "nan":
            raise ValueError(f"[{split_name}] Missing category label at row {idx}")

        class_dir = split_dir / cls_name
        class_dir.mkdir(parents=True, exist_ok=True)

        ext = src.suffix if src.suffix else ".jpg"
        dst_name = f"{split_name}_{idx:04d}_{src.stem}{ext}"
        dst = class_dir / dst_name
        shutil.copy2(src, dst)
        new_paths.append(dst.as_posix())

    updated[crop_col] = new_paths
    print(f"[{split_name.upper()}] Copied {len(updated)} crops -> {split_dir}/<class>/")
    return updated


def split_val_to_val_and_test(
    val_df: pd.DataFrame,
    label_col: str = LABEL_COL,
    test_size: float = 0.5,
    random_state: int = 42,
    val_out_path: Path = PROCESSED_ROOT / "val_crops_metada.csv",
    test_out_path: Path = PROCESSED_ROOT / "test_crops_metada.csv",
    processed_root: Path = PROCESSED_ROOT,
    crop_col: str = CROP_COL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the filtered validation DataFrame evenly (default 50/50) into
    final val and held-out test sets, copy crop files into processed/val/<class>/
    and processed/test/<class>/, and save both updated CSVs.
    """
    if Path(val_out_path) == Path(test_out_path):
        raise ValueError("val_out_path and test_out_path must point to different files.")

    stratify_target = None
    if label_col in val_df.columns:
        vc = val_df[label_col].value_counts(dropna=True)
        if len(vc) > 1 and vc.min() >= 2:
            stratify_target = val_df[label_col]

    raw_val_df, raw_test_df = train_test_split(
        val_df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    new_val_df = copy_split_crops_to_processed(
        raw_val_df,
        split_name="val",
        processed_root=processed_root,
        crop_col=crop_col,
        label_col=label_col,
    )
    new_test_df = copy_split_crops_to_processed(
        raw_test_df,
        split_name="test",
        processed_root=processed_root,
        crop_col=crop_col,
        label_col=label_col,
    )

    Path(val_out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(test_out_path).parent.mkdir(parents=True, exist_ok=True)

    new_val_df.to_csv(val_out_path, index=False)
    new_test_df.to_csv(test_out_path, index=False)

    print(f"Saved final VAL ({len(new_val_df)} rows) -> {val_out_path}")
    print(f"Saved held-out TEST ({len(new_test_df)} rows) -> {test_out_path}")
    return new_val_df, new_test_df


def print_split_category_stats(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: str = LABEL_COL,
) -> pd.DataFrame:
    """Print count and percentage breakdown of each category across train, val, and test."""
    splits = {"train": train_df, "val": val_df, "test": test_df}
    summary_rows = []

    all_labels = sorted(
        set(train_df[label_col].dropna().unique())
        | set(val_df[label_col].dropna().unique())
        | set(test_df[label_col].dropna().unique())
    )

    for split_name, df in splits.items():
        total = len(df)
        counts = df[label_col].value_counts(dropna=False)
        for lbl in all_labels:
            cnt = int(counts.get(lbl, 0))
            pct = (cnt / total * 100.0) if total > 0 else 0.0
            summary_rows.append(
                {
                    "split": split_name,
                    "category": lbl,
                    "count": cnt,
                    "percentage": round(pct, 2),
                    "split_total": total,
                }
            )

    stats_df = pd.DataFrame(summary_rows)
    pct_pivot = stats_df.pivot(index="category", columns="split", values="percentage")[
        ["train", "val", "test"]
    ]
    cnt_pivot = stats_df.pivot(index="category", columns="split", values="count")[
        ["train", "val", "test"]
    ]

    print("\n=== CATEGORY PERCENTAGE (%) PER SPLIT ===")
    print(pct_pivot.to_string())

    print("\n=== CATEGORY COUNTS PER SPLIT ===")
    print(cnt_pivot.to_string())

    print("\n=== SPLIT SIZES ===")
    for name, df in splits.items():
        print(f"  {name}: {len(df)} crops")

    return stats_df


if __name__ == "__main__":
    raw_train_df = pd.read_csv("data/interim/train_crops_metada.csv")
    val_source_df = pd.read_csv("data/interim/val_crops_metada.csv")

    train_df = copy_split_crops_to_processed(
        raw_train_df,
        split_name="train",
        processed_root=PROCESSED_ROOT,
        crop_col=CROP_COL,
        label_col=LABEL_COL,
    )
    train_out_path = PROCESSED_ROOT / "train_crops_metada.csv"
    train_df.to_csv(train_out_path, index=False)
    print(f"Saved TRAIN ({len(train_df)} rows) -> {train_out_path}")

    val_df, test_df = split_val_to_val_and_test(
        val_df=val_source_df,
        label_col=LABEL_COL,
        test_size=0.5,
        random_state=42,
        val_out_path=PROCESSED_ROOT / "val_crops_metada.csv",
        test_out_path=PROCESSED_ROOT / "test_crops_metada.csv",
        processed_root=PROCESSED_ROOT,
        crop_col=CROP_COL,
    )

    print_split_category_stats(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        label_col=LABEL_COL,
    )