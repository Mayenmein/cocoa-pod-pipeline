import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


def _compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a difference hash (dHash) for near-duplicate crop detection."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.float32)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bit_string = "".join("1" if v else "0" for v in diff.flatten())
    return f"{int(bit_string, 2):0{(hash_size * hash_size) // 4}x}"


def _print_progress(current: int, total: int, bar_len: int = 30) -> None:
    """Render a clean percentage progress bar to stdout."""
    if total <= 0:
        return
    pct = (current / total) * 100.0
    filled = int(round((current / total) * bar_len))
    bar = "#" * filled + "-" * (bar_len - filled)
    end = "\n" if current >= total else "\r"
    print(f"Auditing crops: [{bar}] {pct:5.1f}% ({current}/{total})", end=end, flush=True)


def audit_train_val_crops(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    crop_col: str = "crop_path",
    image_id_col: str = "image_id",
    min_side_px: int = 32,
    max_aspect_ratio: float = 4.0,
    min_std_dev: float = 8.0,
    high_clip_pct: float = 0.25,
    low_clip_pct: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit existing train and val crop tables for corrupt files, tiny/stretched
    crops, low contrast/clipping, and exact/near duplicates via image hashes.
    Returns annotated copies of train_df and val_df without deleting files.
    """
    train_out = train_df.copy()
    val_out = val_df.copy()
    train_out["_audit_split"] = "train"
    val_out["_audit_split"] = "val"

    combined = pd.concat([train_out, val_out], ignore_index=True)
    total_rows = len(combined)

    # First pass: inspect image files, dimensions, aspect ratio, contrast, clipping, hashes
    records: list[dict] = []
    for step, (idx, row) in enumerate(combined.iterrows(), start=1):
        raw_path = row.get(crop_col, "")
        p = Path(str(raw_path)) if pd.notna(raw_path) and str(raw_path).strip() else None

        if p is None or not p.exists() or not p.is_file():
            records.append(
                {
                    "_row_idx": idx,
                    "file_missing_or_corrupt": True,
                    "width": np.nan,
                    "height": np.nan,
                    "aspect_ratio": np.nan,
                    "tiny_crop": False,
                    "extreme_aspect": False,
                    "low_contrast": False,
                    "heavy_clipping": False,
                    "exact_md5": None,
                    "dhash": None,
                }
            )
            _print_progress(step, total_rows)
            continue

        try:
            exact_md5 = hashlib.md5(p.read_bytes()).hexdigest()
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                w, h = im.size
                if w <= 0 or h <= 0:
                    raise ValueError("Non-positive image dimensions")

                dhash = _compute_dhash(im)
                arr = np.asarray(im, dtype=np.float32)

            aspect_ratio = max(w / h, h / w)
            tiny_crop = min(w, h) < min_side_px
            extreme_aspect = aspect_ratio > max_aspect_ratio

            # Luminance-like mean intensity for contrast and clipping checks
            luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            std_dev = float(np.std(luma))
            low_pct = float(np.mean(luma <= 5.0))
            high_pct = float(np.mean(luma >= 250.0))

            low_contrast = std_dev < min_std_dev
            heavy_clipping = (low_pct > high_clip_pct) or (high_pct > low_clip_pct)

            records.append(
                {
                    "_row_idx": idx,
                    "file_missing_or_corrupt": False,
                    "width": w,
                    "height": h,
                    "aspect_ratio": round(aspect_ratio, 3),
                    "tiny_crop": tiny_crop,
                    "extreme_aspect": extreme_aspect,
                    "low_contrast": low_contrast,
                    "heavy_clipping": heavy_clipping,
                    "exact_md5": exact_md5,
                    "dhash": dhash,
                }
            )
        except Exception:
            records.append(
                {
                    "_row_idx": idx,
                    "file_missing_or_corrupt": True,
                    "width": np.nan,
                    "height": np.nan,
                    "aspect_ratio": np.nan,
                    "tiny_crop": False,
                    "extreme_aspect": False,
                    "low_contrast": False,
                    "heavy_clipping": False,
                    "exact_md5": None,
                    "dhash": None,
                }
            )

        _print_progress(step, total_rows)

    audit_df = pd.DataFrame(records).set_index("_row_idx")
    combined = pd.concat([combined, audit_df], axis=1)

    # 2. Detect exact and near duplicates via content hashes (no cross-split image_id check)
    valid_md5 = combined["exact_md5"].dropna()
    dup_md5_vals = set(valid_md5[valid_md5.duplicated(keep=False)])
    combined["exact_duplicate"] = combined["exact_md5"].isin(dup_md5_vals)

    train_md5 = set(combined.loc[combined["_audit_split"] == "train", "exact_md5"].dropna())
    val_md5 = set(combined.loc[combined["_audit_split"] == "val", "exact_md5"].dropna())
    cross_split_md5 = train_md5 & val_md5
    combined["cross_split_exact_dup"] = combined["exact_md5"].isin(cross_split_md5)

    valid_dhash = combined["dhash"].dropna()
    dup_dhash_vals = set(valid_dhash[valid_dhash.duplicated(keep=False)])
    combined["near_duplicate_dhash"] = combined["dhash"].isin(dup_dhash_vals)

    train_dhash = set(combined.loc[combined["_audit_split"] == "train", "dhash"].dropna())
    val_dhash = set(combined.loc[combined["_audit_split"] == "val", "dhash"].dropna())
    cross_split_dhash = train_dhash & val_dhash
    combined["cross_split_near_dup"] = combined["dhash"].isin(cross_split_dhash)

    flag_cols = [
        "file_missing_or_corrupt",
        "tiny_crop",
        "extreme_aspect",
        "low_contrast",
        "heavy_clipping",
        "exact_duplicate",
        "cross_split_exact_dup",
        "near_duplicate_dhash",
        "cross_split_near_dup",
    ]
    combined["needs_review"] = combined[flag_cols].any(axis=1)

    # Print summary report
    for split_name in ["train", "val"]:
        sub = combined[combined["_audit_split"] == split_name]
        print(f"\n--- {split_name.upper()} ({len(sub)} crops) ---")
        for col in flag_cols:
            print(f"  {col}: {int(sub[col].sum())}")
        print(f"  total flagged (needs_review): {int(sub['needs_review'].sum())}")

    train_audited = (
        combined[combined["_audit_split"] == "train"]
        .drop(columns=["_audit_split"])
        .copy()
    )
    val_audited = (
        combined[combined["_audit_split"] == "val"]
        .drop(columns=["_audit_split"])
        .copy()
    )

    return train_audited, val_audited

from pathlib import Path
import pandas as pd


def filter_audited_splits(
    train_audited: pd.DataFrame,
    val_audited: pd.DataFrame,
    drop_exact_duplicates: bool = True,
    train_csv_path: Path = Path("data/interim/train_crops_metada.csv"),
    val_csv_path: Path = Path("data/interim/val_crops_metada.csv"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter both train and val audited DataFrames by removing corrupt/missing files,
    tiny crops, extreme aspect ratios, low contrast, heavy clipping, and (optionally)
    extra byte-identical exact duplicates (keeping one copy per exact_md5), while
    keeping near-duplicates (dHash) intact. Writes updated CSV files to disk.
    """
    quality_flags = [
        "file_missing_or_corrupt",
        "tiny_crop",
        "extreme_aspect",
        "low_contrast",
        "heavy_clipping",
    ]

    def _clean_and_save(
        df: pd.DataFrame,
        split_name: str,
        out_csv: Path,
    ) -> pd.DataFrame:
        out = df.copy()
        active_flags = [col for col in quality_flags if col in out.columns]
        quality_mask = (
            out[active_flags].fillna(False).any(axis=1)
            if active_flags
            else pd.Series(False, index=out.index)
        )
        quality_dropped = int(quality_mask.sum())

        cleaned = out.loc[~quality_mask].copy()
        extra_dup_dropped = 0

        if drop_exact_duplicates and "exact_md5" in cleaned.columns:
            has_hash = cleaned["exact_md5"].notna()
            extra_dup_mask = has_hash & cleaned.duplicated(subset=["exact_md5"], keep="first")
            extra_dup_dropped = int(extra_dup_mask.sum())
            cleaned = cleaned.loc[~extra_dup_mask].copy()

        cleaned = cleaned.reset_index(drop=True)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(out_csv, index=False)

        total_dropped = quality_dropped + extra_dup_dropped
        print(
            f"[{split_name.upper()}] Removed {total_dropped} rows "
            f"({quality_dropped} quality-flagged, {extra_dup_dropped} extra exact duplicates) -> "
            f"Kept {len(cleaned)}/{len(out)} crops (near_duplicate_dhash preserved) | "
            f"Saved: {out_csv}"
        )
        return cleaned

    train_clean = _clean_and_save(train_audited, "train", Path(train_csv_path))
    val_clean = _clean_and_save(val_audited, "val", Path(val_csv_path))
    return train_clean, val_clean

if __name__ == "__main__":
    train_df = pd.read_csv("data/interim/train_crops_metada.csv")
    val_df = pd.read_csv("data/interim/val_crops_metada.csv")

    train_audited, val_audited = audit_train_val_crops(
    train_df=train_df,
    val_df=val_df,
    crop_col="crop_path",
    image_id_col="image_id",
)

    train_filtered, val_filtered = filter_audited_splits(
        train_audited=train_audited,
        val_audited=val_audited,
        drop_exact_duplicates=True,
    )
