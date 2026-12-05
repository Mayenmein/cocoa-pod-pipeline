import json
import math
from pathlib import Path
from PIL import Image, ImageOps
import pandas as pd
import matplotlib.patches as patches
import matplotlib.pyplot as plt

def _infer_image_original_label(
    img_meta: dict,
    anns: list[dict],
    categories: dict[int, str],
) -> str:
    """Infer an image's original class ('healthy', 'black pod rot', or 'pod borer')."""
    cat_names = [
        str(categories.get(a.get("category_id"), "")).strip().lower()
        for a in anns
    ]
    file_str = str(img_meta.get("file_name", "")).lower()
    path_str = str(img_meta.get("path", "")).lower()
    combined_meta = f"{file_str} {path_str}"

    if any("healthy" in c for c in cat_names) or "healthy" in combined_meta:
        return "healthy"
    if (
        any("black pod rot" in c for c in cat_names)
        or "black_pod_rot" in combined_meta
        or "black pod rot" in combined_meta
    ):
        return "black pod rot"
    if (
        any("pod borer" in c for c in cat_names)
        or "pod_borer" in combined_meta
        or "pod borer" in combined_meta
    ):
        return "pod borer"

    return "healthy"


def _resolve_box_label(
    box_cat_name: str,
    image_original_label: str,
    image_box_count: int,
) -> str:
    """Resolve each box to 'healthy', 'black pod rot', or 'pod borer' without dropping boxes."""
    box_norm = box_cat_name.strip().lower()
    img_norm = image_original_label.strip().lower()

    if img_norm == "healthy":
        if image_box_count <= 1 or box_norm in {"", "cocoa", "healthy"}:
            return "healthy"
        return box_norm

    if box_norm in {"", "cocoa", "healthy"}:
        return img_norm
    return box_norm


def crop_annotated_boxes(
    json_path: Path,
    raw_dir: Path,
    out_dir: Path,
    metadata_path: Path | None = Path("data/interim/val_crops_metadata.csv"),
    padding_ratio: float = 0.05,
) -> pd.DataFrame:
    """Crop every bounding box in the COCO/SuperAnnotate JSON into out_dir with resolved labels and save metadata."""
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    categories = {c["id"]: c["name"] for c in data.get("categories", [])}
    images_by_id = {img["id"]: img for img in data.get("images", [])}

    # Index RGB files by lowercase filename (skipping obvious mask files)
    image_lookup: dict[str, Path] = {}
    for p in raw_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            if "mask" in p.stem.lower():
                continue
            image_lookup.setdefault(p.name.lower(), p)

    # Group valid annotations per image to know box counts and original image labels
    valid_anns_by_img: dict[int, list[dict]] = {}
    for ann in data.get("annotations", []):
        bbox = ann.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = [float(v) for v in bbox]
        if w <= 1 or h <= 1:
            continue
        img_id = ann["image_id"]
        if img_id in images_by_id:
            valid_anns_by_img.setdefault(img_id, []).append(ann)

    image_orig_labels = {
        img_id: _infer_image_original_label(
            img_meta=images_by_id[img_id],
            anns=anns,
            categories=categories,
        )
        for img_id, anns in valid_anns_by_img.items()
    }
    image_box_counts = {
        img_id: len(anns) for img_id, anns in valid_anns_by_img.items()
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    cropped_records: list[dict] = []

    for img_id, anns in valid_anns_by_img.items():
        img_meta = images_by_id[img_id]
        src_path = image_lookup.get(Path(img_meta["file_name"]).name.lower())
        if src_path is None:
            continue

        orig_img_label = image_orig_labels[img_id]
        box_count = image_box_counts[img_id]

        with Image.open(src_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            img_w, img_h = im.size

            for ann in anns:
                x, y, w, h = [float(v) for v in ann["bbox"]]
                pad_x = w * padding_ratio
                pad_y = h * padding_ratio

                x1 = max(0, int(round(x - pad_x)))
                y1 = max(0, int(round(y - pad_y)))
                x2 = min(img_w, int(round(x + w + pad_x)))
                y2 = min(img_h, int(round(y + h + pad_y)))

                if x2 <= x1 or y2 <= y1:
                    continue

                crop = im.crop((x1, y1, x2, y2))
                crop_w, crop_h = crop.size

                cat_id = ann.get("category_id")
                raw_cat_name = str(categories.get(cat_id, cat_id))
                resolved_cat_name = _resolve_box_label(
                    box_cat_name=raw_cat_name,
                    image_original_label=orig_img_label,
                    image_box_count=box_count,
                )
                safe_cat = resolved_cat_name.lower().replace(" ", "_")

                crop_filename = f"img{img_id}_ann{ann['id']}_{safe_cat}.jpg"
                crop_path = out_dir / crop_filename
                crop.save(crop_path, format="JPEG", quality=95)

                cropped_records.append(
                    {
                        "image_id": img_id,
                        "annotation_id": ann["id"],
                        "file_name": img_meta["file_name"],
                        "original_path": src_path.as_posix(),
                        "crop_path": crop_path.as_posix(),
                        "category_id": cat_id,
                        "raw_category_name": raw_cat_name,
                        "image_original_label": orig_img_label,
                        "image_box_count": box_count,
                        "category_name": resolved_cat_name,
                        "bbox_x": x,
                        "bbox_y": y,
                        "bbox_w": w,
                        "bbox_h": h,
                        "crop_x1": x1,
                        "crop_y1": y1,
                        "crop_x2": x2,
                        "crop_y2": y2,
                        "crop_width": crop_w,
                        "crop_height": crop_h,
                        "crop_area": crop_w * crop_h,
                    }
                )

    df = pd.DataFrame(cropped_records)

    if metadata_path is not None:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = metadata_path.suffix.lower()
        if suffix == ".csv":
            df.to_csv(metadata_path, index=False)
        elif suffix == ".json":
            df.to_json(metadata_path, orient="records", indent=2)
        elif suffix == ".parquet":
            df.to_parquet(metadata_path, index=False)
        else:
            raise ValueError(
                f"Unsupported metadata extension '{suffix}'. Use .csv, .json, or .parquet."
            )

    return df

def plot_healthy_vs_cocoa(
    healthy_image_paths: list[Path | str],
    cocoa_labeled_paths: list[Path | str],
    n_per_group: int = 2,
) -> None:
    """Plot n_per_group original 'healthy' images beside n_per_group 'Cocoa'-labeled images."""
    healthy_sample = list(healthy_image_paths)[:n_per_group]
    cocoa_sample = list(cocoa_labeled_paths)[:n_per_group]

    total_cols = len(healthy_sample) + len(cocoa_sample)
    if total_cols == 0:
        raise ValueError("No images provided to plot.")

    fig, axes = plt.subplots(1, total_cols, figsize=(4 * total_cols, 4))
    if total_cols == 1:
        axes = [axes]

    items = [("Original Healthy", p) for p in healthy_sample] + [
        ("Labeled 'Cocoa'", p) for p in cocoa_sample
    ]

    for ax, (group_title, img_path) in zip(axes, items):
        path_obj = Path(img_path)
        with Image.open(path_obj) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            ax.imshow(im)
        ax.set_title(f"{group_title}\n{path_obj.name}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.show()

def sample_crowded_image_crops(
    metadata_path: Path,
    min_boxes_exclusive: int = 3,
    n_images: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    """Select source images with > min_boxes_exclusive boxes, sample up to n_images,
    and return all crop rows belonging to those sampled source images.
    """
    df = pd.read_csv(metadata_path)
    if df.empty:
        return df

    box_counts = df.groupby("image_id")["annotation_id"].count()
    eligible_ids = box_counts[box_counts > min_boxes_exclusive].index.tolist()

    if not eligible_ids:
        return df.iloc[0:0].copy()

    sample_count = min(n_images, len(eligible_ids))
    sampled_ids = (
        pd.Series(eligible_ids)
        .sample(n=sample_count, random_state=random_state)
        .tolist()
    )

    sampled_df = df[df["image_id"].isin(sampled_ids)].copy()
    sampled_df["image_box_count"] = sampled_df["image_id"].map(box_counts)
    sampled_df = sampled_df.sort_values(
        ["image_id", "annotation_id"], ascending=[True, True]
    ).reset_index(drop=True)

    return sampled_df

def plot_sampled_image_crops(
    sampled_df: pd.DataFrame,
    cols_per_row: int = 4,
    figsize_per_cell: float = 3.2,
) -> None:
    """Plot all crops for each sampled source image so you can inspect label accuracy."""
    if sampled_df.empty:
        print("No crops found matching the filter criteria.")
        return

    grouped = sampled_df.groupby("image_id", sort=True)
    print(
        f"Plotting {len(grouped)} sampled source images "
        f"({len(sampled_df)} total crop images)."
    )

    for image_id, group_df in grouped:
        n_crops = len(group_df)
        n_cols = min(cols_per_row, n_crops)
        n_rows = math.ceil(n_crops / n_cols)

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(figsize_per_cell * n_cols, figsize_per_cell * n_rows + 0.6),
        )

        if n_rows == 1 and n_cols == 1:
            axes_list = [axes]
        else:
            axes_list = list(axes.flat)

        file_name = str(group_df["file_name"].iloc[0])
        fig.suptitle(
            f"Source image_id={image_id} | {file_name} | total boxes={n_crops}",
            fontsize=11,
            fontweight="bold",
        )

        rows = list(group_df.iterrows())
        for idx, ax in enumerate(axes_list):
            if idx >= len(rows):
                ax.axis("off")
                continue

            _, row = rows[idx]
            crop_path = Path(str(row["crop_path"]))
            cat_name = str(row["category_name"])
            ann_id = row["annotation_id"]
            w = int(round(float(row["bbox_w"])))
            h = int(round(float(row["bbox_h"])))

            if crop_path.exists():
                with Image.open(crop_path) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    ax.imshow(im)
            else:
                ax.text(0.5, 0.5, "Missing crop", ha="center", va="center")

            ax.set_title(
                f"ann={ann_id} | {cat_name}\nbox={w}x{h}",
                fontsize=8.5,
            )
            ax.axis("off")

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.show()

def check_healthy_multi_box_from_metadata_and_json(
    metadata_path: Path = Path("data/interim/crops_metadata.csv"),
    json_path: Path = Path("data/raw/annotations.json"),
    raw_dir: Path = Path("data/raw"),
    cols_per_row: int = 3,
    figsize_per_cell: float = 4.5,
    n_samples: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """1) Find image_ids with > 1 box from metadata.
    2) Find healthy images from the original JSON.
    3) Filter to healthy images with > 1 box, sample up to n_samples, and plot them.
    """
    meta_df = pd.read_csv(metadata_path)
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    categories = {c["id"]: c["name"] for c in data.get("categories", [])}
    images_by_id = {img["id"]: img for img in data.get("images", [])}

    # 1. Images with more than 1 box from metadata
    box_counts = meta_df.groupby("image_id").size()
    multi_box_ids = set(box_counts[box_counts > 1].index)

    # 2. Healthy images from the original JSON
    healthy_cat_ids = {
        cid for cid, cname in categories.items() if "healthy" in str(cname).lower()
    }
    anns_by_img: dict[int, list[dict]] = {}
    for ann in data.get("annotations", []):
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    healthy_json_ids: set[int] = set()
    for img_id, img_meta in images_by_id.items():
        file_str = str(img_meta.get("file_name", ""))
        path_str = str(img_meta.get("path", ""))
        has_healthy_name = (
            "healthy" in Path(file_str).stem.lower()
            or "healthy" in path_str.lower()
        )
        has_healthy_cat = any(
            a.get("category_id") in healthy_cat_ids for a in anns_by_img.get(img_id, [])
        )
        if has_healthy_name or has_healthy_cat:
            healthy_json_ids.add(img_id)

    # 3. Filter: healthy images that have > 1 box
    intersection_ids = sorted(multi_box_ids & healthy_json_ids)

    print(f"Images with > 1 box (metadata): {len(multi_box_ids)}")
    print(f"Healthy images (JSON): {len(healthy_json_ids)}")
    print(f"Healthy images with > 1 box (intersection): {len(intersection_ids)}")

    if not intersection_ids:
        print("Good news: no healthy images have more than one box.")
        return pd.DataFrame(columns=["image_id", "file_name", "box_count", "labels"])

    sample_count = min(n_samples, len(intersection_ids))
    target_ids = (
        pd.Series(intersection_ids)
        .sample(n=sample_count, random_state=random_state)
        .sort_values()
        .tolist()
    )
    print(f"Plotting {len(target_ids)} sampled images from the intersection.")

    # Index raw images by lowercase filename
    image_lookup: dict[str, Path] = {}
    for p in raw_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            if "mask" in p.stem.lower():
                continue
            image_lookup.setdefault(p.name.lower(), p)

    rows_summary = []
    n_cols = min(cols_per_row, len(target_ids))
    n_rows = (len(target_ids) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(figsize_per_cell * n_cols, figsize_per_cell * n_rows),
    )
    axes_list = [axes] if n_rows == 1 and n_cols == 1 else list(axes.flat)

    for idx, ax in enumerate(axes_list):
        if idx >= len(target_ids):
            ax.axis("off")
            continue

        img_id = target_ids[idx]
        img_meta = images_by_id[img_id]
        file_name = str(img_meta.get("file_name", ""))
        anns = anns_by_img.get(img_id, [])

        labels = [
            str(categories.get(a.get("category_id"), a.get("category_id")))
            for a in anns
        ]
        rows_summary.append(
            {
                "image_id": img_id,
                "file_name": file_name,
                "box_count": len(anns),
                "labels": ", ".join(labels),
            }
        )

        src_path = image_lookup.get(Path(file_name).name.lower())
        if src_path is not None and src_path.exists():
            with Image.open(src_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                ax.imshow(im)

            for a in anns:
                bbox = a.get("bbox")
                if bbox and len(bbox) == 4:
                    x, y, w, h = [float(v) for v in bbox]
                    cat_name = categories.get(
                        a.get("category_id"), str(a.get("category_id"))
                    )
                    rect = patches.Rectangle(
                        (x, y),
                        w,
                        h,
                        linewidth=2,
                        edgecolor="lime",
                        facecolor="none",
                    )
                    ax.add_patch(rect)
                    ax.text(
                        x,
                        max(0, y - 6),
                        cat_name,
                        color="lime",
                        fontsize=8.5,
                        fontweight="bold",
                        bbox=dict(
                            boxstyle="round,pad=0.15", facecolor="black", alpha=0.7
                        ),
                    )
        else:
            ax.text(0.5, 0.5, "Image not found", ha="center", va="center")

        ax.set_title(
            f"img_id={img_id} | boxes={len(anns)}\n{Path(file_name).name}",
            fontsize=8.5,
        )
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    summary_df = pd.DataFrame(rows_summary)
    print(summary_df.to_string(index=False))
    return summary_df



json_file = Path("data/raw/train/COCO_train.json")
raw_dir = Path("data/raw")
crops_dir = Path("data/interim/train/crops")

if __name__ == "__main__":

    crops_df = crop_annotated_boxes(
        json_path=json_file,
        raw_dir=raw_dir,
        out_dir=crops_dir,
        metadata_path=Path("data/interim/train_crops_metada.csv"),
    )

    # 2 original images whose filename has "healthy"
    healthy_originals = [
        row["original_path"]
        for _, row in crops_df.iterrows()
        if "healthy" in Path(str(row["file_name"])).stem.lower()
    ]

    # 2 cropped images whose annotation category_name is "Cocoa"
    cocoa_crops = [
        row["crop_path"]
        for _, row in crops_df.iterrows()
        if str(row["category_name"]).strip().lower() == "cocoa"
    ]

    #plot_healthy_vs_cocoa(healthy_originals, cocoa_crops, n_per_group=2)
