# Data Card: Cocoa Pod Disease & Pest Dataset

## 1. Overview & Provenance
This dataset adapts COCO-style cocoa pod annotations into a 3-class crop classification dataset (`healthy`, `black_pod_rot`, and `pod_borer`) for `cocoa-pod-pipeline`.

* **Source & Creation:** SuperAnnotate AI (`https://superannotate.ai`), version `1.0`, created `26/07/2021` (license `id: 1`)[cite: 1]
* **Raw Annotations:** COCO-style JSON (`data/raw/train/COCO_train.json`) with `1080 × 1080` JPEG images, polygon segmentations, bounding boxes, and category IDs; validation source rows start from `data/interim/val_crops_metadata.csv`[cite: 1, 3, 4, 5]
* **Output Format:** Padded `RGB` JPEG crops (`quality=95`) stored under `data/processed/<split>/<category_name>/` for `ImageFolder`, paired with split metadata CSVs (`train_crops_metada.csv`, `val_crops_metada.csv`, `test_crops_metada.csv`)[cite: 3, 5]

## 2. Label Resolution & Cropping (`clean_data.py`)
* **Image Baseline Labels:** Infers a starting label (`healthy`, `black pod rot`, or `pod borer`) from category names, `file_name`, or `path`, defaulting to `healthy` when no explicit match is found[cite: 3].
* **Box Label Resolution:** Resolves every valid box (`w > 1`, `h > 1`) without dropping annotations—mapping empty, `cocoa`, or `healthy` boxes to `healthy` on single-box/healthy images (unless a specific non-cocoa box label applies), or inheriting the image-level disease/pest label when a box only says `cocoa` or `healthy` on an affected image[cite: 3].
* **Cropping Rules:** Applies EXIF orientation transpose, converts to `RGB`, skips `"mask"` files, adds `5%` (`padding_ratio = 0.05`) padding around `[x, y, w, h]` clamped to image bounds, and saves `img{img_id}_ann{ann_id}_{safe_cat}.jpg`[cite: 3].

## 3. Quality Audit & Deduplication (`inspect_files.py`)
Before finalizing splits, `audit_train_val_crops` and `filter_audited_splits` check crop integrity and deduplicate byte-identical files[cite: 4]:

* **Quality Filters (Dropped):** Missing/corrupt files (`file_missing_or_corrupt`), minimum side `< 32` px (`tiny_crop`), aspect ratio `> 4.0` (`extreme_aspect`), luminance std dev `< 8.0` (`low_contrast`), and heavy luminance clipping (`<= 5.0` or `>= 250.0` exceeding `25%` of pixels)[cite: 4].
* **Exact vs. Near Duplicates:** Computes exact `MD5` hashes and `8×8` `dHash` values; removes extra byte-identical `exact_md5` duplicates (`keep="first"`) while **retaining** `dHash` near-duplicates[cite: 4].

## 4. Splits & Class Distribution (`split_data.py`)
* **Train Set:** Uses `data/interim/train_crops_metada.csv` and copies crops into `data/processed/train/<category_name>/` (`data/processed/train_crops_metada.csv`)[cite: 5]. *(Note: verify `train_crops_metada.csv` paths across `clean_data.py`, `inspect_files.py`, and `split_data.py` so interim and processed files do not overwrite each other unexpectedly.)*[cite: 3, 4, 5]
* **Validation & Test Sets:** Splits `data/interim/val_crops_metada.csv` `50/50` (`test_size = 0.5`, `random_state = 42`, stratified on `category_name` when class counts allow) into `data/processed/val/<category_name>/` and `data/processed/test/<category_name>/`[cite: 5].

| Split | Total Crops | `healthy` (%) | `black_pod_rot` (%) | `pod_borer` (%) |
| :--- | :--- | :--- | :--- | :--- |
| **Train** | *[TODO: count]* | *[TODO: %]* | *[TODO: %]* | *[TODO: %]* |
| **Val** | *[TODO: count]* | *[TODO: %]* | *[TODO: %]* | *[TODO: %]* |
| **Test** | *[TODO: count]* | *[TODO: %]* | *[TODO: %]* | *[TODO: %]* |

## 5. Limitations & Leakage Risks
* **Potential Source / Near-Duplicate Overlap:** Splitting cropped boxes (`train_test_split` on crop rows) and keeping `dHash` near-duplicates means crops from the same source image or pod can appear across splits, which can inflate validation/test scores[cite: 4, 5].
* **Heuristic Fallback Labels:** Defaulting unmatched images to `healthy` and inheriting labels on multi-box images can introduce noisy labels on ambiguous samples[cite: 3].
* **Domain & Geographic Shift:** A 2021 SuperAnnotate export lacking farm location or camera metadata may not capture all lighting, background, or pod-stage variations on Cameroonian farms without additional field validation[cite: 1].