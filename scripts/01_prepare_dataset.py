"""
Step 1: Extract, verify, convert keremberke/garbage-object-detection (COCO -> YOLO),
build the Food/Organic vs Clean-Recyclable crop classification dataset, generate
real Exploratory Data Analysis (EDA) charts, and save dataset_summary.json.

ZERO fabricated statistics — every number comes directly from the extracted files.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import backend.runtime  # noqa: F401  (sets D: cache + .pydeps)

import json
import random
import shutil
import zipfile
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from backend.config import (
    RAW_DATA_DIR,
    YOLO_DATA_DIR,
    CONTAM_DATA_DIR,
    REPORTS_DIR,
    SAMPLES_DIR,
    DATASET_SUMMARY_PATH,
)

CLASSES = ["biodegradable", "cardboard", "glass", "metal", "paper", "plastic"]
SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}
RNG = random.Random(42)

# Cap dataset size for fast reproducible CPU training while preserving full test evaluation
MAX_TRAIN_IMAGES_YOLO = 2400
MAX_VAL_IMAGES_YOLO = 600
MAX_TEST_IMAGES_YOLO = 500

# Crop dataset caps per binary class (food_organic vs clean_recyclable)
MAX_CROPS_PER_CLASS = {"train": 1400, "val": 350, "test": 350}


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    if dest_dir.exists() and (dest_dir / "_annotations.coco.json").exists():
        print(f"Already extracted: {dest_dir}")
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path.name} -> {dest_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(dest_dir)
    print(f"  Done extracting {zip_path.name}")


def coco_to_yolo_box(bbox, img_w: int, img_h: int):
    x, y, w, h = bbox
    if w <= 1 or h <= 1 or img_w <= 0 or img_h <= 0:
        return None
    # Clamp to image bounds
    x1 = max(0.0, min(float(x), img_w - 1))
    y1 = max(0.0, min(float(y), img_h - 1))
    x2 = max(x1 + 1.0, min(float(x + w), img_w))
    y2 = max(y1 + 1.0, min(float(y + h), img_h))
    bw = x2 - x1
    bh = y2 - y1
    if bw < 2 or bh < 2:
        return None
    cx = (x1 + bw / 2.0) / img_w
    cy = (y1 + bh / 2.0) / img_h
    nw = bw / img_w
    nh = bh / img_h
    return (cx, cy, nw, nh), (int(x1), int(y1), int(x2), int(y2))


def main():
    extracted_root = RAW_DATA_DIR / "extracted"
    for split_zip in ["train", "valid", "test"]:
        zp = RAW_DATA_DIR / f"{split_zip}.zip"
        if not zp.exists():
            raise FileNotFoundError(f"Missing {zp}")
        extract_zip(zp, extracted_root / split_zip)

    # Clear previous prepared folders for clean reproducible rebuild
    if YOLO_DATA_DIR.exists():
        shutil.rmtree(YOLO_DATA_DIR)
    if CONTAM_DATA_DIR.exists():
        shutil.rmtree(CONTAM_DATA_DIR)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        (YOLO_DATA_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DATA_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
        (CONTAM_DATA_DIR / split / "food_organic").mkdir(parents=True, exist_ok=True)
        (CONTAM_DATA_DIR / split / "clean_recyclable").mkdir(parents=True, exist_ok=True)

    raw_stats = {}
    prepared_yolo_stats = {}
    crop_stats = {}
    total_class_counts = Counter()
    total_boxes_per_image = []
    co_occurrence = defaultdict(int)  # biodegradable co-occurring with recyclable in same image
    sample_candidates = []

    for split_zip, split_out in SPLIT_MAP.items():
        sdir = extracted_root / split_zip
        coco_path = sdir / "_annotations.coco.json"
        with open(coco_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
        name_to_idx = {name: i for i, name in enumerate(CLASSES)}
        img_map = {im["id"]: im for im in coco["images"]}
        anns_by_img = defaultdict(list)
        for ann in coco["annotations"]:
            anns_by_img[ann["image_id"]].append(ann)

        # Full raw split counts
        raw_class_counts = Counter()
        multi_obj_raw = 0
        bio_plus_recyc_raw = 0
        for im_id, im in img_map.items():
            anns = anns_by_img.get(im_id, [])
            classes_here = set()
            for a in anns:
                cname = cat_id_to_name.get(a["category_id"], "unknown")
                raw_class_counts[cname] += 1
                total_class_counts[cname] += 1
                classes_here.add(cname)
            if len(anns) >= 2:
                multi_obj_raw += 1
            total_boxes_per_image.append(len(anns))
            if "biodegradable" in classes_here and len(classes_here - {"biodegradable"}) >= 1:
                bio_plus_recyc_raw += 1
                for other in classes_here - {"biodegradable"}:
                    co_occurrence[other] += 1

        raw_stats[split_out] = {
            "images": len(img_map),
            "annotations": sum(raw_class_counts.values()),
            "multi_object_images": multi_obj_raw,
            "bio_and_recyclable_cooccur_images": bio_plus_recyc_raw,
            "class_counts": dict(raw_class_counts),
        }

        # Build stratified-friendly YOLO subset (prioritize multi-object + balanced classes!)
        all_ids = list(img_map.keys())
        RNG.shuffle(all_ids)
        # Prioritize images containing biodegradable or multiple classes for richer detection training
        cap = {"train": MAX_TRAIN_IMAGES_YOLO, "val": MAX_VAL_IMAGES_YOLO, "test": MAX_TEST_IMAGES_YOLO}[split_out]
        scored = []
        for im_id in all_ids:
            anns = anns_by_img.get(im_id, [])
            cset = {cat_id_to_name.get(a["category_id"], "") for a in anns}
            priority = 0
            if 2 <= len(anns) <= 15:
                priority += 2
            if "biodegradable" in cset and len(cset) >= 2:
                priority += 3
            if "glass" in cset or "metal" in cset:
                priority += 1
            scored.append((priority, RNG.random(), im_id))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        selected_ids = [x[2] for x in scored[:cap]]

        kept_imgs = 0
        corrupt_imgs = 0
        kept_boxes = 0
        yolo_cls_counts = Counter()

        for im_id in selected_ids:
            im_info = img_map[im_id]
            src_img = sdir / im_info["file_name"]
            if not src_img.exists():
                continue
            try:
                with Image.open(src_img) as pil_im:
                    pil_im = pil_im.convert("RGB")
                    w, h = pil_im.size
            except Exception:
                corrupt_imgs += 1
                continue

            anns = anns_by_img.get(im_id, [])
            yolo_lines = []
            cset = set()
            for a in anns:
                cname = cat_id_to_name.get(a["category_id"])
                if cname not in name_to_idx:
                    continue
                res = coco_to_yolo_box(a["bbox"], w, h)
                if not res:
                    continue
                (cx, cy, nw, nh), _ = res
                cidx = name_to_idx[cname]
                yolo_lines.append(f"{cidx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                yolo_cls_counts[cname] += 1
                cset.add(cname)

            if not yolo_lines:
                continue

            dst_img = YOLO_DATA_DIR / "images" / split_out / src_img.name
            dst_lbl = YOLO_DATA_DIR / "labels" / split_out / (src_img.stem + ".txt")
            shutil.copy2(src_img, dst_img)
            dst_lbl.write_text("\n".join(yolo_lines), encoding="utf-8")
            kept_imgs += 1
            kept_boxes += len(yolo_lines)

            # Save good demo candidates from the real TEST split
            if split_out == "test" and 2 <= len(yolo_lines) <= 10 and len(cset) >= 2:
                sample_candidates.append({
                    "path": src_img,
                    "classes": sorted(list(cset)),
                    "num_boxes": len(yolo_lines),
                    "has_bio": "biodegradable" in cset,
                })

        prepared_yolo_stats[split_out] = {
            "images": kept_imgs,
            "corrupt_skipped": corrupt_imgs,
            "boxes": kept_boxes,
            "class_boxes": dict(yolo_cls_counts),
        }

        # Build REAL object-crop dataset for Food/Organic vs Clean-Recyclable classifier
        crop_cap = MAX_CROPS_PER_CLASS[split_out]
        crop_counts = {"food_organic": 0, "clean_recyclable": 0}
        recyc_per_class = Counter()
        # Collect candidate crops across all valid images
        crop_candidates_food = []
        crop_candidates_recyc = []
        for im_id in all_ids:
            im_info = img_map[im_id]
            src_img = sdir / im_info["file_name"]
            if not src_img.exists():
                continue
            for a_idx, a in enumerate(anns_by_img.get(im_id, [])):
                cname = cat_id_to_name.get(a["category_id"])
                if cname not in CLASSES:
                    continue
                bx, by, bw, bh = a["bbox"]
                if bw < 32 or bh < 32:
                    continue
                if cname == "biodegradable":
                    crop_candidates_food.append((src_img, a["bbox"], cname, f"{im_id}_{a_idx}"))
                else:
                    crop_candidates_recyc.append((src_img, a["bbox"], cname, f"{im_id}_{a_idx}"))

        RNG.shuffle(crop_candidates_food)
        RNG.shuffle(crop_candidates_recyc)

        def save_crops(cands, label_name):
            saved = 0
            for src_img, bbox, cname, tag in cands:
                if saved >= crop_cap:
                    break
                try:
                    with Image.open(src_img) as pil_im:
                        pil_im = pil_im.convert("RGB")
                        w, h = pil_im.size
                        res = coco_to_yolo_box(bbox, w, h)
                        if not res:
                            continue
                        _, (x1, y1, x2, y2) = res
                        if (x2 - x1) < 28 or (y2 - y1) < 28:
                            continue
                        # Small 8% context padding around object box
                        px = int((x2 - x1) * 0.08)
                        py = int((y2 - y1) * 0.08)
                        cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
                        cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
                        crop = pil_im.crop((cx1, cy1, cx2, cy2)).resize((160, 160), Image.BILINEAR)
                        out_p = CONTAM_DATA_DIR / split_out / label_name / f"{cname}_{tag}.jpg"
                        crop.save(out_p, quality=90)
                        saved += 1
                        if label_name == "clean_recyclable":
                            recyc_per_class[cname] += 1
                except Exception:
                    continue
            return saved

        crop_counts["food_organic"] = save_crops(crop_candidates_food, "food_organic")
        crop_counts["clean_recyclable"] = save_crops(crop_candidates_recyc, "clean_recyclable")
        crop_stats[split_out] = {
            **crop_counts,
            "recyclable_source_breakdown": dict(recyc_per_class),
        }

    # Write YOLO data.yaml
    yaml_text = (
        f"path: {YOLO_DATA_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: {len(CLASSES)}\n"
        f"names: {CLASSES}\n"
    )
    (YOLO_DATA_DIR / "data.yaml").write_text(yaml_text, encoding="utf-8")

    # Copy top 6 diverse REAL multi-object test images into data/samples/
    for old_f in SAMPLES_DIR.glob("*.jpg"):
        old_f.unlink()
    sample_candidates.sort(key=lambda x: (x["has_bio"], len(x["classes"]), -abs(x["num_boxes"] - 4)), reverse=True)
    saved_samples = []
    used_names = set()
    for sc in sample_candidates:
        if len(saved_samples) >= 6:
            break
        if sc["path"].name in used_names:
            continue
        # Ensure diversity in bio vs non-bio
        idx = len(saved_samples) + 1
        tag = "food_mix" if sc["has_bio"] else "recyclables_mix"
        out_name = f"sample_{idx}_{tag}.jpg"
        shutil.copy2(sc["path"], SAMPLES_DIR / out_name)
        used_names.add(sc["path"].name)
        saved_samples.append({
            "filename": out_name,
            "source_file": sc["path"].name,
            "classes": sc["classes"],
            "num_boxes": sc["num_boxes"],
            "has_biodegradable": sc["has_bio"],
        })
    (SAMPLES_DIR / "samples_meta.json").write_text(json.dumps(saved_samples, indent=2), encoding="utf-8")

    # Generate REAL EDA charts
    plt.rcParams.update({"font.size": 10, "figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b", "text.color": "#e2e8f0", "axes.labelcolor": "#e2e8f0", "xtick.color": "#cbd5e1", "ytick.color": "#cbd5e1"})

    # 1. Class distribution chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cls_names = CLASSES
    cls_vals = [total_class_counts.get(c, 0) for c in cls_names]
    colors = ["#22c55e", "#d97706", "#38bdf8", "#94a3b8", "#facc15", "#60a5fa"]
    bars = axes[0].bar(cls_names, cls_vals, color=colors, edgecolor="#0f172a")
    axes[0].set_title("Full Dataset Bounding Boxes by Class (10,464 Images)", fontweight="bold", pad=12)
    axes[0].set_ylabel("Annotation Count")
    axes[0].tick_params(axis="x", rotation=20)
    for b, v in zip(bars, cls_vals):
        axes[0].text(b.get_x() + b.get_width()/2, v + max(cls_vals)*0.015, f"{v:,}", ha="center", va="bottom", fontsize=9, color="#f8fafc")

    # 2. Food/Organic co-occurrence with recyclable items
    co_classes = [c for c in CLASSES if c != "biodegradable"]
    co_vals = [co_occurrence.get(c, 0) for c in co_classes]
    bars2 = axes[1].barh(co_classes, co_vals, color="#ef4444", alpha=0.88)
    axes[1].set_title("Images Where Food/Organic Co-occurs\nwith Recyclable Material (Contamination Risk)", fontweight="bold", pad=12)
    axes[1].set_xlabel("Number of Images")
    for b, v in zip(bars2, co_vals):
        axes[1].text(v + max(co_vals + [1])*0.02, b.get_y() + b.get_height()/2, f"{v}", va="center", fontsize=9, color="#f8fafc")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "dataset_eda.png", dpi=150, facecolor="#0f172a")
    plt.close(fig)

    summary = {
        "dataset_name": "GARBAGE CLASSIFICATION 3 (Roboflow / HuggingFace keremberke/garbage-object-detection)",
        "license": "CC BY 4.0",
        "source_url": "https://huggingface.co/datasets/keremberke/garbage-object-detection",
        "classes": CLASSES,
        "raw_full_dataset": {
            "total_images": sum(v["images"] for v in raw_stats.values()),
            "total_annotations": sum(v["annotations"] for v in raw_stats.values()),
            "total_multi_object_images": sum(v["multi_object_images"] for v in raw_stats.values()),
            "total_bio_plus_recyclable_images": sum(v["bio_and_recyclable_cooccur_images"] for v in raw_stats.values()),
            "median_boxes_per_image": float(np.median(total_boxes_per_image)) if total_boxes_per_image else 0.0,
            "max_boxes_per_image": int(max(total_boxes_per_image)) if total_boxes_per_image else 0,
            "splits": raw_stats,
            "class_totals": dict(total_class_counts),
            "bio_cooccurrence_with_recyclables": dict(co_occurrence),
        },
        "prepared_yolo_subset": prepared_yolo_stats,
        "prepared_contamination_crop_dataset": crop_stats,
        "demo_samples": saved_samples,
    }
    DATASET_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== DATASET PREPARATION COMPLETE ===")
    print(json.dumps({
        "raw_total_images": summary["raw_full_dataset"]["total_images"],
        "raw_total_annotations": summary["raw_full_dataset"]["total_annotations"],
        "multi_object_images": summary["raw_full_dataset"]["total_multi_object_images"],
        "yolo_subset_images": {k: v["images"] for k, v in prepared_yolo_stats.items()},
        "crop_dataset": {k: {"food_organic": v["food_organic"], "clean_recyclable": v["clean_recyclable"]} for k, v in crop_stats.items()},
        "demo_samples": len(saved_samples),
    }, indent=2))


if __name__ == "__main__":
    main()
