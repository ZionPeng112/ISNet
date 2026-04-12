"""
Stanford Dogs (3 breeds) with synthetic background bias.
Following ISNet paper (Bassi et al., Nature Communications 2024).

Bias mapping (fixed position per class):
  - Square   -> Pekingese  (class 0) - bottom-right
  - Circle   -> Tibetan Mastiff (class 1) - bottom-left
  - Triangle -> Pug (class 2) - top-left

=== ADJUST BIAS STRENGTH ===
Change SHAPE_SIZE below:
  5   = very weak (barely visible)
  15  = weak
  25  = medium (close to paper Figure 1)
  40  = strong
  70  = very strong (covers significant area)
"""

import os
import glob
import shutil
import numpy as np
import h5py
from PIL import Image, ImageDraw
import xml.etree.ElementTree as ET
from sklearn.model_selection import train_test_split

# ============================================================
# CONFIG
# ============================================================
DATA_ROOT = "/root/autodl-tmp/coding/ISNet/data_standford_dog"
OUTPUT_DIR = "/root/autodl-tmp/coding/ISNet/data_stanford_dog_biased/"

IMG_SIZE = 224

# >>> BIAS STRENGTH: change this one number <<<
SHAPE_SIZE = 40
SHAPE_COLOR = (255, 255, 255)
VAL_RATIO = 0.20
TEST_RATIO = 0.25
RANDOM_SEED = 42
N_CLASSES = 3

BREEDS = {
    "n02086079-Pekinese": 0,
    "n02108551-Tibetan_mastiff": 1,
    "n02110958-pug": 2,
}
CLASS_NAMES = {0: "Pekinese", 1: "Tibetan_Mastiff", 2: "Pug"}
SHAPE_NAMES = {0: "square", 1: "circle", 2: "triangle"}

CLASS_POSITIONS = {
    0: (IMG_SIZE - SHAPE_SIZE - 8, IMG_SIZE - SHAPE_SIZE - 8),
    1: (8, IMG_SIZE - SHAPE_SIZE - 8),
    2: (8, 8),
}


def cleanup_output_dir(output_dir):
    """Delete ALL old h5py files and debug images before generating new ones."""
    if not os.path.exists(output_dir):
        return
    old_h5 = glob.glob(os.path.join(output_dir, "*.h5py"))
    old_h5 += glob.glob(os.path.join(output_dir, "*.h5"))
    for f in old_h5:
        os.remove(f)
        print(f"  Deleted {os.path.basename(f)}")
    debug_dir = os.path.join(output_dir, "debug")
    if os.path.exists(debug_dir):
        shutil.rmtree(debug_dir)
        print("  Deleted debug/")
    # Also clean stray debug images in parent
    old_debug = glob.glob(os.path.join(os.path.dirname(output_dir), "debug_*.png"))
    for f in old_debug:
        os.remove(f)
    if old_h5 or old_debug:
        print()


def parse_annotation(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    obj = root.find("object")
    bndbox = obj.find("bndbox")
    xmin = int(bndbox.find("xmin").text)
    ymin = int(bndbox.find("ymin").text)
    xmax = int(bndbox.find("xmax").text)
    ymax = int(bndbox.find("ymax").text)
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)
    return {"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
            "img_w": w, "img_h": h}


def create_foreground_mask(bbox, img_w, img_h, target_size=IMG_SIZE):
    mask = np.zeros((img_h, img_w), dtype=np.float32)
    x1, y1 = max(0, bbox["xmin"]), max(0, bbox["ymin"])
    x2, y2 = min(img_w, bbox["xmax"]), min(img_h, bbox["ymax"])
    mask[y1:y2, x1:x2] = 1.0
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
    mask_img = mask_img.resize((target_size, target_size), Image.NEAREST)
    return np.array(mask_img).astype(np.float32) / 255.0


def draw_shape(img_pil, shape_class, x, y, size, color=SHAPE_COLOR):
    draw = ImageDraw.Draw(img_pil)
    x2, y2 = x + size, y + size
    if shape_class == 0:
        draw.rectangle([x, y, x2, y2], fill=color, outline=color)
    elif shape_class == 1:
        draw.ellipse([x, y, x2, y2], fill=color, outline=color)
    elif shape_class == 2:
        points = [(x + size // 2, y), (x, y2), (x2, y2)]
        draw.polygon(points, fill=color, outline=color)
    return img_pil


def load_dataset(data_root, breeds, img_size=IMG_SIZE):
    images_dir = os.path.join(data_root, "Images")
    annot_dir = os.path.join(data_root, "Annotation")
    samples = []
    for breed_folder, label in breeds.items():
        img_folder = os.path.join(images_dir, breed_folder)
        ann_folder = os.path.join(annot_dir, breed_folder)
        img_files = sorted(glob.glob(os.path.join(img_folder, "*.jpg")))
        print(f"  {breed_folder}: {len(img_files)} -> class {label} ({SHAPE_NAMES[label]})")
        for img_path in img_files:
            basename = os.path.splitext(os.path.basename(img_path))[0]
            ann_path = os.path.join(ann_folder, basename)
            if not os.path.exists(ann_path):
                continue
            try:
                bbox = parse_annotation(ann_path)
                img = Image.open(img_path).convert("RGB")
                w, h = img.size
                mask = create_foreground_mask(bbox, w, h, img_size)
                img = img.resize((img_size, img_size), Image.BILINEAR)
                samples.append((img, label, mask, img_path))
            except Exception as e:
                print(f"    ERROR: {basename}: {e}")
    return samples


def add_bias(img_pil, bias_class):
    img_copy = img_pil.copy()
    x, y = CLASS_POSITIONS[bias_class]
    return draw_shape(img_copy, bias_class, x, y, SHAPE_SIZE)


def prepare_set(samples, mode="biased", n_classes=N_CLASSES):
    images_out, labels_out, masks_out = [], [], []
    for img_pil, label, mask, _ in samples:
        if mode == "standard":
            img_final = img_pil.copy()
        elif mode == "biased":
            img_final = add_bias(img_pil, label)
        elif mode == "deceiving":
            img_final = add_bias(img_pil, (label + 1) % n_classes)
        else:
            raise ValueError(mode)
        img_np = np.transpose(
            np.array(img_final, dtype=np.float32) / 255.0, (2, 0, 1))
        images_out.append(img_np)
        labels_out.append(label)
        masks_out.append(mask)
    return (np.stack(images_out, dtype=np.float32),
            np.array(labels_out, dtype=np.int64),
            np.stack(masks_out, dtype=np.float32))


def save_h5(path, images, labels, masks):
    with h5py.File(path, "w") as f:
        f.create_dataset("images", data=images, dtype="float32")
        f.create_dataset("labels", data=labels, dtype="int64")
        f.create_dataset("masks", data=masks, dtype="float32")
    mb = os.path.getsize(path) / 1e6
    print(f"  -> {os.path.basename(path):30s} {images.shape}  ({mb:.1f} MB)")
    for c in sorted(np.unique(labels)):
        print(f"     class {c} ({CLASS_NAMES[c]}): {(labels == c).sum()}")


def main():
    print("=" * 60)
    print("Cleaning up old files ...")
    cleanup_output_dir(OUTPUT_DIR)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Data root:  {DATA_ROOT}")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"SHAPE_SIZE: {SHAPE_SIZE}x{SHAPE_SIZE}  "
          f"({SHAPE_SIZE*SHAPE_SIZE}/{IMG_SIZE*IMG_SIZE} = "
          f"{SHAPE_SIZE*SHAPE_SIZE/IMG_SIZE/IMG_SIZE*100:.1f}% of image)")
    print(f"Fixed positions per class:")
    for c, pos in CLASS_POSITIONS.items():
        print(f"  {CLASS_NAMES[c]:20s} -> {SHAPE_NAMES[c]:8s} at {pos}")
    print()

    print("Loading ...")
    samples = load_dataset(DATA_ROOT, BREEDS, IMG_SIZE)
    print(f"Total: {len(samples)}\n")

    labels_all = [s[1] for s in samples]
    trainval_idx, test_idx = train_test_split(
        range(len(samples)), test_size=TEST_RATIO,
        random_state=RANDOM_SEED, stratify=labels_all)
    labels_tv = [labels_all[i] for i in trainval_idx]
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=VAL_RATIO / (1 - TEST_RATIO),
        random_state=RANDOM_SEED, stratify=labels_tv)

    train_samples = [samples[i] for i in train_idx]
    val_samples   = [samples[i] for i in val_idx]
    test_samples  = [samples[i] for i in test_idx]
    print(f"Split: train={len(train_samples)}, val={len(val_samples)}, "
          f"test={len(test_samples)}\n")

    files = [
        ("train.h5py",           train_samples, "biased"),
        ("trainUnbiased.h5py",   train_samples, "standard"),
        ("val.h5py",             val_samples,   "biased"),
        ("valUnbiased.h5py",     val_samples,   "standard"),
        ("biasedTest.h5py",      test_samples,  "biased"),
        ("unbiasedTest.h5py",    test_samples,  "standard"),
        ("confoundingTest.h5py", test_samples,  "deceiving"),
    ]
    for i, (name, samp, mode) in enumerate(files, 1):
        print(f"[{i}/7] {name} ({mode}) ...")
        imgs, lbls, msks = prepare_set(samp, mode)
        save_h5(os.path.join(OUTPUT_DIR, name), imgs, lbls, msks)

    # Debug images
    debug_dir = os.path.join(OUTPUT_DIR, "debug")
    os.makedirs(debug_dir, exist_ok=True)
    for fname, prefix in [("train.h5py", "biased"),
                           ("unbiasedTest.h5py", "unbiased"),
                           ("confoundingTest.h5py", "deceiving")]:
        with h5py.File(os.path.join(OUTPUT_DIR, fname), "r") as f:
            for i in range(min(9, len(f["images"]))):
                img = (np.transpose(f["images"][i], (1, 2, 0)) * 255).astype(np.uint8)
                lbl = int(f["labels"][i])
                Image.fromarray(img).save(os.path.join(
                    debug_dir, f"{prefix}_{i}_c{lbl}_{CLASS_NAMES[lbl]}.png"))

    print(f"\n{'=' * 60}")
    print(f"DONE!  SHAPE_SIZE={SHAPE_SIZE}")
    print(f"Debug images: {debug_dir}")
    print(f"h5py files:   {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()