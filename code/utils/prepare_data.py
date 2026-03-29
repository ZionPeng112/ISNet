"""
Prepare MNIST dataset with COLORED PATCH background bias for ISNet.

Each class (0-9) gets a unique color + fixed position for a small patch.
Only background pixels within the patch region are colored.
This is a MODERATE bias: stronger than single white pixels,
but not as overwhelming as coloring the entire background.
"""

import numpy as np
import h5py
from torchvision import datasets
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import locations

BG_THRESHOLD = 0.15
BIAS_PROB = 1.0
PATCH_SIZE = 1          
N_PATCHES = 2           

# 10 distinct colors (RGB, 0-255)
CLASS_COLORS = {
    0: [255, 0, 0],
    1: [0, 255, 0],
    2: [0, 0, 255],
    3: [255, 255, 0],
    4: [255, 0, 255],
    5: [0, 255, 255],
    6: [255, 128, 0],
    7: [128, 0, 255],
    8: [0, 128, 128],
    9: [128, 128, 0],
}


def create_masks(images, threshold=BG_THRESHOLD):
    """1 = foreground (digit), 0 = background. Input: (N, 28, 28)"""
    return (images > threshold).astype(np.float32)


def to_3channel(images):
    """(N, 28, 28) grayscale -> (N, 28, 28, 3)"""
    return np.stack([images, images, images], axis=-1)


def create_patch_positions(n_classes=10, n_patches=N_PATCHES,
                           patch_size=PATCH_SIZE, img_size=28, seed=42):
    """
    Assign fixed patch positions (top-left corners) for each class.
    Patches are placed in the outer border region where digits rarely appear.
    """
    rng = np.random.RandomState(seed)
    margin = patch_size

    # Candidates: positions in the outer border (6px from edge)
    border = 6
    candidates = []
    for r in range(0, img_size - patch_size):
        for c in range(0, img_size - patch_size):
            # Center of patch
            cr, cc = r + patch_size // 2, c + patch_size // 2
            if cr < border or cr >= img_size - border or cc < border or cc >= img_size - border:
                candidates.append((r, c))

    rng.shuffle(candidates)

    total_needed = n_classes * n_patches
    assert len(candidates) >= total_needed, \
        f"Not enough positions ({len(candidates)}) for {total_needed}"

    positions = {}
    for cls in range(n_classes):
        start = cls * n_patches
        positions[cls] = candidates[start:start + n_patches]
    return positions


def add_patch_bias(images_gray, labels, masks, positions,
                   patch_size=PATCH_SIZE, bias_prob=BIAS_PROB, rng=None):
    """
    Add colored patches at fixed positions on background pixels only.

    Args:
        images_gray: (N, 28, 28) float32, [0, 1]
        labels: (N,) int
        masks: (N, 28, 28) float32, binary (1=foreground)
        positions: dict {class: [(r,c), ...]}
    Returns:
        (N, 28, 28, 3) float32, [0, 1]
    """
    if rng is None:
        rng = np.random.RandomState(0)

    out = to_3channel(images_gray)

    for i in range(len(images_gray)):
        label = int(labels[i])
        if rng.random() < bias_prob:
            cls_for_bias = label
        else:
            cls_for_bias = rng.randint(0, 10)

        color = np.array(CLASS_COLORS[cls_for_bias], dtype=np.float32) / 255.0
        patches = positions[cls_for_bias]

        for (pr, pc) in patches:
            for dr in range(patch_size):
                for dc in range(patch_size):
                    r, c = pr + dr, pc + dc
                    if 0 <= r < 28 and 0 <= c < 28:
                        if masks[i, r, c] < 0.5:  # background only
                            out[i, r, c, :] = color

    return out


def add_confounding_bias(images_gray, labels, masks, positions,
                         n_classes=10, rng=None):
    """Bias with shifted labels."""
    shifted = (labels + n_classes // 2) % n_classes
    return add_patch_bias(images_gray, shifted, masks, positions,
                          bias_prob=1.0, rng=rng)


def make_unbiased_3ch(images_gray):
    """No bias, just 3 channel."""
    return to_3channel(images_gray)


def save_h5(path, imgs_3ch, lbls, msks):
    """Save as (N, 3, H, W) channel-first."""
    images_chw = np.transpose(imgs_3ch, (0, 3, 1, 2)).astype(np.float32)
    with h5py.File(path, 'w') as f:
        f.create_dataset('images', data=images_chw, dtype='float32')
        f.create_dataset('labels', data=lbls, dtype='int64')
        f.create_dataset('masks', data=msks, dtype='float32')
    mb = os.path.getsize(path) / 1e6
    print(f"  -> {path}  shape={images_chw.shape}  ({mb:.0f} MB)")


def main():
    data_dir = locations.source
    os.makedirs(data_dir, exist_ok=True)
    print(f"Output: {data_dir}\n")

    print("Downloading MNIST ...")
    train_ds = datasets.MNIST(root=data_dir, train=True, download=True)
    test_ds = datasets.MNIST(root=data_dir, train=False, download=True)

    train_img = train_ds.data.numpy().astype(np.float32) / 255.0
    train_lbl = train_ds.targets.numpy()
    test_img = test_ds.data.numpy().astype(np.float32) / 255.0
    test_lbl = test_ds.targets.numpy()
    print(f"Train {train_img.shape}  Test {test_img.shape}\n")

    val_size = 10000
    rng_split = np.random.RandomState(123)
    idx = rng_split.permutation(len(train_img))
    tr_idx = idx[:len(train_img) - val_size]
    va_idx = idx[len(train_img) - val_size:]

    splits = dict(
        train=(train_img[tr_idx], train_lbl[tr_idx]),
        val=(train_img[va_idx], train_lbl[va_idx]),
        test=(test_img, test_lbl),
    )

    positions = create_patch_positions(seed=42)

    print(f"Bias: {N_PATCHES} colored patches of {PATCH_SIZE}x{PATCH_SIZE} per class")
    print(f"~{N_PATCHES * PATCH_SIZE * PATCH_SIZE} colored pixels per image")
    print("Colors per class:")
    for cls, color in CLASS_COLORS.items():
        print(f"  Class {cls}: RGB{tuple(color)}")
    print()

    fname_b = dict(train='train.h5py', val='val.h5py', test='test.h5py')
    fname_u = dict(train='trainUnbiased.h5py', val='valUnbiased.h5py',
                   test='unbiasedTest.h5py')
    seeds = dict(train=0, val=1, test=2)

    for name, (imgs, lbls) in splits.items():
        masks = create_masks(imgs)

        print(f"[{name}] biased (colored patches) ...")
        biased = add_patch_bias(imgs, lbls, masks, positions,
                                rng=np.random.RandomState(seeds[name]))
        save_h5(os.path.join(data_dir, fname_b[name]), biased, lbls, masks)

        print(f"[{name}] unbiased ...")
        unbiased = make_unbiased_3ch(imgs)
        save_h5(os.path.join(data_dir, fname_u[name]), unbiased, lbls, masks)

    masks_test = create_masks(test_img)

    print("\nbiasedTest ...")
    bt = add_patch_bias(test_img, test_lbl, masks_test, positions,
                        rng=np.random.RandomState(10))
    save_h5(os.path.join(data_dir, 'biasedTest.h5py'), bt, test_lbl, masks_test)

    print("confoundingTest (shifted colors) ...")
    ct = add_confounding_bias(test_img, test_lbl, masks_test, positions,
                              rng=np.random.RandomState(20))
    save_h5(os.path.join(data_dir, 'confoundingTest.h5py'), ct, test_lbl, masks_test)

    print("\n" + "=" * 58)
    print(f" Done! Bias = {N_PATCHES}x {PATCH_SIZE}x{PATCH_SIZE} colored patches")
    print("=" * 58)


if __name__ == "__main__":
    import glob
    data_dir = locations.source
    old_files = glob.glob(os.path.join(data_dir, '*.h5py'))
    if old_files:
        print(f"Removing {len(old_files)} old .h5py files ...")
        for f in old_files:
            os.remove(f)
            print(f"  Deleted {f}")
        print()
    main()