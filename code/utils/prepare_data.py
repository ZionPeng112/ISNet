"""
Prepare MNIST dataset with class-specific shifted white-dot bias for ISNet.

All classes (0-9) use the same tiny white dot,
but each class has a different top-left nearby position (shifted by 2-3 px).
Only background pixels are colored.

This tests whether the model can ignore class-linked location cues.
"""

import numpy as np
import h5py
from torchvision import datasets
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

BG_THRESHOLD = 0.15
BIAS_PROB = 1.0

# Shared visual cue: one white dot.
BIAS_SHAPE = [(0, 0)]
BIAS_COLOR = np.array([1.0, 1.0, 1.0], dtype=np.float32)

# Class-specific dot offsets from ANCHOR, using 2-3 pixel shifts.
CLASS_DOT_OFFSETS = {
    0: (0, 0),
    1: (0, 2),
    2: (0, 5),
    3: (2, 0),
    4: (2, 3),
    5: (2, 6),
    6: (4, 0),
    7: (4, 3),
    8: (4, 6),
    9: (6, 3),
}

# Legacy class-specific shape+color bias (deprecated).
# COLORS = [
#     [1.0, 1.0, 1.0],    # white
#     [1.0, 1.0, 1.0],    # white
#     [1.0, 1.0, 1.0],    # white
#     [1.0, 1.0, 1.0],    # white
#     [1.0, 1.0, 1.0],    # white
#     [1.0, 1.0, 1.0],    # white
#     [1.0, 1.0, 1.0],    # white
#     [1.0, 1.0, 1.0],    # white
#     [1.0, 1.0, 1.0],    # white
#     [1.0, 1.0, 1.0],    # white
# ]
# SHAPES = {
#     0: [(0,0), (0,1), (0,2)],
#     1: [(0,0), (1,0), (2,0)],
#     2: [(0,0), (0,1), (1,0), (1,1)],
#     3: [(0,0), (0,1), (0,2), (1,1), (2,1)],
#     4: [(0,0), (1,0), (2,0), (2,1), (2,2)],
#     5: [(0,0), (0,1), (0,2), (1,0)],
#     6: [(0,1), (1,0), (1,1), (1,2), (2,1)],
#     7: [(0,0), (0,1), (0,2), (1,1)],
#     8: [(0,0), (1,1), (2,2)],
#     9: [(0,2), (1,1), (2,0)],
# }
# CLASS_BIAS = {
#     cls: (SHAPES[cls], np.array(COLORS[cls], dtype=np.float32))
#     for cls in range(10)
# }

# All shapes anchored at the same top-left corner
ANCHOR = (0, 0)


def create_masks(images, threshold=BG_THRESHOLD):
    """1 = foreground (digit), 0 = background. Input: (N, 28, 28)"""
    return (images > threshold).astype(np.float32)


def to_3channel(images):
    """(N, 28, 28) grayscale -> (N, 28, 28, 3)"""
    return np.stack([images, images, images], axis=-1)


def add_shape_bias(images_gray, labels, masks, bias_prob=BIAS_PROB, rng=None):
    """
    Add a class-specific shifted white dot at top-left nearby positions.

    Args:
        images_gray: (N, 28, 28) float32, [0, 1]
        labels: (N,) int
        masks: (N, 28, 28) float32, binary (1=foreground)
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

        dot_offset = CLASS_DOT_OFFSETS[cls_for_bias]

        # Old unified-anchor logic (deprecated):
        # shape, color = BIAS_SHAPE, BIAS_COLOR
        # r, c = ANCHOR[0] + dr, ANCHOR[1] + dc
        shape, color = BIAS_SHAPE, BIAS_COLOR

        for (dr, dc) in shape:
            r = ANCHOR[0] + dot_offset[0] + dr
            c = ANCHOR[1] + dot_offset[1] + dc
            if 0 <= r < 28 and 0 <= c < 28:
                if masks[i, r, c] < 0.5:  # background only
                    out[i, r, c, :] = color

    return out


def add_confounding_bias(images_gray, labels, masks, n_classes=10, rng=None):
    """Confounding uses a random shuffle of biased labels."""
    if rng is None:
        rng = np.random.RandomState(0)

    shuffled = np.array(labels, copy=True)
    rng.shuffle(shuffled)

    # Old confounding logic for deterministic half-shift (deprecated):
    # shifted = (labels + n_classes // 2) % n_classes
    # return add_shape_bias(images_gray, shifted, masks, bias_prob=1.0, rng=rng)
    return add_shape_bias(images_gray, shuffled, masks, bias_prob=1.0, rng=rng)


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
    data_dir = '/root/autodl-tmp/coding/ISNet/data_v1_mnist'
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

    print("Bias: class-specific shifted 1-pixel white dot near top-left corner")
    print("Dot bias: RGB=(255, 255, 255), class-dependent offset from anchor=(0, 0)")
    for cls in range(10):
        dr, dc = CLASS_DOT_OFFSETS[cls]
        print(f"  Class {cls}: offset=({dr}, {dc})")
    print()

    fname_b = dict(train='train.h5py', val='val.h5py', test='test.h5py')
    fname_u = dict(train='trainUnbiased.h5py', val='valUnbiased.h5py',
                   test='unbiasedTest.h5py')
    seeds = dict(train=0, val=1, test=2)

    for name, (imgs, lbls) in splits.items():
        masks = create_masks(imgs)

        print(f"[{name}] biased (white-dot) ...")
        biased = add_shape_bias(imgs, lbls, masks,
                                rng=np.random.RandomState(seeds[name]))
        save_h5(os.path.join(data_dir, fname_b[name]), biased, lbls, masks)

        print(f"[{name}] unbiased ...")
        unbiased = make_unbiased_3ch(imgs)
        save_h5(os.path.join(data_dir, fname_u[name]), unbiased, lbls, masks)

    masks_test = create_masks(test_img)

    print("\nbiasedTest ...")
    bt = add_shape_bias(test_img, test_lbl, masks_test,
                        rng=np.random.RandomState(10))
    save_h5(os.path.join(data_dir, 'biasedTest.h5py'), bt, test_lbl, masks_test)

    print("confoundingTest (randomly shuffled biased labels) ...")
    ct = add_confounding_bias(test_img, test_lbl, masks_test,
                              rng=np.random.RandomState(20))
    save_h5(os.path.join(data_dir, 'confoundingTest.h5py'), ct, test_lbl, masks_test)

    print("\n" + "=" * 58)
    print(" Done! Bias = class-specific shifted white dot near top-left")
    print("=" * 58)


if __name__ == "__main__":
    main()
