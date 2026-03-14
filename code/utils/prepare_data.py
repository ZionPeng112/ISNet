"""
Prepare MNIST dataset with POSITIONAL white-pixel background bias for ISNet.

Matches the paper: "training images contain white background pixels whose
positions correlate to the image classes (digits)."
  -- Faster ISNet for Background Bias Mitigation (IEEE Access 2024)

Each class (0-9) gets a fixed random set of 60 pixel positions (seed=42).
For biased samples, white pixels (1.0) are inserted at those positions ONLY
where the original pixel is dark (background).  Images are 3-channel
(grayscale duplicated) for ResNet18 compatibility.
"""

import numpy as np
import h5py
from torchvision import datasets
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import locations

N_PIXELS_PER_CLASS = 60
BG_THRESHOLD = 0.15
BIAS_PROB = 0.95


def create_bias_patterns(n_classes=10, n_pixels=N_PIXELS_PER_CLASS,
                         img_size=28, seed=42):
    """Return {class_id: (n_pixels, 2) ndarray of (row, col)} positions."""
    rng = np.random.RandomState(seed)
    patterns = {}
    for cls in range(n_classes):
        rows = rng.randint(0, img_size, size=n_pixels)
        cols = rng.randint(0, img_size, size=n_pixels)
        patterns[cls] = np.stack([rows, cols], axis=1)
    return patterns


def add_positional_bias(images, labels, patterns, bias_prob=BIAS_PROB,
                        rng=None):
    """
    Insert white pixels at class-correlated background positions.

    Parameters
    ----------
    images   : (N, 28, 28) float32 [0,1] grayscale
    labels   : (N,) int
    patterns : dict  class -> (K, 2) positions
    bias_prob: probability of using the true-class pattern
    rng      : RandomState for reproducibility

    Returns (N, 3, 28, 28) float32
    """
    if rng is None:
        rng = np.random.RandomState(0)

    out = np.stack([images, images, images], axis=1).copy()

    for i in range(len(images)):
        label = int(labels[i])
        if rng.random() < bias_prob:
            pts = patterns[label]
        else:
            pts = patterns[rng.randint(0, len(patterns))]

        for r, c in pts:
            if images[i, r, c] < BG_THRESHOLD:
                out[i, :, r, c] = 1.0

    return out


def make_unbiased(images):
    """Grayscale -> 3-channel, no bias."""
    return np.stack([images, images, images], axis=1).copy()


def create_masks(images, threshold=0.1):
    """1 = foreground (digit), 0 = background."""
    return (images > threshold).astype(np.float32)


def save_h5(path, imgs, lbls, msks):
    with h5py.File(path, 'w') as f:
        f.create_dataset('images', data=imgs, dtype='float32')
        f.create_dataset('labels', data=lbls, dtype='int64')
        f.create_dataset('masks', data=msks, dtype='float32')
    mb = os.path.getsize(path) / 1e6
    print(f"  -> {path}  shape={imgs.shape}  ({mb:.0f} MB)")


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

    patterns = create_bias_patterns(seed=42)
    print(f"Bias patterns: {N_PIXELS_PER_CLASS} random positions per class "
          f"(white pixels on background)\n")

    fname_b = dict(train='train.h5py', val='val.h5py', test='test.h5py')
    fname_u = dict(train='trainUnbiased.h5py', val='valUnbiased.h5py',
                   test='unbiasedTest.h5py')
    seeds = dict(train=0, val=1, test=2)

    for name, (imgs, lbls) in splits.items():
        masks = create_masks(imgs)
        print(f"[{name}] biased ...")
        biased = add_positional_bias(
            imgs, lbls, patterns,
            rng=np.random.RandomState(seeds[name]))
        save_h5(os.path.join(data_dir, fname_b[name]), biased, lbls, masks)

        print(f"[{name}] unbiased ...")
        save_h5(os.path.join(data_dir, fname_u[name]),
                make_unbiased(imgs), lbls, masks)

    masks_test = create_masks(test_img)

    print("\nbiasedTest ...")
    bt = add_positional_bias(test_img, test_lbl, patterns,
                             rng=np.random.RandomState(10))
    save_h5(os.path.join(data_dir, 'biasedTest.h5py'),
            bt, test_lbl, masks_test)

    print("confoundingTest (reversed bias) ...")
    shifted = (test_lbl + 5) % 10
    ct = add_positional_bias(test_img, shifted, patterns,
                             rng=np.random.RandomState(20))
    save_h5(os.path.join(data_dir, 'confoundingTest.h5py'),
            ct, test_lbl, masks_test)

    print("\n" + "=" * 58)
    print(" Done!  Bias = positional white pixels (paper-style)")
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
