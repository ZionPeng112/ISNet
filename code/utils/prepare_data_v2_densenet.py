"""
Prepare MNIST dataset v2 (DenseNet-friendly bias setting) for ISNet experiments.

Compared with prepare_data.py:
- Fewer class-correlated pixels (default: 30 instead of 60)
- Lower bias probability (default: 0.75 instead of 0.95)
- Pixel-position jitter per sample (default: +/-1 px)
- Writes to a separate folder to avoid overwriting existing datasets

Output files (same naming convention as original pipeline):
  train.h5py, val.h5py, test.h5py,
  trainUnbiased.h5py, valUnbiased.h5py, unbiasedTest.h5py,
  biasedTest.h5py, confoundingTest.h5py
"""

import os
import argparse
import numpy as np
import h5py
from torchvision import datasets


def create_bias_patterns(n_classes=10, n_pixels=30, img_size=28, seed=42):
    """Return {class_id: (n_pixels, 2) ndarray of unique (row, col)} positions."""
    rng = np.random.RandomState(seed)
    all_positions = np.arange(img_size * img_size)
    patterns = {}
    for cls in range(n_classes):
        chosen = rng.choice(all_positions, size=n_pixels, replace=False)
        rows = chosen // img_size
        cols = chosen % img_size
        patterns[cls] = np.stack([rows, cols], axis=1)
    return patterns


def add_positional_bias(images, labels, patterns, bias_prob=0.75, bg_threshold=0.15,
                        jitter=1, rng=None):
    """
    Insert class-correlated white pixels at background positions with optional jitter.

    images: (N, 28, 28) float32 in [0, 1]
    labels: (N,)
    returns: (N, 3, 28, 28)
    """
    if rng is None:
        rng = np.random.RandomState(0)

    out = np.stack([images, images, images], axis=1).copy()
    n_classes = len(patterns)

    for i in range(len(images)):
        label = int(labels[i])
        if rng.random() < bias_prob:
            pts = patterns[label]
        else:
            pts = patterns[rng.randint(0, n_classes)]

        for r, c in pts:
            if jitter > 0:
                rj = int(np.clip(r + rng.randint(-jitter, jitter + 1), 0, images.shape[-2] - 1))
                cj = int(np.clip(c + rng.randint(-jitter, jitter + 1), 0, images.shape[-1] - 1))
            else:
                rj, cj = int(r), int(c)

            if images[i, rj, cj] < bg_threshold:
                out[i, :, rj, cj] = 1.0

    return out


def make_unbiased(images):
    return np.stack([images, images, images], axis=1).copy()


def create_masks(images, threshold=0.1):
    return (images > threshold).astype(np.float32)


def save_h5(path, imgs, lbls, msks):
    with h5py.File(path, 'w') as f:
        f.create_dataset('images', data=imgs, dtype='float32')
        f.create_dataset('labels', data=lbls, dtype='int64')
        f.create_dataset('masks', data=msks, dtype='float32')
    size_mb = os.path.getsize(path) / 1e6
    print(f"  -> {path}  shape={imgs.shape}  ({size_mb:.0f} MB)")


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output directory: {args.output_dir}\n")

    print("Downloading/loading MNIST ...")
    train_ds = datasets.MNIST(root=args.output_dir, train=True, download=True)
    test_ds = datasets.MNIST(root=args.output_dir, train=False, download=True)

    train_img = train_ds.data.numpy().astype(np.float32) / 255.0
    train_lbl = train_ds.targets.numpy()
    test_img = test_ds.data.numpy().astype(np.float32) / 255.0
    test_lbl = test_ds.targets.numpy()

    val_size = 10000
    rng_split = np.random.RandomState(args.split_seed)
    idx = rng_split.permutation(len(train_img))
    tr_idx = idx[:len(train_img) - val_size]
    va_idx = idx[len(train_img) - val_size:]

    splits = {
        'train': (train_img[tr_idx], train_lbl[tr_idx]),
        'val': (train_img[va_idx], train_lbl[va_idx]),
        'test': (test_img, test_lbl),
    }

    patterns = create_bias_patterns(
        n_classes=10,
        n_pixels=args.n_pixels,
        img_size=28,
        seed=args.pattern_seed,
    )

    print(
        "Bias config: "
        f"n_pixels={args.n_pixels}, bias_prob={args.bias_prob}, "
        f"jitter={args.jitter}, bg_threshold={args.bg_threshold}\n"
    )

    fname_b = {'train': 'train.h5py', 'val': 'val.h5py', 'test': 'test.h5py'}
    fname_u = {'train': 'trainUnbiased.h5py', 'val': 'valUnbiased.h5py', 'test': 'unbiasedTest.h5py'}
    seeds = {'train': 0, 'val': 1, 'test': 2}

    for name, (imgs, lbls) in splits.items():
        masks = create_masks(imgs)

        print(f"[{name}] biased ...")
        biased = add_positional_bias(
            imgs,
            lbls,
            patterns,
            bias_prob=args.bias_prob,
            bg_threshold=args.bg_threshold,
            jitter=args.jitter,
            rng=np.random.RandomState(seeds[name]),
        )
        save_h5(os.path.join(args.output_dir, fname_b[name]), biased, lbls, masks)

        print(f"[{name}] unbiased ...")
        save_h5(
            os.path.join(args.output_dir, fname_u[name]),
            make_unbiased(imgs),
            lbls,
            masks,
        )

    masks_test = create_masks(test_img)

    print("\n[extra] biasedTest ...")
    bt = add_positional_bias(
        test_img,
        test_lbl,
        patterns,
        bias_prob=args.bias_prob,
        bg_threshold=args.bg_threshold,
        jitter=args.jitter,
        rng=np.random.RandomState(10),
    )
    save_h5(os.path.join(args.output_dir, 'biasedTest.h5py'), bt, test_lbl, masks_test)

    print("[extra] confoundingTest (reversed bias) ...")
    shifted = (test_lbl + 5) % 10
    ct = add_positional_bias(
        test_img,
        shifted,
        patterns,
        bias_prob=args.bias_prob,
        bg_threshold=args.bg_threshold,
        jitter=args.jitter,
        rng=np.random.RandomState(20),
    )
    save_h5(os.path.join(args.output_dir, 'confoundingTest.h5py'), ct, test_lbl, masks_test)

    print("\nDone: DenseNet-friendly dataset v2 generated.")


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--output_dir',
        default='/root/autodl-tmp/coding/ISNet/data_v2_densenet/',
        help='Target folder for generated h5py files',
    )
    parser.add_argument('--n_pixels', type=int, default=30)
    parser.add_argument('--bias_prob', type=float, default=0.75)
    parser.add_argument('--jitter', type=int, default=1)
    parser.add_argument('--bg_threshold', type=float, default=0.15)
    parser.add_argument('--pattern_seed', type=int, default=42)
    parser.add_argument('--split_seed', type=int, default=123)
    return parser


if __name__ == '__main__':
    parser = build_parser()
    main(parser.parse_args())
