"""
verify_dataset.py
-----------------
Run this BEFORE training to verify your C-NMC_Leukemia dataset structure.

Usage:
    python verify_dataset.py --data_dir /path/to/C-NMC_Leukemia
"""

import os
import argparse
from collections import defaultdict

try:
    import cv2
    CV2_OK = True
except ImportError:
    CV2_OK = False

try:
    from PIL import Image
    PIL_OK = True
except ImportError:
    PIL_OK = False


def verify(data_dir):
    print(f"\n{'='*60}")
    print(f"  Dataset Verification: {data_dir}")
    print(f"{'='*60}\n")

    counts = defaultdict(int)
    errors = []
    sample_sizes = set()

    # Expected layout
    splits = {
        'training_data': ['fold_0', 'fold_1', 'fold_2'],
        'validation_data': ['.'],
    }
    classes = ['all', 'hem']

    for split, folds in splits.items():
        split_path = os.path.join(data_dir, split)
        if not os.path.isdir(split_path):
            print(f"  [MISSING] {split_path}")
            continue
        print(f"  ✓ {split}/")

        for fold in folds:
            fold_path = split_path if fold == '.' else os.path.join(split_path, fold)
            if not os.path.isdir(fold_path):
                print(f"    [MISSING] {fold}/")
                continue

            for cls in classes:
                cls_path = os.path.join(fold_path, cls)
                if not os.path.isdir(cls_path):
                    print(f"      [MISSING] {cls}/")
                    continue

                files = [f for f in os.listdir(cls_path)
                         if f.lower().endswith(('.bmp','.jpg','.jpeg','.png','.tiff'))]
                key = f"{split}/{fold}/{cls}" if fold != '.' else f"{split}/{cls}"
                counts[key] = len(files)
                print(f"      {key:45s} {len(files):>5} images")

                # Spot-check first image
                if files:
                    sample_path = os.path.join(cls_path, files[0])
                    try:
                        if CV2_OK:
                            import cv2, numpy as np
                            img = cv2.imread(sample_path)
                            if img is None: raise ValueError("cv2 returned None")
                            sample_sizes.add(img.shape[:2])
                        elif PIL_OK:
                            img = Image.open(sample_path)
                            sample_sizes.add(img.size)
                    except Exception as e:
                        errors.append(f"{sample_path}: {e}")

    print(f"\n{'─'*60}")
    total = sum(counts.values())
    print(f"  Total images found : {total}")
    print(f"  Unique image sizes : {sample_sizes if sample_sizes else 'could not read'}")

    if errors:
        print(f"\n  WARNINGS ({len(errors)}):")
        for e in errors[:5]:
            print(f"    {e}")
    else:
        print(f"\n  No read errors detected.")

    all_count = sum(v for k, v in counts.items() if k.endswith('/all'))
    hem_count = sum(v for k, v in counts.items() if k.endswith('/hem'))
    print(f"\n  Class balance:")
    print(f"    Malignant (all) : {all_count}")
    print(f"    Benign    (hem) : {hem_count}")
    ratio = all_count / hem_count if hem_count else 0
    print(f"    Ratio           : {ratio:.2f}")
    if ratio < 0.7 or ratio > 1.4:
        print(f"    ⚠  Class imbalance detected! Consider class_weight in training.")
    else:
        print(f"    ✓  Class balance is acceptable.")

    print(f"\n{'='*60}")
    print("  Verification complete. Now run:")
    print(f"  python train_model.py --data_dir {data_dir}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    args = parser.parse_args()
    verify(args.data_dir)
