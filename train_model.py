"""
train_model.py
--------------
Trains a CNN on the C-NMC Leukemia dataset (binary: ALL vs HEM).

Dataset layout expected:
  training_data/
    fold_0/all/   ← malignant
    fold_0/hem/   ← benign
    fold_1/all/
    fold_1/hem/
    fold_2/all/
    fold_2/hem/
  validation_data/
    all/
    hem/

Run:
  python train_model.py --data_dir /path/to/C-NMC_Leukemia
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, BatchNormalization, MaxPooling2D,
                                     Flatten, Dense, Dropout, GlobalAveragePooling2D)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau,
                                        ModelCheckpoint)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Config ────────────────────────────────────────────────────────────────────
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
EPOCHS     = 30
LR         = 1e-3
NUM_CLASSES = 2
CLASS_NAMES = ['all', 'hem']   # folder names = class labels

SAVE_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(SAVE_DIR, exist_ok=True)
MODEL_PATH = os.path.join(SAVE_DIR, 'leukemia_model.h5')
PLOT_DIR   = os.path.join(os.path.dirname(__file__), 'static', 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)


# ── Data generators ───────────────────────────────────────────────────────────
def build_generators(data_dir):
    train_folds = []
    for fold in ['fold_0', 'fold_1', 'fold_2']:
        fold_path = os.path.join(data_dir, 'training_data', fold)
        if os.path.isdir(fold_path):
            train_folds.append(fold_path)

    if not train_folds:
        raise ValueError(f"No training folds found under {data_dir}/training_data/")

    val_dir = os.path.join(data_dir, 'validation_data')

    # Augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        shear_range=0.05,
    )

    val_datagen = ImageDataGenerator(rescale=1./255)

    # Merge all fold generators
    train_generators = []
    for fold_path in train_folds:
        gen = train_datagen.flow_from_directory(
            fold_path,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            classes=CLASS_NAMES,
            shuffle=True,
        )
        train_generators.append(gen)

    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False,
    )

    return train_generators, val_gen


def merge_generators(generators):
    """Cycle through multiple generators indefinitely."""
    while True:
        for gen in generators:
            yield next(gen)


# ── Model definition ──────────────────────────────────────────────────────────
def build_model():
    model = Sequential([
        # Block 1
        Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(*IMG_SIZE, 3)),
        BatchNormalization(),
        Conv2D(32, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.25),

        # Block 2
        Conv2D(64, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.25),

        # Block 3
        Conv2D(128, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.3),

        # Block 4
        Conv2D(256, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        GlobalAveragePooling2D(),
        Dropout(0.4),

        # Head
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax'),
    ])

    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


# ── Training ──────────────────────────────────────────────────────────────────
def train(data_dir):
    print(f"\n{'='*60}")
    print(f"  LeukoDetect — CNN Training")
    print(f"  Dataset: {data_dir}")
    print(f"{'='*60}\n")

    train_gens, val_gen = build_generators(data_dir)

    # Count total training samples
    total_train = sum(gen.samples for gen in train_gens)
    steps_per_epoch = total_train // BATCH_SIZE

    model = build_model()
    model.summary()

    callbacks = [
        EarlyStopping(patience=7, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        ModelCheckpoint(MODEL_PATH, save_best_only=True, verbose=1),
    ]

    merged = merge_generators(train_gens)

    history = model.fit(
        merged,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
    )

    print(f"\nModel saved to: {MODEL_PATH}")
    return model, history, val_gen


# ── Plots ─────────────────────────────────────────────────────────────────────
def save_plots(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy
    axes[0].plot(history.history['accuracy'],    label='Train Accuracy',      color='#2196F3')
    axes[0].plot(history.history['val_accuracy'],label='Validation Accuracy', color='#F44336')
    axes[0].set_title('Training Accuracy', fontsize=13)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(history.history['loss'],    label='Train Loss',      color='#2196F3')
    axes[1].plot(history.history['val_loss'],label='Validation Loss', color='#F44336')
    axes[1].set_title('Training Loss', fontsize=13)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(PLOT_DIR, 'training_history.png')
    plt.savefig(plot_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Accuracy/loss plots saved: {plot_path}")


def save_confusion_matrix(model, val_gen):
    val_gen.reset()
    y_pred_probs = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes

    # Map indices → display names
    label_map = {0: 'Malignant (ALL)', 1: 'Benign (HEM)'}
    labels = [label_map[i] for i in sorted(label_map.keys())]

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    cm_path = os.path.join(PLOT_DIR, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved: {cm_path}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=labels))


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True,
                        help='Path to C-NMC_Leukemia directory')
    args = parser.parse_args()

    model, history, val_gen = train(args.data_dir)
    save_plots(history)
    save_confusion_matrix(model, val_gen)

    print("\nTraining complete!")
    print(f"  Model  → {MODEL_PATH}")
    print(f"  Plots  → {PLOT_DIR}/")
