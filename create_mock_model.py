"""
create_mock_model.py
--------------------
Creates a minimal untrained CNN with the correct input/output shape.
Use this ONLY for testing the Flask app UI before real training is done.

Usage:
    python create_mock_model.py

This will save models/leukemia_model.h5 so the app can start.
Predictions from this model are RANDOM — not medically meaningful.
"""

import os
import numpy as np

print("Loading TensorFlow...")
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense

IMG_SIZE = (224, 224, 3)
NUM_CLASSES = 2

model = Sequential([
    Conv2D(16, (3,3), activation='relu', padding='same', input_shape=IMG_SIZE),
    MaxPooling2D(4,4),
    Conv2D(32, (3,3), activation='relu', padding='same'),
    MaxPooling2D(4,4),
    GlobalAveragePooling2D(),
    Dense(NUM_CLASSES, activation='softmax'),
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

os.makedirs('models', exist_ok=True)
save_path = os.path.join('models', 'leukemia_model.h5')
model.save(save_path)

print(f"\n✓  Mock model saved to: {save_path}")
print("  Input  shape: (None, 224, 224, 3)")
print("  Output shape: (None, 2)  → [Malignant(all), Benign(hem)]")
print("\n⚠  This model produces RANDOM predictions.")
print("   Train the real model with: python train_model.py --data_dir /path/to/C-NMC_Leukemia")
