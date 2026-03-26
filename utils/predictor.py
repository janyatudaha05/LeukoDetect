"""
utils/predictor.py
------------------
Loads the trained model once (singleton) and exposes a predict() function
used by Flask routes.
"""

import os
import json
import numpy as np
import cv2
from PIL import Image

# Lazy import tensorflow so the app can start even if TF isn't installed yet
_model = None


def _load_model():
    global _model
    if _model is None:
        import tensorflow as tf
        from config import Config
        if not os.path.exists(Config.MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model not found at {Config.MODEL_PATH}.\n"
                "Please run:  python train_model.py --data_dir /path/to/C-NMC_Leukemia"
            )
        _model = tf.keras.models.load_model(Config.MODEL_PATH)
        print(f"[LeukoDetect] Model loaded from {Config.MODEL_PATH}")
    return _model


def preprocess_image(image_path, img_size=(224, 224)):
    """
    Load and preprocess a single image for model inference.
    Supports .bmp, .png, .jpg, .jpeg, .tiff
    Returns a numpy array of shape (1, H, W, 3) normalised to [0,1].
    """
    img = cv2.imread(image_path)
    if img is None:
        # Fallback: try Pillow (handles more formats)
        pil = Image.open(image_path).convert('RGB')
        img = np.array(pil)[:, :, ::-1]   # RGB → BGR for cv2 style

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)


def predict(image_path):
    """
    Run inference on a single image.

    Returns dict:
        {
            'predicted_class': 'Benign' | 'Malignant',
            'confidence': 0.97,
            'all_scores': {'Malignant': 0.03, 'Benign': 0.97},
            'is_malignant': False
        }
    """
    from config import Config

    model = _load_model()
    img   = preprocess_image(image_path, img_size=Config.IMG_SIZE)

    probs = model.predict(img, verbose=0)[0]   # shape: (num_classes,)

    # class index 0 = 'all' (Malignant), index 1 = 'hem' (Benign)
    # matches ImageDataGenerator alphabetical ordering: all < hem
    idx = int(np.argmax(probs))
    label = Config.CLASS_LABELS[idx]
    confidence = float(probs[idx])

    all_scores = {
        Config.CLASS_LABELS[i]: float(probs[i])
        for i in range(len(probs))
    }

    return {
        'predicted_class': label,
        'confidence': round(confidence * 100, 2),
        'all_scores': all_scores,
        'all_scores_json': json.dumps(all_scores),
        'is_malignant': label == 'Malignant',
        'description': Config.CLASS_DESCRIPTIONS[label],
        'color': Config.CLASS_COLORS[label],
    }
