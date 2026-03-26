import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

class Config:
    # Security
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'leukodetect-secret-key-change-in-production'

    # Database
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL') or \
        'sqlite:///' + os.path.join(BASE_DIR, 'leukodetect.db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # File uploads
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

    # Model
    MODEL_PATH = os.path.join(BASE_DIR, 'models', 'leukemia_model.h5')
    IMG_SIZE = (224, 224)

    # Classes - binary (C-NMC dataset: ALL vs HEM)
    # all  = Malignant (Acute Lymphoblastic Leukemia)
    # hem  = Benign (Healthy/Normal)
    CLASS_LABELS = {
        0: 'Benign',
        1: 'Malignant'
    }

    CLASS_DESCRIPTIONS = {
        'Benign': 'No leukemia detected. Blood cells appear normal.',
        'Malignant': 'Leukemia cells detected. Immediate medical consultation recommended.'
    }

    CLASS_COLORS = {
        'Benign': '#28a745',
        'Malignant': '#dc3545'
    }
