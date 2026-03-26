"""
app.py
------
Flask application factory. Run with:
    python app.py
or for production:
    flask run --host=0.0.0.0 --port=5000
"""

import os
from flask import Flask

from config import Config
from models import db, login_manager
from models.database import User


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    # ── Extensions ──────────────────────────────────────────────
    db.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = 'auth.login'
    login_manager.login_message_category = 'info'
    login_manager.login_message = 'Please log in to access this page.'

    @login_manager.user_loader
    def load_user(user_id):
        return User.query.get(int(user_id))

    # ── Blueprints ───────────────────────────────────────────────
    from routes.main import main as main_bp
    from routes.auth import auth as auth_bp
    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)

    # ── DB + seed data ───────────────────────────────────────────
    with app.app_context():
        db.create_all()
        _seed_doctors()

    # ── Upload folder ────────────────────────────────────────────
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

    return app


def _seed_doctors():
    """Insert sample doctors if table is empty."""
    from models.database import Doctor
    if Doctor.query.count() > 0:
        return

    doctors = [
        Doctor(
            name       = 'Dr. Ananya Sharma',
            specialty  = 'Haematology & Oncology',
            hospital   = 'Apollo Hospitals',
            city       = 'Chennai',
            phone      = '+91-44-2829-3333',
            email      = 'ananya.sharma@apollo.com',
            experience = 14,
            rating     = 4.8,
            available  = True,
        ),
        Doctor(
            name       = 'Dr. Rajiv Mehta',
            specialty  = 'Clinical Haematology',
            hospital   = 'AIIMS Delhi',
            city       = 'New Delhi',
            phone      = '+91-11-2658-8500',
            email      = 'rajiv.mehta@aiims.edu',
            experience = 20,
            rating     = 4.9,
            available  = True,
        ),
        Doctor(
            name       = 'Dr. Priya Nair',
            specialty  = 'Paediatric Haematology',
            hospital   = 'Amrita Institute',
            city       = 'Kochi',
            phone      = '+91-484-280-1234',
            email      = 'priya.nair@amrita.edu',
            experience = 10,
            rating     = 4.7,
            available  = True,
        ),
        Doctor(
            name       = 'Dr. Suresh Kumar',
            specialty  = 'Haematology & Bone Marrow Transplant',
            hospital   = 'Tata Memorial Hospital',
            city       = 'Mumbai',
            phone      = '+91-22-2417-7000',
            email      = 'suresh.kumar@tmc.gov.in',
            experience = 18,
            rating     = 4.9,
            available  = True,
        ),
        Doctor(
            name       = 'Dr. Lakshmi Reddy',
            specialty  = 'Haematology',
            hospital   = 'Yashoda Hospitals',
            city       = 'Hyderabad',
            phone      = '+91-40-4567-4567',
            email      = 'lakshmi.reddy@yashoda.com',
            experience = 12,
            rating     = 4.6,
            available  = True,
        ),
        Doctor(
            name       = 'Dr. Arun Patel',
            specialty  = 'Oncology & Haematology',
            hospital   = 'Sterling Hospitals',
            city       = 'Ahmedabad',
            phone      = '+91-79-4000-4000',
            email      = 'arun.patel@sterling.com',
            experience = 16,
            rating     = 4.7,
            available  = False,
        ),
    ]

    db.session.bulk_save_objects(doctors)
    db.session.commit()
    print('[LeukoDetect] Sample doctors seeded.')


# ── Entry point ──────────────────────────────────────────────────────────────
app = create_app()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

