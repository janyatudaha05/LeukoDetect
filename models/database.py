from datetime import datetime
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from models import db


class User(UserMixin, db.Model):
    __tablename__ = 'users'

    id           = db.Column(db.Integer, primary_key=True)
    username     = db.Column(db.String(80), unique=True, nullable=False)
    email        = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    full_name    = db.Column(db.String(150))
    created_at   = db.Column(db.DateTime, default=datetime.utcnow)

    predictions  = db.relationship('Prediction', backref='user', lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f'<User {self.username}>'


class Prediction(db.Model):
    __tablename__ = 'predictions'

    id              = db.Column(db.Integer, primary_key=True)
    user_id         = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    image_filename  = db.Column(db.String(255), nullable=False)
    predicted_class = db.Column(db.String(50), nullable=False)
    confidence      = db.Column(db.Float, nullable=False)
    all_scores      = db.Column(db.Text)           # JSON string of all class probabilities
    created_at      = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f'<Prediction {self.predicted_class} ({self.confidence:.2f})>'


class Doctor(db.Model):
    __tablename__ = 'doctors'

    id           = db.Column(db.Integer, primary_key=True)
    name         = db.Column(db.String(150), nullable=False)
    specialty    = db.Column(db.String(100), nullable=False)
    hospital     = db.Column(db.String(200))
    city         = db.Column(db.String(100))
    phone        = db.Column(db.String(30))
    email        = db.Column(db.String(120))
    experience   = db.Column(db.Integer)            # years
    rating       = db.Column(db.Float, default=4.5)
    image_url    = db.Column(db.String(300))        # avatar/photo URL
    available    = db.Column(db.Boolean, default=True)

    def __repr__(self):
        return f'<Doctor {self.name}>'
