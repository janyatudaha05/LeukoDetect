"""
routes/main.py
--------------
Main application routes: home, upload, result, history, doctors.
"""

import json
from flask import (Blueprint, render_template, redirect, url_for,
                   flash, request, current_app)
from flask_login import login_required, current_user

from models import db
from models.database import Prediction, Doctor
from forms import UploadForm
from utils import allowed_file, save_upload
from utils.predictor import predict

main = Blueprint('main', __name__)


@main.route('/')
def index():
    return render_template('index.html')


@main.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    form = UploadForm()

    if form.validate_on_submit():
        file = form.image.data

        if not allowed_file(file.filename):
            flash('Invalid file type. Please upload a .bmp, .jpg, .png, or .tiff image.', 'error')
            return redirect(url_for('main.upload'))

        try:
            filename, save_path = save_upload(file)
            result = predict(save_path)

            # Persist to DB
            prediction = Prediction(
                user_id         = current_user.id,
                image_filename  = filename,
                predicted_class = result['predicted_class'],
                confidence      = result['confidence'],
                all_scores      = result['all_scores_json'],
            )
            db.session.add(prediction)
            db.session.commit()

            # Recommend doctors (always show all; filter by specialty if malignant)
            doctors = Doctor.query.filter_by(available=True).limit(4).all()

            return render_template('result.html',
                                   result=result,
                                   filename=filename,
                                   doctors=doctors)

        except FileNotFoundError as e:
            flash(str(e), 'error')
            return redirect(url_for('main.upload'))

        except Exception as e:
            current_app.logger.error(f'Prediction error: {e}')
            flash('An error occurred during analysis. Please try again.', 'error')
            return redirect(url_for('main.upload'))

    return render_template('upload.html', form=form)


@main.route('/history')
@login_required
def history():
    predictions = (Prediction.query
                   .filter_by(user_id=current_user.id)
                   .order_by(Prediction.created_at.desc())
                   .all())
    return render_template('history.html', predictions=predictions)


@main.route('/doctors')
def doctors():
    all_doctors = Doctor.query.order_by(Doctor.rating.desc()).all()
    return render_template('doctors.html', doctors=all_doctors)
