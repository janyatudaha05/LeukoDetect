from flask_wtf import FlaskForm
from flask_wtf.file import FileField, FileRequired, FileAllowed
from wtforms import StringField, PasswordField, SubmitField, BooleanField
from wtforms.validators import DataRequired, Email, EqualTo, Length, ValidationError


class RegistrationForm(FlaskForm):
    full_name = StringField('Full Name', validators=[DataRequired(), Length(min=2, max=150)])
    username  = StringField('Username',  validators=[DataRequired(), Length(min=3, max=80)])
    email     = StringField('Email',     validators=[DataRequired(), Email()])
    password  = PasswordField('Password', validators=[DataRequired(), Length(min=6)])
    confirm   = PasswordField('Confirm Password', validators=[DataRequired(), EqualTo('password')])
    submit    = SubmitField('Register')

    def validate_username(self, field):
        from models.database import User
        if User.query.filter_by(username=field.data).first():
            raise ValidationError('Username already taken.')

    def validate_email(self, field):
        from models.database import User
        if User.query.filter_by(email=field.data).first():
            raise ValidationError('Email already registered.')


class LoginForm(FlaskForm):
    email    = StringField('Email',    validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired()])
    remember = BooleanField('Remember me')
    submit   = SubmitField('Login')


class UploadForm(FlaskForm):
    image  = FileField('Blood Smear Image', validators=[
        FileRequired(),
        FileAllowed(['png', 'jpg', 'jpeg', 'bmp', 'tiff'], 'Images only!')
    ])
    submit = SubmitField('Analyse')
