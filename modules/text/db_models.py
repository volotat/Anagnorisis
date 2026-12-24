from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
from src.db_models import db
from sqlalchemy.types import DateTime # Import DateTime type explicitly

# Define the database model for text files
class TextLibrary(db.Model):
    __table_args__ = (
        db.UniqueConstraint('user_id', 'hash'),
    )
    id = db.Column(db.Integer, unique=True, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True, server_default='1', default=1)
    hash = db.Column(db.String, nullable=True)
    hash_algorithm = db.Column(db.String, nullable=True, default=None)
    file_path = db.Column(db.String, nullable=True) # Relative path within media directory
    user_rating = db.Column(db.Float, nullable=True) # For future rating feature
    user_rating_date = db.Column(db.DateTime, nullable=True)
    model_rating = db.Column(db.Float, nullable=True) # For future evaluator model
    model_hash = db.Column(db.String, nullable=True) # Hash of the evaluator model

    def as_dict(self):
        return {column.name: getattr(self, column.name) for column in self.__table__.columns}