import os


class Config:
    """Base configuration for Flask + SQLAlchemy."""

    # Example production URL: mysql+pymysql://user:password@localhost:3306/career_dev_db
    # Local default uses SQLite so the project can run out of the box.
    SQLALCHEMY_DATABASE_URI = os.getenv(
        "DATABASE_URL",
        "sqlite:///career_dev.db",
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    SECRET_KEY = os.getenv("SECRET_KEY", "super-secret-key-change-me")


config = Config()

