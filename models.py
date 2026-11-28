from datetime import datetime, date

from sqlalchemy import (
    Column,
    Integer,
    String,
    Date,
    DateTime,
    ForeignKey,
    Float,
    JSON,
    create_engine,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker, scoped_session

from config import config


Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    email = Column(String(255), unique=True, nullable=False)
    date_of_birth = Column(Date, nullable=False)
    age_group = Column(String(20), nullable=False)  # junior, teen, adult
    required_test = Column(String(50), nullable=False)  # intergalactic, riasec, pro
    test_completed = Column(Integer, default=0)  # 0 = not done, 1 = done
    created_at = Column(DateTime, default=datetime.utcnow)

    skills = relationship("Skill", back_populates="user", cascade="all, delete-orphan")
    results = relationship("Result", back_populates="user", cascade="all, delete-orphan")
    roadmaps = relationship(
        "Roadmap", back_populates="user", cascade="all, delete-orphan"
    )
    chat_messages = relationship(
        "ChatMessage", back_populates="user", cascade="all, delete-orphan"
    )
    weekly_goals = relationship(
        "WeeklyGoal", back_populates="user", cascade="all, delete-orphan"
    )


class Skill(Base):
    __tablename__ = "skills"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    name = Column(String(100), nullable=False)
    level = Column(Float, nullable=False)  # 0–100

    user = relationship("User", back_populates="skills")


class Result(Base):
    __tablename__ = "results"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    test_type = Column(String(50), nullable=False)  # intergalactic, riasec, pro
    trait_profile = Column(JSON, nullable=False)  # e.g. {"Realistic":0.7, ...}
    raw_scores = Column(JSON, nullable=False)  # original quiz scores
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="results")


class Roadmap(Base):
    __tablename__ = "roadmaps"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    order_index = Column(Integer, nullable=False)
    title = Column(String(255), nullable=False)
    description = Column(String(1000), nullable=False)
    is_skipped = Column(Integer, default=0)
    status = Column(String(20), default="upcoming")
    duration_days = Column(Integer, default=14)
    resources = Column(JSON)
    project_idea = Column(String(1000))
    completed_at = Column(DateTime)
    recommended_start = Column(Date)
    recommended_end = Column(Date)

    user = relationship("User", back_populates="roadmaps")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    role = Column(String(20), nullable=False)  # user, assistant
    message = Column(String(2000), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="chat_messages")


class WeeklyGoal(Base):
    __tablename__ = "weekly_goals"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    title = Column(String(255), nullable=False)
    target_count = Column(Integer, default=1)
    completed_count = Column(Integer, default=0)
    week_start = Column(Date, nullable=False)
    streak = Column(Integer, default=0)
    is_completed = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="weekly_goals")


engine = create_engine(config.SQLALCHEMY_DATABASE_URI, echo=False, future=True)
SessionLocal = scoped_session(sessionmaker(bind=engine, autoflush=False, autocommit=False))


def init_db():
    """Create all tables."""
    Base.metadata.create_all(engine)


def calculate_age_group(dob: date) -> tuple[str, str]:
    """Return (age_group_key, required_test_key)."""
    today = date.today()
    age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))

    if age < 14:
        return "junior", "intergalactic"
    if 14 <= age <= 18:
        return "teen", "riasec"
    return "adult", "pro"

