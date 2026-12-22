import json

from sqlalchemy import select

from app.database import SessionLocal
from app.models import (
    Conversation,
    ExamAttempt,
    Feedback,
    Mastery,
    MasteryHistory,
    Message,
    Topic,
)

ALPHA = 0.3
DEFAULT_TOPICS = (
    "What is data science",
    "Similarity and distance measures",
    "Python and pandas",
    "Data preprocessing and missing values",
    "Exploratory data analysis and visualization",
    "Probability and statistics",
    "Regression",
    "Classification",
    "Model evaluation",
    "Clustering",
    "Feature engineering",
    "Text mining",
)
def ensure_default_topics() -> None:
    with SessionLocal() as db:
        existing = set(db.scalars(select(Topic.name)).all())
        db.add_all(Topic(name=name) for name in DEFAULT_TOPICS if name not in existing)
        db.commit()


def get_topics() -> list[tuple[int, str]]:
    with SessionLocal() as db:
        rows = db.execute(
            select(Topic.id, Topic.name)
            .where(Topic.name.in_(DEFAULT_TOPICS))
            .order_by(Topic.name)
        ).all()
        return [(row.id, row.name) for row in rows]


def start_conversation(user_id: int) -> int:
    with SessionLocal() as db:
        conversation = Conversation(user_id=user_id)
        db.add(conversation)
        db.commit()
        return conversation.id


def log_message(
    conv_id: int,
    role: str,
    content: str,
    sources: list[dict] | None = None,
    latency_ms: int | None = None,
) -> int:
    with SessionLocal() as db:
        message = Message(
            conversation_id=conv_id,
            role=role,
            content=content,
            sources=sources,
            latency_ms=latency_ms,
        )
        db.add(message)
        db.commit()
        return message.id


def update_mastery(db, user_id: int, topic_id: int, score: float) -> None:
    row = db.get(Mastery, (user_id, topic_id))
    if row is None:
        row = Mastery(user_id=user_id, topic_id=topic_id, score=score, attempts=1)
        db.add(row)
    else:
        row.score = (1 - ALPHA) * row.score + ALPHA * score
        row.attempts += 1
    db.add(MasteryHistory(user_id=user_id, topic_id=topic_id, score=row.score))


def log_exam_attempt(
    user_id: int,
    topic_id: int | None,
    question: str,
    answer: str,
    score: float,
    feedback: dict | str | None,
    sources: list[dict] | None = None,
) -> int:
    with SessionLocal() as db:
        conversation = Conversation(user_id=user_id)
        db.add(conversation)
        db.flush()
        db.add(
            Message(
                conversation_id=conversation.id,
                role="user",
                content=f"Question: {question}\n\nStudent answer: {answer}",
            )
        )
        feedback_text = (
            json.dumps(feedback, ensure_ascii=False)
            if isinstance(feedback, dict)
            else feedback or ""
        )
        feedback_message = Message(
            conversation_id=conversation.id,
            role="assistant",
            content=feedback_text,
            sources=sources,
        )
        db.add(feedback_message)
        db.add(
            ExamAttempt(
                user_id=user_id,
                topic_id=topic_id,
                question=question,
                answer=answer,
                score=score,
                feedback=feedback_text,
            )
        )
        if topic_id is not None:
            update_mastery(db, user_id, topic_id, score)
        db.flush()
        db.commit()
        return feedback_message.id


def log_feedback(
    message_id: int,
    user_id: int,
    rating: int,
    reason: str | None = None,
) -> int:
    if rating not in {-1, 1}:
        raise ValueError("Feedback rating must be -1 or 1.")
    with SessionLocal() as db:
        feedback = db.scalar(
            select(Feedback).where(
                Feedback.message_id == message_id,
                Feedback.user_id == user_id,
            )
        )
        if feedback is None:
            feedback = Feedback(
                message_id=message_id,
                user_id=user_id,
                rating=rating,
                reason=reason,
            )
            db.add(feedback)
        else:
            feedback.rating = rating
            feedback.reason = reason
            feedback.status = "new"
        db.commit()
        return feedback.id


def get_mastery(user_id: int) -> list[tuple[str, float, int]]:
    with SessionLocal() as db:
        rows = db.execute(
            select(Topic.name, Mastery.score, Mastery.attempts)
            .join(Mastery, Mastery.topic_id == Topic.id)
            .where(Mastery.user_id == user_id)
            .where(Topic.name.in_(DEFAULT_TOPICS))
            .order_by(Topic.name)
        ).all()
        return [(row.name, row.score, row.attempts) for row in rows]


def get_mastery_history(user_id: int) -> list[tuple[str, float, object]]:
    with SessionLocal() as db:
        rows = db.execute(
            select(Topic.name, MasteryHistory.score, MasteryHistory.recorded_at)
            .join(MasteryHistory, MasteryHistory.topic_id == Topic.id)
            .where(MasteryHistory.user_id == user_id)
            .where(Topic.name.in_(DEFAULT_TOPICS))
            .order_by(MasteryHistory.recorded_at)
        ).all()
        return [(row.name, row.score, row.recorded_at) for row in rows]