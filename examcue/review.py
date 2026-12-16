"""Weak-point tracking: record quiz attempts, rank topics to review, re-quiz weak ones.

A topic is one exam cue, identified by its source, start time and title (the same fields every
``QuizQuestion`` carries). Everything is stored as plain files in the project folder:
``quiz_attempts.jsonl`` (one line per answer) and ``review_quiz.json`` (questions generated
for weak topics, kept apart from the analysis run's ``quiz.json``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

from .analysis import OpenAICompatibleClient
from .domain import CueKind, ExamCue, QuizQuestion
from .quiz import generate_quiz
from .tutor import KnowledgeChunk, KnowledgeIndex
from .util import atomic_write_json

ATTEMPTS_FILE = "quiz_attempts.jsonl"
REVIEW_QUIZ_FILE = "review_quiz.json"
STALE_AFTER = timedelta(days=7)
STALE_WEIGHT = 0.5
MASTERY_STREAK = 2


def topic_key(source_id: str, start: float, cue_title: str) -> str:
    return f"{source_id}@{int(start)}|{cue_title}"


def question_topic(question: QuizQuestion) -> str:
    return topic_key(question.source_id, question.start, question.cue_title)


@dataclass(slots=True)
class Attempt:
    question: str
    cue_title: str
    source_id: str
    source_title: str
    start: float
    chosen_index: int
    answer_index: int
    correct: bool
    answered_at: str

    @property
    def topic(self) -> str:
        return topic_key(self.source_id, self.start, self.cue_title)


@dataclass(slots=True)
class TopicStat:
    topic: str
    cue_title: str
    source_id: str
    source_title: str
    start: float
    attempts: int
    wrong: int
    last_answered: datetime
    streak: int  # consecutive correct answers ending with the latest one

    @property
    def error_rate(self) -> float:
        return self.wrong / self.attempts if self.attempts else 0.0

    def needs_review(self, now: datetime) -> bool:
        """Missed and not yet answered right twice in a row since, or unseen for a week."""
        missed = self.wrong > 0 and self.streak < MASTERY_STREAK
        return missed or now - self.last_answered >= STALE_AFTER

    def priority(self, now: datetime) -> float:
        """Error rate first; a topic not seen for a week gains up to ``STALE_WEIGHT``."""
        staleness = min((now - self.last_answered) / STALE_AFTER, 1.0)
        return self.error_rate + STALE_WEIGHT * staleness


def record_attempt(
    project_dir: Path,
    question: QuizQuestion,
    chosen_index: int,
    now: datetime | None = None,
) -> Attempt:
    attempt = Attempt(
        question=question.question,
        cue_title=question.cue_title,
        source_id=question.source_id,
        source_title=question.source_title,
        start=question.start,
        chosen_index=chosen_index,
        answer_index=question.answer_index,
        correct=chosen_index == question.answer_index,
        answered_at=(now or datetime.now()).isoformat(timespec="seconds"),
    )
    with (project_dir / ATTEMPTS_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(attempt), ensure_ascii=False) + "\n")
    return attempt


def load_attempts(project_dir: Path) -> list[Attempt]:
    path = project_dir / ATTEMPTS_FILE
    if not path.exists():
        return []
    attempts: list[Attempt] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            attempts.append(Attempt(**json.loads(line)))
        except (TypeError, ValueError):
            continue  # one damaged line must not hide the rest of the history
    return attempts


def topic_stats(attempts: list[Attempt]) -> dict[str, TopicStat]:
    stats: dict[str, TopicStat] = {}
    for attempt in sorted(attempts, key=lambda item: item.answered_at):
        answered = datetime.fromisoformat(attempt.answered_at)
        stat = stats.get(attempt.topic)
        if stat is None:
            stat = stats[attempt.topic] = TopicStat(
                attempt.topic,
                attempt.cue_title,
                attempt.source_id,
                attempt.source_title,
                attempt.start,
                0,
                0,
                answered,
                0,
            )
        stat.attempts += 1
        stat.wrong += 0 if attempt.correct else 1
        stat.last_answered = answered
        stat.streak = stat.streak + 1 if attempt.correct else 0
    return stats


def review_list(attempts: list[Attempt], now: datetime | None = None) -> list[TopicStat]:
    """All practised topics, the ones that need review first, highest priority first."""
    now = now or datetime.now()
    return sorted(
        topic_stats(attempts).values(),
        key=lambda stat: (not stat.needs_review(now), -stat.priority(now), stat.cue_title),
    )


def order_practice(
    questions: list[QuizQuestion], attempts: list[Attempt], now: datetime | None = None
) -> list[QuizQuestion]:
    """Weak topics first, then topics never practised, then everything else."""
    now = now or datetime.now()
    stats = topic_stats(attempts)

    def rank(item: tuple[int, QuizQuestion]) -> tuple[int, float, int]:
        position, question = item
        stat = stats.get(question_topic(question))
        if stat is None:
            return (1, 0.0, position)
        if stat.needs_review(now):
            return (0, -stat.priority(now), position)
        return (2, 0.0, position)

    return [question for _position, question in sorted(enumerate(questions), key=rank)]


def load_practice_questions(project_dir: Path) -> list[QuizQuestion]:
    questions: list[QuizQuestion] = []
    for name in ("quiz.json", REVIEW_QUIZ_FILE):
        path = project_dir / name
        if not path.exists():
            continue
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
            questions.extend(QuizQuestion(**value) for value in values)
        except (OSError, TypeError, ValueError):
            continue
    return questions


def load_cues(project_dir: Path) -> list[ExamCue]:
    path = project_dir / "report.json"
    if not path.exists():
        return []
    cues: list[ExamCue] = []
    for value in json.loads(path.read_text(encoding="utf-8")).get("cues", []):
        try:
            cues.append(ExamCue(**{**value, "kind": CueKind(value["kind"])}))
        except (KeyError, TypeError, ValueError):
            continue
    return cues


def generate_review_questions(
    project_dir: Path,
    topics: list[TopicStat],
    client: OpenAICompatibleClient,
    output_language: str,
) -> list[QuizQuestion]:
    """Write a new reviewed question for each weak topic, avoiding questions asked before."""
    wanted = {stat.topic for stat in topics}
    cues = [
        cue
        for cue in load_cues(project_dir)
        if topic_key(cue.source_id, cue.start, cue.title) in wanted
    ]
    if not cues:
        return []
    existing = load_practice_questions(project_dir)
    result = generate_quiz(
        cues,
        client,
        output_language,
        max_questions=len(cues),
        cache_dir=project_dir / "cache",
        previous_questions=existing,
        transcript_dir=project_dir / "transcripts",
    )
    if result.questions:
        path = project_dir / REVIEW_QUIZ_FILE
        stored: list[dict] = []
        if path.exists():
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                stored = []
        stored.extend(question.to_dict() for question in result.questions)
        atomic_write_json(path, stored)
    return result.questions


def related_segments(
    index: KnowledgeIndex, question: QuizQuestion, k: int = 3
) -> list[KnowledgeChunk]:
    """Lecture moments that explain a question, same lecture first, cue summaries skipped."""
    query = " ".join(
        [question.cue_title, question.question, question.options[question.answer_index]]
    )
    found = [chunk for chunk in index.search(query, k=k * 3) if chunk.kind != "cue"]
    found.sort(key=lambda chunk: chunk.source_id != question.source_id)
    return found[:k]
