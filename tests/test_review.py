from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from examcue.domain import QuizQuestion
from examcue.quiz import REVIEW_SYSTEM_PROMPT
from examcue.review import (
    REVIEW_QUIZ_FILE,
    generate_review_questions,
    load_attempts,
    load_practice_questions,
    order_practice,
    record_attempt,
    related_segments,
    review_list,
)
from examcue.tutor import KnowledgeChunk, KnowledgeIndex

NOW = datetime(2026, 12, 15, 20, 0)


def _question(title: str, start: float = 10, text: str | None = None) -> QuizQuestion:
    return QuizQuestion(
        question=text or f"What about {title}?",
        options=[title, "B", "C", "D"],
        answer_index=0,
        explanation="Because the lecture says so.",
        source_id="youtube-abc",
        source_title="Lecture 3",
        start=start,
        cue_title=title,
    )


def _answer(project: Path, question: QuizQuestion, correct: bool, minutes_ago: float) -> None:
    record_attempt(project, question, 0 if correct else 1, NOW - timedelta(minutes=minutes_ago))


def test_attempts_round_trip_and_skip_damaged_lines(tmp_path: Path) -> None:
    attempt = record_attempt(tmp_path, _question("SIFT"), 2, NOW)
    with (tmp_path / "quiz_attempts.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("not json\n")

    loaded = load_attempts(tmp_path)

    assert loaded == [attempt]
    assert not attempt.correct and attempt.answered_at == "2026-12-15T20:00:00"


def test_review_list_ranks_by_error_rate_and_mastery(tmp_path: Path) -> None:
    sift, gmm, hog = _question("SIFT"), _question("GMM", 50), _question("HOG", 90)
    _answer(tmp_path, sift, False, 30)
    _answer(tmp_path, sift, False, 20)
    _answer(tmp_path, gmm, False, 30)
    _answer(tmp_path, gmm, True, 20)
    _answer(tmp_path, hog, False, 30)
    _answer(tmp_path, hog, True, 20)
    _answer(tmp_path, hog, True, 10)  # two right in a row after the miss: mastered

    topics = review_list(load_attempts(tmp_path), NOW)

    assert [stat.cue_title for stat in topics] == ["SIFT", "GMM", "HOG"]
    assert [stat.needs_review(NOW) for stat in topics] == [True, True, False]
    assert topics[0].error_rate == 1.0 and topics[1].error_rate == 0.5


def test_topic_unseen_for_a_week_needs_review(tmp_path: Path) -> None:
    _answer(tmp_path, _question("SIFT"), True, 60 * 24 * 8)

    [stat] = review_list(load_attempts(tmp_path), NOW)

    assert stat.needs_review(NOW)
    assert stat.priority(NOW) == 0.5


def test_practice_order_puts_weak_topics_first_then_new_ones(tmp_path: Path) -> None:
    known, weak, new = _question("Known"), _question("Weak", 20), _question("New", 30)
    _answer(tmp_path, known, True, 5)
    _answer(tmp_path, weak, False, 5)

    ordered = order_practice([known, weak, new], load_attempts(tmp_path), NOW)

    assert [question.cue_title for question in ordered] == ["Weak", "New", "Known"]


def test_review_questions_avoid_earlier_ones_and_are_stored(tmp_path: Path) -> None:
    cue = {
        "kind": "explicit",
        "title": "SIFT",
        "summary": "SIFT uses gradient histograms.",
        "evidence": "This will be on the exam: SIFT uses gradient histograms.",
        "reason": "teacher said exam",
        "confidence": 0.9,
        "source_id": "youtube-abc",
        "source_title": "Lecture 3",
        "start": 10,
        "end": 20,
    }
    (tmp_path / "report.json").write_text(json.dumps({"cues": [cue]}), encoding="utf-8")
    old = _question("SIFT", text="What does SIFT use?")
    (tmp_path / "quiz.json").write_text(json.dumps([old.to_dict()]), encoding="utf-8")
    _answer(tmp_path, old, False, 5)
    prompts: list[str] = []

    class Client:
        status = None
        requested_endpoint = "http://localhost"
        requested_model = "writer"

        def complete_json(self, prompt: str, system: str, max_tokens: int) -> list[dict]:
            if system == REVIEW_SYSTEM_PROMPT:
                return [{"v": "pass"}]
            prompts.append(prompt)
            return [
                {
                    "q": "Which feature is histogrammed in SIFT?",
                    "o": ["Gradients", "Colors", "Depth", "Motion"],
                    "a": 0,
                    "e": "SIFT uses gradient histograms.",
                    "i": 0,
                }
            ]

    topics = review_list(load_attempts(tmp_path), NOW)
    new = generate_review_questions(tmp_path, topics, Client(), "English")  # type: ignore[arg-type]

    assert [question.question for question in new] == ["Which feature is histogrammed in SIFT?"]
    assert "What does SIFT use?" in prompts[0]
    stored = json.loads((tmp_path / REVIEW_QUIZ_FILE).read_text(encoding="utf-8"))
    assert len(stored) == 1
    assert len(load_practice_questions(tmp_path)) == 2


def test_related_segments_prefer_same_lecture_and_skip_cues() -> None:
    chunks = [
        KnowledgeChunk("cue:0", "cue", "youtube-abc", "Lecture 3", "SIFT gradient histograms", 10),
        KnowledgeChunk("t:1", "transcript", "other", "Lecture 9", "SIFT gradient histograms", 5),
        KnowledgeChunk("t:2", "transcript", "youtube-abc", "Lecture 3", "SIFT gradient bins", 12),
    ]
    question = _question("SIFT")
    question.options[0] = "gradient histograms"

    found = related_segments(KnowledgeIndex(chunks), question)

    assert [chunk.chunk_id for chunk in found] == ["t:2", "t:1"]
