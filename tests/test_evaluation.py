from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from examcue.domain import CueKind, ExamCue
from examcue.evaluation import (
    REFLECTION_COLUMNS,
    GoldCue,
    GoldQuestion,
    build_rag_sheet,
    build_reflection_sheet,
    chunk_answers,
    hit_at_k,
    load_question_gold,
    parse_time,
    read_sheet,
    score_cues,
    score_rag,
    score_reflection,
    write_sheet,
)
from examcue.quiz import REVIEW_SYSTEM_PROMPT
from examcue.tutor import TUTOR_SYSTEM_PROMPT, KnowledgeChunk, KnowledgeIndex


def _cue(title: str, start: float, kind: CueKind = CueKind.EXPLICIT, source: str = "v1") -> ExamCue:
    return ExamCue(
        kind=kind,
        title=title,
        summary=f"{title} summary",
        evidence=f"This will be on the exam: {title}",
        reason="teacher said so",
        confidence=0.9,
        source_id=source,
        source_title="Lecture",
        start=start,
        end=start + 10,
    )


def test_parse_time_accepts_seconds_and_clock_strings() -> None:
    assert parse_time(75) == 75
    assert parse_time("01:15") == 75
    assert parse_time("1:00:05") == 3605


def test_cue_scoring_matches_one_to_one_within_tolerance() -> None:
    system = [
        _cue("SIFT", 100),
        _cue("SIFT again", 105),  # second hit on the same gold cue is a false positive
        _cue("GMM", 400, CueKind.WARNING),
        _cue("Other video", 50, source="v2"),  # unlabelled source: ignored
    ]
    gold = [
        GoldCue("v1", 110, 120, "explicit"),
        GoldCue("v1", 410, 415, "explicit"),
        GoldCue("v1", 900, 910, "warning"),
    ]

    score = score_cues(system, gold, {"v1"}, tolerance=15)

    assert (score.true_positives, score.false_positives, score.false_negatives) == (2, 1, 1)
    assert score.precision == pytest.approx(2 / 3)
    assert score.recall == pytest.approx(2 / 3)
    assert score.kind_agreement == 1  # SIFT kinds agree, GMM does not
    assert [label.start for label in score.misses] == [900]


def test_chunk_answers_by_time_overlap_or_material() -> None:
    gold = GoldQuestion("q", "v1", 100, 130)
    assert chunk_answers(KnowledgeChunk("a", "transcript", "v1", "L", "t", 120, 210), gold)
    assert not chunk_answers(KnowledgeChunk("b", "transcript", "v1", "L", "t", 300, 390), gold)
    assert not chunk_answers(KnowledgeChunk("c", "transcript", "v2", "L", "t", 120, 210), gold)
    material = GoldQuestion("q", material="ch3.pdf")
    assert chunk_answers(KnowledgeChunk("d", "material", "ch3.pdf", "ch3.pdf", "t"), material)


class BagEmbedder:
    model = "fake-embed"
    words = ("gaussian", "pixel", "sift", "gradient")

    def embed(self, texts: list[str], query: bool) -> np.ndarray:
        rows = [[float(word in text.casefold()) for word in self.words] for text in texts]
        return np.asarray(rows, dtype="float32")


def _chunks() -> list[KnowledgeChunk]:
    return [
        KnowledgeChunk("t0", "transcript", "v1", "L", "Gaussian per pixel model", 0, 90),
        KnowledgeChunk("t1", "transcript", "v1", "L", "SIFT uses gradient histograms", 90, 180),
        KnowledgeChunk("t2", "transcript", "v1", "L", "Course logistics", 180, 270),
    ]


def test_hit_at_k_reports_every_available_mode() -> None:
    questions = [GoldQuestion("sift gradient", "v1", 100, 120), GoldQuestion("pixel", "v1", 10, 20)]

    keyword_only = hit_at_k(KnowledgeIndex(_chunks()), questions, k=1)
    all_modes = hit_at_k(KnowledgeIndex(_chunks(), BagEmbedder()), questions, k=1)

    assert set(keyword_only) == {"keyword"}
    assert set(all_modes) == {"hybrid", "vector", "keyword"}
    assert all_modes["vector"]["hit"] == 1.0
    assert all_modes["vector"]["mrr"] == 1.0


class QuizClient:
    status = None
    requested_endpoint = "http://localhost"
    requested_model = "writer"

    def complete_json(self, prompt: str, system: str, max_tokens: int) -> list[dict]:
        if system == REVIEW_SYSTEM_PROMPT:
            verdict = "reject" if "GMM" in prompt else "pass"
            return [{"v": verdict, "r": "two correct options" if verdict == "reject" else ""}]
        title = "GMM" if "GMM" in prompt else "SIFT"
        return [{"q": f"About {title}?", "o": [title, "B", "C", "D"], "a": 0, "e": "x", "i": 0}]


def test_reflection_sheet_hides_conditions_and_scores_labels(tmp_path: Path) -> None:
    rows, key = build_reflection_sheet(
        [_cue("SIFT", 10), _cue("GMM", 20)], QuizClient(), "English", count=30
    )

    assert len(rows) == 3  # 2 without review, 1 that survived review
    assert all("condition" not in row for row in rows)
    assert key["stats"]["reviewed"]["rejected"] == 1
    assert key["stats"]["reviewed"]["declined"] == 0
    assert key["stats"]["baseline"]["declined"] == 0
    sheet = tmp_path / "reflection_sheet.csv"
    write_sheet(sheet, rows, REFLECTION_COLUMNS)
    labelled = read_sheet(sheet)
    for row in labelled:
        row["label"] = "ambiguous" if "GMM" in row["question"] else "ok"

    scores = score_reflection(labelled, key)

    assert scores["baseline"]["problem_rate"] == 0.5
    assert scores["reviewed"]["problem_rate"] == 0.0
    assert scores["reviewed"]["generated"] == 1


class TutorClient:
    def complete_json(self, prompt: str, system: str, max_tokens: int) -> list[dict]:
        assert system == TUTOR_SYSTEM_PROMPT
        return [{"a": "It uses gradient histograms [1].", "s": True}]


def test_rag_sheet_checks_citations_against_gold() -> None:
    questions = [
        GoldQuestion("sift gradient", "v1", 100, 120),
        GoldQuestion("sift", "v1", 500, 510),
    ]

    rows = build_rag_sheet(questions, KnowledgeIndex(_chunks()), TutorClient(), "English")

    assert [row["citation_auto"] for row in rows] == ["1/1", "0/1"]
    rows[0]["answer_label"], rows[0]["citation_label"] = "correct", "correct"
    rows[1]["answer_label"], rows[1]["citation_label"] = "partial", "incorrect"
    scores = score_rag(rows)
    assert scores["answer_accuracy"] == 0.5
    assert scores["citation_accuracy"] == 0.5
    assert scores["citation_auto_accuracy"] == 0.5


def test_question_gold_skips_blank_entries(tmp_path: Path) -> None:
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps(
            {
                "questions": [
                    {"question": " "},
                    {"question": "Q", "source_id": "v1", "start": "1:00"},
                ]
            }
        ),
        encoding="utf-8",
    )
    [question] = load_question_gold(path)
    assert (question.start, question.end) == (60, 60)


def _load_cli():
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("evaluate_cli", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_cli_init_cues_and_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cue = _cue("SIFT", 100).to_dict()
    report = {"sources": [{"item_id": "v1", "title": "Lecture"}], "cues": [cue]}
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    cli = _load_cli()

    assert cli.main(["init", str(tmp_path)]) == 0
    gold_path = tmp_path / "eval" / "cue_gold.json"
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    assert gold["available_sources"] == {"v1": "Lecture"}
    gold["sources"] = ["v1"]
    gold["cues"] = [{"source_id": "v1", "start": "01:45", "end": "01:50", "kind": "explicit"}]
    gold_path.write_text(json.dumps(gold), encoding="utf-8")

    assert cli.main(["cues", str(tmp_path)]) == 0
    assert cli.main(["summary", str(tmp_path)]) == 0

    results = json.loads((tmp_path / "eval" / "results.json").read_text(encoding="utf-8"))
    assert results["cues"]["precision"] == 1.0 and results["cues"]["recall"] == 1.0
    assert "| 100.0% | 100.0% |" in (tmp_path / "eval" / "results.md").read_text(encoding="utf-8")
    capsys.readouterr()


def test_gold_with_alternative_locations_matches_any_of_them(tmp_path: Path) -> None:
    from examcue.evaluation import load_cue_gold

    path = tmp_path / "cue_gold.json"
    path.write_text(
        json.dumps(
            {
                "sources": ["v1", "v2"],
                "cues": [
                    {
                        "source_id": "v1",
                        "start": "10:00",
                        "end": "10:30",
                        "also": [{"source_id": "v2", "start": "02:00", "end": "02:20"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    sources, gold = load_cue_gold(path)

    score = score_cues([_cue("Taught again", 125, source="v2")], gold, sources)

    assert score.true_positives == 1
    question = GoldQuestion("q", "v1", 600, 630, also=gold[0].also)
    assert chunk_answers(KnowledgeChunk("x", "transcript", "v2", "L", "t", 110, 200), question)
