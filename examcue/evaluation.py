"""Evaluation for the final project: cue accuracy, retrieval, reflection and RAG answers.

Gold labels are written by hand into small JSON files; questions that need human judgement
are exported as CSV sheets (UTF-8 with BOM so Excel opens them) and scored after labelling.
Times in gold files may be seconds or "mm:ss" / "hh:mm:ss" strings.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from .analysis import OpenAICompatibleClient
from .domain import ExamCue
from .quiz import generate_quiz
from .tutor import RETRIEVAL_MODES, KnowledgeChunk, KnowledgeIndex, answer_question

DEFAULT_TOLERANCE = 15.0
PROBLEM_LABELS = {"wrong", "ambiguous", "bad_distractor", "unsupported"}
ANSWER_LABELS = {"correct", "partial", "wrong"}


Span = tuple[str, float, float]


def _extra_spans(item: dict) -> list[Span]:
    """Other places the same point is taught, from an optional ``also`` list."""
    spans: list[Span] = []
    for extra in item.get("also") or []:
        start = parse_time(extra["start"])
        spans.append((str(extra["source_id"]), start, parse_time(extra.get("end", start))))
    return spans


def _overlaps(span: Span, source_id: str, start: float, end: float, tolerance: float) -> bool:
    return span[0] == source_id and start <= span[2] + tolerance and end >= span[1] - tolerance


def parse_time(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    seconds = 0.0
    for part in str(value).strip().split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


# --- Cue precision / recall -------------------------------------------------------------


@dataclass(slots=True)
class GoldCue:
    source_id: str
    start: float
    end: float
    kind: str = ""
    note: str = ""
    also: list[Span] = field(default_factory=list)

    @property
    def spans(self) -> list[Span]:
        return [(self.source_id, self.start, self.end), *self.also]


@dataclass(slots=True)
class CueScore:
    true_positives: int
    false_positives: int
    false_negatives: int
    kind_agreement: int
    matches: list[tuple[ExamCue, GoldCue]] = field(default_factory=list)
    misses: list[GoldCue] = field(default_factory=list)
    extras: list[ExamCue] = field(default_factory=list)

    @property
    def precision(self) -> float:
        found = self.true_positives + self.false_positives
        return self.true_positives / found if found else 0.0

    @property
    def recall(self) -> float:
        wanted = self.true_positives + self.false_negatives
        return self.true_positives / wanted if wanted else 0.0

    @property
    def f1(self) -> float:
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0


def load_cue_gold(path: Path) -> tuple[set[str], list[GoldCue]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cues = [
        GoldCue(
            str(item["source_id"]),
            parse_time(item["start"]),
            parse_time(item.get("end", item["start"])),
            str(item.get("kind") or ""),
            str(item.get("note") or ""),
            _extra_spans(item),
        )
        for item in payload.get("cues", [])
    ]
    sources = {str(value) for value in payload.get("sources", [])} or {
        span[0] for cue in cues for span in cue.spans
    }
    return sources, cues


def score_cues(
    system: list[ExamCue],
    gold: list[GoldCue],
    labelled_sources: set[str],
    tolerance: float = DEFAULT_TOLERANCE,
) -> CueScore:
    """One-to-one matching by source and overlapping time (with ``tolerance`` seconds).

    A gold cue taught in several places (``also``) matches a system cue at any of them.
    """
    candidates = [cue for cue in system if cue.source_id in labelled_sources]
    pairs: list[tuple[float, int, int]] = []
    for system_index, cue in enumerate(candidates):
        for gold_index, label in enumerate(gold):
            distances = [
                abs(cue.start - span[1])
                for span in label.spans
                if _overlaps(span, cue.source_id, cue.start, cue.end, tolerance)
            ]
            if distances:
                pairs.append((min(distances), system_index, gold_index))
    used_system: set[int] = set()
    used_gold: set[int] = set()
    matches: list[tuple[ExamCue, GoldCue]] = []
    for _distance, system_index, gold_index in sorted(pairs):
        if system_index in used_system or gold_index in used_gold:
            continue
        used_system.add(system_index)
        used_gold.add(gold_index)
        matches.append((candidates[system_index], gold[gold_index]))
    agreement = sum(1 for cue, label in matches if label.kind and cue.kind.value == label.kind)
    return CueScore(
        true_positives=len(matches),
        false_positives=len(candidates) - len(matches),
        false_negatives=len(gold) - len(matches),
        kind_agreement=agreement,
        matches=matches,
        misses=[label for index, label in enumerate(gold) if index not in used_gold],
        extras=[cue for index, cue in enumerate(candidates) if index not in used_system],
    )


# --- Retrieval Hit@k ----------------------------------------------------------------------


@dataclass(slots=True)
class GoldQuestion:
    question: str
    source_id: str = ""
    start: float = 0.0
    end: float = 0.0
    material: str = ""
    also: list[Span] = field(default_factory=list)


def load_question_gold(path: Path) -> list[GoldQuestion]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("questions", payload) if isinstance(payload, dict) else payload
    questions: list[GoldQuestion] = []
    for item in items:
        if not str(item.get("question") or "").strip():
            continue
        start = parse_time(item.get("start", 0))
        questions.append(
            GoldQuestion(
                str(item["question"]).strip(),
                str(item.get("source_id") or ""),
                start,
                parse_time(item.get("end", start)),
                str(item.get("material") or ""),
                _extra_spans(item),
            )
        )
    return questions


def chunk_answers(
    chunk: KnowledgeChunk, gold: GoldQuestion, tolerance: float = DEFAULT_TOLERANCE
) -> bool:
    """Whether a retrieved chunk is the place the gold answer lives."""
    if gold.material:
        return chunk.kind == "material" and chunk.source_id == gold.material
    if chunk.start is None:
        return False
    chunk_end = chunk.end if chunk.end is not None else chunk.start
    spans = [(gold.source_id, gold.start, gold.end), *gold.also]
    return any(
        _overlaps(span, chunk.source_id, chunk.start, chunk_end, tolerance) for span in spans
    )


def hit_at_k(
    index: KnowledgeIndex,
    questions: list[GoldQuestion],
    k: int = 5,
    modes: tuple[str, ...] = RETRIEVAL_MODES,
) -> dict[str, dict[str, float]]:
    """Hit@k and MRR for each retrieval mode."""
    results: dict[str, dict[str, float]] = {}
    for mode in modes:
        if mode != "keyword" and not index.has_vectors:
            continue
        hits = 0
        reciprocal = 0.0
        for question in questions:
            found = index.search(question.question, k=k, mode=mode)
            rank = next(
                (
                    position
                    for position, chunk in enumerate(found, 1)
                    if chunk_answers(chunk, question)
                ),
                0,
            )
            hits += rank > 0
            reciprocal += 1 / rank if rank else 0.0
        total = len(questions) or 1
        results[mode] = {"hit": hits / total, "mrr": reciprocal / total, "n": len(questions)}
    return results


# --- Reflection: questions with and without review ----------------------------------------

REFLECTION_COLUMNS = [
    "id",
    "cue_title",
    "cue_evidence",
    "question",
    "A",
    "B",
    "C",
    "D",
    "answer",
    "explanation",
    "label",
    "note",
]


def build_reflection_sheet(
    cues: list[ExamCue],
    client: OpenAICompatibleClient,
    output_language: str,
    count: int = 30,
    seed: int = 0,
    transcript_dir: Path | None = None,
) -> tuple[list[dict], dict]:
    """Same cues, two conditions, shuffled so the labeller cannot tell which is which."""
    selected = sorted(cues, key=lambda cue: -cue.confidence)[:count]
    by_title = {(cue.source_id, cue.title): cue for cue in selected}
    rows: list[dict] = []
    stats: dict[str, dict] = {}
    for condition, review in (("baseline", False), ("reviewed", True)):
        result = generate_quiz(
            selected, client, output_language, count, review=review, transcript_dir=transcript_dir
        )
        stats[condition] = {
            "cues": len(selected),
            "questions": len(result.questions),
            "revised": sum(
                1 for item in result.reviews if item.verdict == "pass" and item.revisions
            ),
            # A writer that declines a thin cue is not the reviewer rejecting a question.
            # Without a reviewer no outcomes are recorded: every cue without a question was
            # declined (or never produced a well-formed draft) by the writer.
            "declined": sum(
                1 for item in result.reviews if item.reason.startswith("writer declined")
            )
            if review
            else len(selected) - len(result.questions),
            "rejected": sum(
                1
                for item in result.reviews
                if item.verdict != "pass" and not item.reason.startswith("writer declined")
            ),
        }
        for question in result.questions:
            cue = by_title.get((question.source_id, question.cue_title))
            rows.append(
                {
                    "condition": condition,
                    "cue_title": question.cue_title,
                    "cue_evidence": cue.evidence if cue else "",
                    "question": question.question,
                    **{chr(65 + index): option for index, option in enumerate(question.options)},
                    "answer": chr(65 + question.answer_index),
                    "explanation": question.explanation,
                    "label": "",
                    "note": "",
                }
            )
    random.Random(seed).shuffle(rows)
    key: dict = {"conditions": {}, "stats": stats}
    for number, row in enumerate(rows, start=1):
        row["id"] = number
        key["conditions"][str(number)] = row.pop("condition")
    return rows, key


def score_reflection(rows: list[dict], key: dict) -> dict[str, dict[str, float]]:
    """Problem rate per condition. Blank label = not yet labelled; "ok" = no problem."""
    scores: dict[str, dict[str, float]] = {}
    for condition in ("baseline", "reviewed"):
        labelled = [
            row
            for row in rows
            if key["conditions"].get(str(row["id"])) == condition and row.get("label", "").strip()
        ]
        problems = sum(1 for row in labelled if row["label"].strip() in PROBLEM_LABELS)
        stats = key.get("stats", {}).get(condition, {})
        scores[condition] = {
            "labelled": len(labelled),
            "problems": problems,
            "problem_rate": problems / len(labelled) if labelled else 0.0,
            "generated": stats.get("questions", 0),
            "rejected": stats.get("rejected", 0),
        }
    return scores


# --- RAG answers -------------------------------------------------------------------------

RAG_COLUMNS = [
    "id",
    "question",
    "answer",
    "sufficient",
    "citations",
    "citation_auto",
    "answer_label",
    "citation_label",
    "note",
]


def build_rag_sheet(
    questions: list[GoldQuestion],
    index: KnowledgeIndex,
    client: OpenAICompatibleClient,
    output_language: str,
) -> list[dict]:
    rows: list[dict] = []
    for number, gold in enumerate(questions, start=1):
        answer = answer_question(gold.question, index, client, output_language)
        cited = [citation.chunk for citation in answer.citations]
        correct = sum(1 for chunk in cited if chunk_answers(chunk, gold))
        rows.append(
            {
                "id": number,
                "question": gold.question,
                "answer": answer.answer,
                "sufficient": "yes" if answer.sufficient else "no",
                "citations": "; ".join(
                    f"[{citation.number}] {citation.chunk.location}"
                    for citation in answer.citations
                ),
                "citation_auto": f"{correct}/{len(cited)}" if cited else "",
                "answer_label": "",
                "citation_label": "",
                "note": "",
            }
        )
    return rows


def score_rag(rows: list[dict]) -> dict[str, float]:
    """Answer accuracy and citation accuracy (human labels; automatic check as fallback)."""
    labelled = [row for row in rows if row.get("answer_label", "").strip() in ANSWER_LABELS]
    correct = sum(1 for row in labelled if row["answer_label"].strip() == "correct")
    partial = sum(1 for row in labelled if row["answer_label"].strip() == "partial")
    cited_ok = 0
    cited_total = 0
    auto_ok = 0
    auto_total = 0
    for row in rows:
        label = row.get("citation_label", "").strip()
        if label:
            cited_total += 1
            cited_ok += label == "correct"
        auto = row.get("citation_auto", "").strip()
        if auto:
            ok, total = (int(value) for value in auto.split("/"))
            auto_ok += ok
            auto_total += total
    return {
        "questions": len(rows),
        "labelled": len(labelled),
        "answer_accuracy": correct / len(labelled) if labelled else 0.0,
        "partial": partial,
        "abstained": sum(1 for row in rows if row.get("sufficient") == "no"),
        "citation_accuracy": cited_ok / cited_total if cited_total else 0.0,
        "citation_labelled": cited_total,
        "citation_auto_accuracy": auto_ok / auto_total if auto_total else 0.0,
        "citations_auto_checked": auto_total,
    }


# --- CSV helpers -------------------------------------------------------------------------


def write_sheet(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_sheet(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))
