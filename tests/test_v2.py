from pathlib import Path
from unittest.mock import patch

from examcue.analysis import CueAnalyzer, _relevant_reference_context
from examcue.domain import CueKind, ExamCue, MediaItem, TranscriptSegment, VisualObservation
from examcue.quiz import CONTEXT_CHARS, MAX_REVISIONS, REVIEW_SYSTEM_PROMPT, generate_quiz
from examcue.references import load_reference_corpus, retrieve_reference_context
from examcue.vision import capture_periodic_frames, describe_frames


def _cue() -> ExamCue:
    return ExamCue(
        kind=CueKind.EXPLICIT,
        title="Focal length",
        summary="Focal length controls field of view.",
        evidence="This will be on the exam: focal length controls field of view.",
        reason="direct exam statement",
        confidence=0.95,
        source_id="lesson-1",
        source_title="Lesson 1",
        start=12.0,
        end=18.0,
    )


def test_reference_text_builds_context_and_hotwords(tmp_path: Path) -> None:
    source = tmp_path / "slides.txt"
    source.write_text("Homography homography\nProjective geometry\n焦距 焦距", encoding="utf-8")

    corpus = load_reference_corpus([str(source)])

    assert corpus.documents[0]["name"] == "slides.txt"
    assert "Projective geometry" in corpus.context
    assert "Homography" in corpus.hotwords


def test_reference_corpus_keeps_later_documents_beyond_old_limit(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("A" * 13000, encoding="utf-8")
    second.write_text("LaterDocumentTerm", encoding="utf-8")

    corpus = load_reference_corpus([str(first), str(second)])

    assert "LaterDocumentTerm" in corpus.context


def test_reference_retrieval_prefers_matching_paragraph() -> None:
    context = "Color theory and pigments.\n\nHomography maps projective planes."
    result = _relevant_reference_context(context, "Today we derive a homography", limit=40)
    assert "Homography" in result


def test_reference_index_is_reused_until_a_source_changes(tmp_path: Path) -> None:
    source = tmp_path / "slides.txt"
    cache = tmp_path / "reference-index.json"
    source.write_text("Homography maps projective planes.", encoding="utf-8")

    first = load_reference_corpus([str(source)], cache_path=cache)
    with patch(
        "examcue.references.extract_reference_text",
        side_effect=AssertionError("material should be loaded from its index"),
    ):
        second = load_reference_corpus([str(source)], cache_path=cache)

    assert first.chunks
    assert second.chunks == first.chunks
    assert cache.exists()


def test_short_reference_retrieval_omits_unrelated_material(tmp_path: Path) -> None:
    source = tmp_path / "slides.txt"
    source.write_text(
        "Color theory and pigments.\n\nHomography maps projective planes.",
        encoding="utf-8",
    )
    corpus = load_reference_corpus([str(source)])

    matching = retrieve_reference_context(corpus.chunks, "Today we derive a homography", limit=120)
    unrelated = retrieve_reference_context(
        corpus.chunks, "The teacher announces next week's office hours", limit=120
    )

    assert "Homography" in matching
    assert len(matching) <= 120
    assert unrelated == ""


def test_reference_retrieval_supports_non_latin_terms(tmp_path: Path) -> None:
    source = tmp_path / "lesson.txt"
    source.write_text(
        "Проективная геометрия использует гомографию.\n\n"
        "الهندسة الإسقاطية تستخدم التحويل التجانسي.",
        encoding="utf-8",
    )
    corpus = load_reference_corpus([str(source)])

    assert "Проективная" in retrieve_reference_context(
        corpus.chunks, "Объясните проективную геометрию", limit=200
    )
    assert "الهندسة" in retrieve_reference_context(
        corpus.chunks, "ما هي الهندسة الإسقاطية؟", limit=200
    )


def test_analyzer_sends_only_short_relevant_material(tmp_path: Path) -> None:
    source = tmp_path / "slides.txt"
    source.write_text(
        "Color theory and pigments.\n\nHomography maps projective planes.",
        encoding="utf-8",
    )
    corpus = load_reference_corpus([str(source)])
    analyzer = CueAnalyzer(
        use_llm=False,
        reference_chunks=corpus.chunks,
        reference_prompt_chars=120,
    )

    prompt = analyzer._prompt_for_chunk(
        MediaItem("lesson.mp3", "lesson", "Lesson", "file"),
        [TranscriptSegment(0, 10, "Today we derive a homography")],
    )

    reference = prompt.split("Reference material", 1)[1].split("Transcript segments", 1)[0]
    assert "Homography" in reference
    assert len(reference) < 180


def test_frame_capture_is_empty_without_video(tmp_path: Path) -> None:
    item = MediaItem("audio.mp3", "id", "Audio", "file")
    assert capture_periodic_frames(item, tmp_path) == []


def test_quiz_generation_keeps_source_metadata() -> None:
    class FakeClient:
        def complete_json(self, prompt: str, system: str, max_tokens: int) -> list[dict]:
            assert "Focal length" in prompt
            if system == REVIEW_SYSTEM_PROMPT:
                return [{"v": "pass", "r": ""}]
            return [
                {
                    "q": "What controls field of view?",
                    "o": ["Focal length", "ISO", "Codec", "Bitrate"],
                    "a": 0,
                    "e": "The verified cue states this relationship.",
                    "i": 0,
                }
            ]

    quiz = generate_quiz([_cue()], FakeClient(), "English", 10)  # type: ignore[arg-type]
    assert quiz.questions[0].answer_index == 0
    assert quiz.questions[0].source_title == "Lesson 1"
    assert quiz.reviews[0].verdict == "pass"


def test_quiz_generation_isolates_each_cue() -> None:
    prompts: list[str] = []

    class FakeClient:
        def complete_json(self, prompt: str, system: str, max_tokens: int) -> list[dict]:
            if system == REVIEW_SYSTEM_PROMPT:
                return [{"v": "pass", "r": ""}]
            prompts.append(prompt)
            title = "Focal length" if "Focal length" in prompt else "ISO"
            return [
                {
                    "q": f"Question about {title}?",
                    "o": [title, "B", "C", "D"],
                    "a": 0,
                    "e": "Grounded in this cue.",
                    "i": 0,
                }
            ]

    second = _cue()
    second.title = "ISO"
    second.summary = "ISO controls sensor sensitivity."
    second.evidence = "This will be on the exam: ISO controls sensor sensitivity."
    quiz = generate_quiz([_cue(), second], FakeClient(), "English", 10)  # type: ignore[arg-type]

    assert len(quiz.questions) == 2
    assert len(prompts) == 2
    assert "ISO" not in prompts[0]
    assert "Focal length" not in prompts[1]


_DRAFT = {
    "q": "What controls field of view?",
    "o": ["Focal length", "ISO", "Codec", "Bitrate"],
    "a": 0,
    "e": "The verified cue states this relationship.",
    "i": 0,
}


class ScriptedClient:
    """Writer and reviewer fake: replies are consumed in order per role."""

    def __init__(self, drafts: list, verdicts: list) -> None:
        self.drafts = list(drafts)
        self.verdicts = list(verdicts)
        self.writer_prompts: list[str] = []

    def complete_json(self, prompt: str, system: str, max_tokens: int) -> list[dict]:
        if system == REVIEW_SYSTEM_PROMPT:
            reply = self.verdicts.pop(0)
        else:
            self.writer_prompts.append(prompt)
            reply = self.drafts.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_quiz_review_sends_feedback_back_to_writer() -> None:
    fixed = dict(_DRAFT, o=["Focal length", "ISO", "Shutter speed", "Bitrate"])
    client = ScriptedClient(
        drafts=[[_DRAFT], [fixed]],
        verdicts=[[{"v": "revise", "r": "Codec is an obvious giveaway"}], [{"v": "pass"}]],
    )

    quiz = generate_quiz([_cue()], client, "English", 10)  # type: ignore[arg-type]

    assert quiz.questions[0].options[2] == "Shutter speed"
    assert "Codec is an obvious giveaway" in client.writer_prompts[1]
    review = quiz.reviews[0]
    assert (review.verdict, review.revisions, len(review.history)) == ("pass", 1, 2)


def test_quiz_review_rejects_and_records_reason() -> None:
    client = ScriptedClient(
        drafts=[[_DRAFT]],
        verdicts=[[{"v": "reject", "r": "two options are correct"}]],
    )

    quiz = generate_quiz([_cue()], client, "English", 10)  # type: ignore[arg-type]

    assert quiz.questions == []
    assert quiz.reviews[0].verdict == "reject"
    assert quiz.reviews[0].reason == "two options are correct"


def test_quiz_review_gives_up_after_max_revisions() -> None:
    client = ScriptedClient(
        drafts=[[_DRAFT]] * (MAX_REVISIONS + 1),
        verdicts=[[{"v": "revise", "r": "answer not in evidence"}]] * (MAX_REVISIONS + 1),
    )

    quiz = generate_quiz([_cue()], client, "English", 10)  # type: ignore[arg-type]

    assert quiz.questions == []
    assert len(client.writer_prompts) == MAX_REVISIONS + 1
    assert quiz.reviews[0].verdict == "reject"
    assert "answer not in evidence" in quiz.reviews[0].reason


def test_quiz_invalid_draft_format_is_sent_back_for_revision() -> None:
    broken = dict(_DRAFT, o=["Focal length", "ISO", "ISO", "Bitrate"])
    client = ScriptedClient(drafts=[[broken], [_DRAFT]], verdicts=[[{"v": "pass"}]])

    quiz = generate_quiz([_cue()], client, "English", 10)  # type: ignore[arg-type]

    assert len(quiz.questions) == 1
    assert "four distinct options" in client.writer_prompts[1]


def test_quiz_reviewer_failure_keeps_question_out() -> None:
    client = ScriptedClient(drafts=[[_DRAFT]], verdicts=[TimeoutError("slow model")])

    quiz = generate_quiz([_cue()], client, "English", 10)  # type: ignore[arg-type]

    assert quiz.questions == []
    assert quiz.reviews[0].reason.startswith("reviewer error")


def test_quiz_without_review_and_with_separate_reviewer() -> None:
    unreviewed = generate_quiz(
        [_cue()], ScriptedClient([[_DRAFT]], []), "English", 10, review=False  # type: ignore[arg-type]
    )
    assert len(unreviewed.questions) == 1
    assert unreviewed.reviews == []

    writer = ScriptedClient([[_DRAFT]], [])
    reviewer = ScriptedClient([], [[{"v": "pass"}]])
    reviewed = generate_quiz(
        [_cue()], writer, "English", 10, reviewer_client=reviewer  # type: ignore[arg-type]
    )
    assert len(reviewed.questions) == 1
    assert reviewer.verdicts == []


def test_visual_description_deduplicates_identical_frames(tmp_path: Path) -> None:
    from PIL import Image

    paths = [tmp_path / "one.jpg", tmp_path / "two.jpg"]
    for path in paths:
        Image.new("RGB", (32, 32), "white").save(path)
    observations = [
        VisualObservation("id", "Lecture", float(index), path) for index, path in enumerate(paths)
    ]

    class FakeClient:
        calls = 0

        def analyze_images(self, image_paths: list[Path], prompt: str) -> list[dict]:
            self.calls += 1
            return [{"i": 0, "d": "A visible lecture slide"}]

    client = FakeClient()
    warnings = describe_frames(observations, client, "English", cache_dir=tmp_path / "cache")  # type: ignore[arg-type]

    repeated = [
        VisualObservation("id", "Lecture", float(index), path) for index, path in enumerate(paths)
    ]
    second_warnings = describe_frames(repeated, client, "English", cache_dir=tmp_path / "cache")  # type: ignore[arg-type]

    assert not warnings and not second_warnings
    assert client.calls == 1
    assert observations[0].description == observations[1].description
    assert repeated[0].description == repeated[1].description


def test_quiz_cache_restores_questions_and_reviews(tmp_path: Path) -> None:
    class Client(ScriptedClient):
        status = None
        requested_endpoint = "http://localhost"
        requested_model = "writer"

    first = generate_quiz(
        [_cue()], Client([[_DRAFT]], [[{"v": "pass"}]]), "English", 10, tmp_path  # type: ignore[arg-type]
    )
    cached = generate_quiz([_cue()], Client([], []), "English", 10, tmp_path)  # type: ignore[arg-type]

    assert cached == first


def test_writer_and_reviewer_see_the_transcript_around_the_cue(tmp_path: Path) -> None:
    import json

    lines = [
        {"meta": {"language": "en"}},
        {"start": 0.0, "end": 5.0, "text": "Welcome to the lecture."},
        {"start": 6.0, "end": 11.0, "text": "A wider focal length gives a narrower view."},
        {"start": 20.0, "end": 25.0, "text": "Remember the lens formula."},
        {"start": 200.0, "end": 205.0, "text": "Unrelated later topic."},
    ]
    (tmp_path / "lesson-1.jsonl").write_text(
        "\n".join(json.dumps(line) for line in lines), encoding="utf-8"
    )
    client = ScriptedClient(drafts=[[_DRAFT]], verdicts=[[{"v": "pass"}]])
    review_prompts: list[str] = []
    verdict = client.complete_json

    def recording(prompt: str, system: str, max_tokens: int) -> list[dict]:
        if system == REVIEW_SYSTEM_PROMPT:
            review_prompts.append(prompt)
        return verdict(prompt, system, max_tokens)

    client.complete_json = recording  # type: ignore[method-assign]

    quiz = generate_quiz(
        [_cue()], client, "English", 10, transcript_dir=tmp_path  # type: ignore[arg-type]
    )

    assert len(quiz.questions) == 1
    assert "narrower view" in client.writer_prompts[0]
    assert "lens formula" in client.writer_prompts[0]
    assert "Unrelated later topic" not in client.writer_prompts[0]
    assert "narrower view" in review_prompts[0]


def test_context_keeps_the_segments_nearest_the_cue(tmp_path: Path) -> None:
    import json

    from examcue.quiz import cue_contexts

    near = {"start": 14.0, "end": 16.0, "text": "near " * 100}
    far = {"start": 70.0, "end": 76.0, "text": "far " * (CONTEXT_CHARS // 4)}
    (tmp_path / "lesson-1.jsonl").write_text(
        "\n".join(json.dumps(line) for line in (near, far)), encoding="utf-8"
    )

    context = next(iter(cue_contexts([_cue()], tmp_path).values()))

    assert context.startswith("near")
    assert "far" not in context
    assert len(context) <= CONTEXT_CHARS
