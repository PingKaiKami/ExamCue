from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from examcue.analysis import OpenAICompatibleClient
from examcue.tutor import (
    INSUFFICIENT_ANSWER,
    TUTOR_SYSTEM_PROMPT,
    KnowledgeIndex,
    _embedding_input,
    answer_question,
    build_knowledge_chunks,
    check_citations,
    log_answer,
    pick_embedding_model,
)

VOCABULARY = ["gaussian", "background", "sift", "descriptor", "homography", "exam"]


class FakeEmbedder:
    """Tiny bag-of-words vectors: no model, a few bytes per chunk."""

    model = "fake-embed"

    def __init__(self) -> None:
        self.calls: list[tuple[int, bool]] = []

    def embed(self, texts: list[str], query: bool) -> np.ndarray:
        self.calls.append((len(texts), query))
        rows = [[float(word in text.casefold()) for word in VOCABULARY] for text in texts]
        return np.asarray(rows, dtype="float32")


class FakeClient:
    def __init__(self, reply: list[dict]) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def complete_json(self, prompt: str, system: str, max_tokens: int) -> list[dict]:
        assert system == TUTOR_SYSTEM_PROMPT
        self.prompts.append(prompt)
        return self.reply


def _project(tmp_path: Path) -> Path:
    transcripts = tmp_path / "transcripts"
    transcripts.mkdir()
    lines = [json.dumps({"meta": {"language": "en"}})]
    lines += [
        json.dumps({"start": start, "end": start + 30, "text": text})
        for start, text in [
            (0, "Today we model the background with a Gaussian mixture."),
            (30, "Each pixel keeps several Gaussian components."),
            (60, "The weights are updated every frame."),
            (90, "Next we compute the SIFT descriptor."),
            (120, "SIFT descriptor uses gradient histograms."),
        ]
    ]
    (transcripts / "youtube-abc.jsonl").write_text("\n".join(lines), encoding="utf-8")
    (transcripts / "removed-source.jsonl").write_text(
        json.dumps({"start": 0, "end": 5, "text": "stale homography text"}), encoding="utf-8"
    )
    report = {
        "sources": [
            {
                "item_id": "youtube-abc",
                "title": "Lecture 3",
                "webpage_url": "https://www.youtube.com/watch?v=abc",
            }
        ],
        "cues": [
            {
                "title": "Homography is on the exam",
                "summary": "Know how to estimate a homography.",
                "evidence": "This will be on the exam: homography.",
                "source_id": "youtube-abc",
                "source_title": "Lecture 3",
                "start": 150,
                "end": 160,
            }
        ],
        "visual_observations": [
            {
                "source_id": "youtube-abc",
                "source_title": "Lecture 3",
                "timestamp": 95,
                "description": "Slide: SIFT descriptor 4x4 grid",
            }
        ],
    }
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "reference-index.json").write_text(
        json.dumps({"chunks": [{"source": "ch3.pdf", "text": "Background subtraction notes"}]}),
        encoding="utf-8",
    )
    return tmp_path


def test_knowledge_chunks_keep_source_and_timestamps(tmp_path: Path) -> None:
    chunks = build_knowledge_chunks(_project(tmp_path))

    kinds = [chunk.kind for chunk in chunks]
    assert kinds.count("transcript") == 2
    assert {"slide", "material", "cue"} <= set(kinds)
    assert not any("stale" in chunk.text for chunk in chunks)
    first = chunks[0]
    assert (first.start, first.end) == (0, 90)
    assert first.link == "https://www.youtube.com/watch?v=abc&t=0"
    assert first.location == "Lecture 3 00:00"
    material = next(chunk for chunk in chunks if chunk.kind == "material")
    assert material.link == "" and material.location == "ch3.pdf"


def test_keyword_only_index_finds_terms(tmp_path: Path) -> None:
    index = KnowledgeIndex(build_knowledge_chunks(_project(tmp_path)))

    assert not index.has_vectors
    assert index.search("homography", k=1)[0].kind == "cue"
    assert index.search("", k=3) == []


def test_vector_and_hybrid_search_with_cached_embeddings(tmp_path: Path) -> None:
    project = _project(tmp_path)
    chunks = build_knowledge_chunks(project)
    embedder = FakeEmbedder()
    index = KnowledgeIndex(chunks, embedder, project / "cache")

    assert index.has_vectors
    assert "SIFT" in index.search("sift descriptor", k=1, mode="vector")[0].text
    assert "Gaussian" in index.search("gaussian background", k=1)[0].text

    again = FakeEmbedder()
    KnowledgeIndex(chunks, again, project / "cache")
    assert again.calls == []  # every chunk vector came from the cache


def test_answer_keeps_only_real_citations(tmp_path: Path) -> None:
    index = KnowledgeIndex(build_knowledge_chunks(_project(tmp_path)))
    client = FakeClient([{"a": "Each pixel keeps Gaussian components [1, 9]. [7]", "s": True}])

    answer = answer_question("gaussian background", index, client, "English", k=3)  # type: ignore[arg-type]

    assert answer.sufficient
    assert answer.answer == "Each pixel keeps Gaussian components [1]."
    assert [citation.number for citation in answer.citations] == [1]
    assert answer.removed_citations == [9, 7]
    assert "[1]" in client.prompts[0] and "Lecture 3" in client.prompts[0]


def test_answer_without_valid_citation_is_insufficient(tmp_path: Path) -> None:
    index = KnowledgeIndex(build_knowledge_chunks(_project(tmp_path)))
    client = FakeClient([{"a": "Made-up fact [8].", "s": True}])

    answer = answer_question("gaussian", index, client, "English")  # type: ignore[arg-type]

    assert not answer.sufficient
    assert answer.answer == INSUFFICIENT_ANSWER
    assert answer.citations == []


def test_answer_that_admits_missing_data_has_no_citations(tmp_path: Path) -> None:
    index = KnowledgeIndex(build_knowledge_chunks(_project(tmp_path)))
    client = FakeClient([{"a": "The lecture does not cover this [1].", "s": False}])

    answer = answer_question("gaussian", index, client, "English")  # type: ignore[arg-type]

    assert not answer.sufficient
    assert answer.citations == []


def test_no_retrieval_skips_the_llm(tmp_path: Path) -> None:
    index = KnowledgeIndex(build_knowledge_chunks(_project(tmp_path)))
    client = FakeClient([])

    answer = answer_question("quantum chromodynamics", index, client, "English")  # type: ignore[arg-type]

    assert answer.answer == INSUFFICIENT_ANSWER
    assert client.prompts == []


def test_check_citations_handles_chinese_separators() -> None:
    result = check_citations("答案在這裡［無］[2、3，5]", 3)
    assert result.valid == [2, 3]
    assert result.removed == [5]
    assert result.text.endswith("[2, 3]")


def test_answer_log_appends_jsonl(tmp_path: Path) -> None:
    project = _project(tmp_path)
    index = KnowledgeIndex(build_knowledge_chunks(project))
    client = FakeClient([{"a": "Gaussian mixture [1].", "s": True}])
    answer = answer_question("gaussian", index, client, "English")  # type: ignore[arg-type]

    log_answer(project, answer)
    log_answer(project, answer)

    lines = (project / "tutor_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["citations"][0]["number"] == 1


def test_embedding_model_selection_and_gemma_prefixes() -> None:
    models = ["qwen/qwen3-27b", "text-embedding-nomic", "text-embedding-embeddinggemma-300m"]
    assert pick_embedding_model(models) == "text-embedding-embeddinggemma-300m"
    assert pick_embedding_model(["qwen"]) == ""
    assert _embedding_input("embeddinggemma", "x", query=True).startswith("task: search result")
    assert _embedding_input("embeddinggemma", "x", query=False).startswith("title: none")
    assert _embedding_input("nomic", "x", query=True) == "x"


def test_chat_model_auto_pick_skips_embedding_models(monkeypatch) -> None:
    client = OpenAICompatibleClient("http://localhost:1234/v1")
    monkeypatch.setattr(
        client,
        "_request_json",
        lambda *args, **kwargs: {
            "data": [{"id": "text-embedding-embeddinggemma-300m"}, {"id": "qwen/qwen3-27b"}]
        },
    )
    status = client.connect()
    assert status is not None and status.model == "qwen/qwen3-27b"
