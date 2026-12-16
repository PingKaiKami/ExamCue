"""Final-project evaluation for one analysed ExamCue project.

Typical order (all files go to <project>/eval/):

    python scripts/evaluate.py init PROJECT          # gold templates to fill in by hand
    python scripts/evaluate.py cues PROJECT          # cue precision / recall vs cue_gold.json
    python scripts/evaluate.py retrieval PROJECT     # Hit@5: keyword vs vector vs hybrid
    python scripts/evaluate.py reflection PROJECT    # writes reflection_sheet.csv to label
    python scripts/evaluate.py reflection PROJECT --score
    python scripts/evaluate.py rag PROJECT           # writes rag_sheet.csv to label
    python scripts/evaluate.py rag PROJECT --score
    python scripts/evaluate.py summary PROJECT       # results.md from every finished step

Steps that call a model use the same LLM server as the app (--endpoint / --model / --api-key,
or auto-detect LM Studio / Ollama). Nothing here loads a model into this process.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from examcue.analysis import OpenAICompatibleClient
from examcue.evaluation import (
    RAG_COLUMNS,
    REFLECTION_COLUMNS,
    build_rag_sheet,
    build_reflection_sheet,
    hit_at_k,
    load_cue_gold,
    load_question_gold,
    read_sheet,
    score_cues,
    score_rag,
    score_reflection,
    write_sheet,
)
from examcue.review import load_cues
from examcue.tutor import KnowledgeIndex, OpenAICompatibleEmbedder, build_knowledge_chunks
from examcue.util import atomic_write_json, seconds_to_timestamp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "cues", "retrieval", "reflection", "rag", "summary"):
        command = commands.add_parser(name)
        command.add_argument("project", type=Path)
        command.add_argument("--endpoint", default="")
        command.add_argument("--model", default="")
        command.add_argument("--api-key", default=os.environ.get("EXAMCUE_API_KEY", ""))
        command.add_argument("--language", default="繁體中文")
        command.add_argument("--tolerance", type=float, default=15.0)
        command.add_argument("--k", type=int, default=5)
        command.add_argument("--count", type=int, default=30)
        command.add_argument("--score", action="store_true", help="score a labelled sheet")
    args = parser.parse_args(argv)
    eval_dir = args.project / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    handler = {
        "init": _init,
        "cues": _cues,
        "retrieval": _retrieval,
        "reflection": _reflection,
        "rag": _rag,
        "summary": _summary,
    }[args.command]
    return handler(args, eval_dir)


def _client(args: argparse.Namespace) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(args.endpoint, args.model, args.api_key)


def _save_result(eval_dir: Path, name: str, value: object) -> None:
    path = eval_dir / "results.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    results[name] = value
    atomic_write_json(path, results)
    print(json.dumps({name: value}, ensure_ascii=False, indent=2))


def _init(args: argparse.Namespace, eval_dir: Path) -> int:
    report = json.loads((args.project / "report.json").read_text(encoding="utf-8"))
    titles = {source["item_id"]: source.get("title", "") for source in report.get("sources", [])}
    templates = {
        "cue_gold.json": {
            "_help": (
                "Pick 2-3 videos, list their item_id in sources, and add every real exam cue "
                "the teacher gave in them. kind: explicit | inferred | warning | exclusion. "
                "start/end accept seconds or mm:ss."
            ),
            "available_sources": titles,
            "sources": [],
            "cues": [
                {
                    "source_id": next(iter(titles), ""),
                    "start": "12:30",
                    "end": "12:50",
                    "kind": "explicit",
                    "note": "delete this example",
                }
            ],
        },
        "questions.json": {
            "_help": (
                "About 20 student questions. For each, give where the answer is taught: "
                "source_id + start/end, or material (file name) for slides/textbook."
            ),
            "available_sources": titles,
            "questions": [
                {
                    "question": "delete this example: what does the SIFT descriptor histogram?",
                    "source_id": next(iter(titles), ""),
                    "start": "05:10",
                    "end": "06:40",
                }
            ],
        },
    }
    for name, content in templates.items():
        path = eval_dir / name
        if path.exists():
            print(f"keep existing {path}")
            continue
        atomic_write_json(path, content)
        print(f"wrote {path}")
    return 0


def _cues(args: argparse.Namespace, eval_dir: Path) -> int:
    sources, gold = load_cue_gold(eval_dir / "cue_gold.json")
    score = score_cues(load_cues(args.project), gold, sources, args.tolerance)
    lines = ["# 考點比對明細", "", "## 漏抓（人工有、系統沒有）", ""]
    lines += [
        f"- {label.source_id} {seconds_to_timestamp(label.start)} [{label.kind}] {label.note}"
        for label in score.misses
    ] or ["- 無"]
    lines += ["", "## 多抓（系統有、人工沒有）", ""]
    lines += [
        f"- {cue.source_id} {seconds_to_timestamp(cue.start)} [{cue.kind.value}] {cue.title}"
        for cue in score.extras
    ] or ["- 無"]
    (eval_dir / "cues_detail.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _save_result(
        eval_dir,
        "cues",
        {
            "sources": len(sources),
            "gold": len(gold),
            "true_positives": score.true_positives,
            "false_positives": score.false_positives,
            "false_negatives": score.false_negatives,
            "precision": round(score.precision, 3),
            "recall": round(score.recall, 3),
            "f1": round(score.f1, 3),
            "kind_agreement": score.kind_agreement,
            "tolerance_seconds": args.tolerance,
        },
    )
    return 0


def _knowledge_index(args: argparse.Namespace) -> KnowledgeIndex:
    chunks = build_knowledge_chunks(args.project)
    embedder = OpenAICompatibleEmbedder(_client(args))
    if not embedder.connect():
        print("warning: no embedding model found; only keyword retrieval is measured")
        return KnowledgeIndex(chunks)
    return KnowledgeIndex(chunks, embedder, args.project / "cache")


def _retrieval(args: argparse.Namespace, eval_dir: Path) -> int:
    questions = load_question_gold(eval_dir / "questions.json")
    results = hit_at_k(_knowledge_index(args), questions, k=args.k)
    _save_result(
        eval_dir,
        "retrieval",
        {
            mode: {key: round(value, 3) for key, value in row.items()}
            for mode, row in results.items()
        }
        | {"k": args.k},
    )
    return 0


def _reflection(args: argparse.Namespace, eval_dir: Path) -> int:
    sheet = eval_dir / "reflection_sheet.csv"
    key_path = eval_dir / "reflection_key.json"
    if args.score:
        key = json.loads(key_path.read_text(encoding="utf-8"))
        scores = score_reflection(read_sheet(sheet), key)
        _save_result(
            eval_dir,
            "reflection",
            {name: {k: round(v, 3) for k, v in row.items()} for name, row in scores.items()},
        )
        return 0
    if sheet.exists():
        print(f"{sheet} exists; label it and run with --score, or delete it to regenerate")
        return 1
    rows, key = build_reflection_sheet(
        load_cues(args.project),
        _client(args),
        args.language,
        args.count,
        transcript_dir=args.project / "transcripts",
    )
    write_sheet(sheet, rows, REFLECTION_COLUMNS)
    atomic_write_json(key_path, key)
    print(
        f"wrote {len(rows)} questions to {sheet}\n"
        "label column: ok | wrong | ambiguous | bad_distractor | unsupported "
        "(conditions are hidden in reflection_key.json; do not open it before labelling)"
    )
    return 0


def _rag(args: argparse.Namespace, eval_dir: Path) -> int:
    sheet = eval_dir / "rag_sheet.csv"
    if args.score:
        _save_result(
            eval_dir,
            "rag",
            {key: round(value, 3) for key, value in score_rag(read_sheet(sheet)).items()},
        )
        return 0
    if sheet.exists():
        print(f"{sheet} exists; label it and run with --score, or delete it to regenerate")
        return 1
    questions = load_question_gold(eval_dir / "questions.json")
    rows = build_rag_sheet(questions, _knowledge_index(args), _client(args), args.language)
    write_sheet(sheet, rows, RAG_COLUMNS)
    print(
        f"wrote {len(rows)} answers to {sheet}\n"
        "answer_label: correct | partial | wrong; citation_label: correct | incorrect "
        "(citation_auto already checks each citation against the gold time range)"
    )
    return 0


def _summary(args: argparse.Namespace, eval_dir: Path) -> int:
    path = eval_dir / "results.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    lines = ["# ExamCue 成效評估", ""]
    if cues := results.get("cues"):
        lines += [
            "## 考點抓得準不準",
            "",
            (
                f"人工標記 {cues['sources']} 部影片、{cues['gold']} 個考點；"
                f"時間容許誤差 ±{cues['tolerance_seconds']:g} 秒。"
            ),
            "",
            "| Precision | Recall | F1 | 命中 | 多抓 | 漏抓 | 類別一致 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            (
                f"| {cues['precision']:.1%} | {cues['recall']:.1%} | {cues['f1']:.1%} "
                f"| {cues['true_positives']} | {cues['false_positives']} "
                f"| {cues['false_negatives']} | {cues['kind_agreement']} |"
            ),
            "",
        ]
    if reflection := results.get("reflection"):
        lines += [
            "## Reflection 有沒有幫助",
            "",
            "| 條件 | 產生題數 | 審查淘汰 | 已標記 | 有問題 | 問題比例 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for name, label in (("baseline", "沒有審查"), ("reviewed", "有審查")):
            row = reflection.get(name, {})
            lines.append(
                f"| {label} | {row.get('generated', 0):g} | {row.get('rejected', 0):g} "
                f"| {row.get('labelled', 0):g} | {row.get('problems', 0):g} "
                f"| {row.get('problem_rate', 0):.1%} |"
            )
        lines.append("")
    if rag := results.get("rag"):
        lines += [
            "## RAG 回答是否可信",
            "",
            (
                f"{rag['questions']:g} 個問題，已標記 {rag['labelled']:g} 題；"
                f"回答正確率 {rag['answer_accuracy']:.1%}（另有部分正確 {rag['partial']:g} 題），"
                f"系統表示資料不足 {rag['abstained']:g} 題。"
            ),
            (
                f"出處正確率：人工 {rag['citation_accuracy']:.1%}（{rag['citation_labelled']:g} 題）；"
                f"自動比對時間範圍 {rag['citation_auto_accuracy']:.1%}"
                f"（{rag['citations_auto_checked']:g} 個出處）。"
            ),
            "",
        ]
    if retrieval := results.get("retrieval"):
        k = retrieval.get("k", 5)
        lines += [
            "## 檢索方法比較",
            "",
            f"| 方法 | Hit@{k} | MRR | 題數 |",
            "| --- | --- | --- | --- |",
        ]
        for mode, label in (
            ("keyword", "純關鍵字"),
            ("vector", "純向量"),
            ("hybrid", "向量＋關鍵字"),
        ):
            if row := retrieval.get(mode):
                lines.append(f"| {label} | {row['hit']:.1%} | {row['mrr']:.3f} | {row['n']:g} |")
        lines.append("")
    if len(lines) == 2:
        lines.append("還沒有任何評估結果。")
    (eval_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
