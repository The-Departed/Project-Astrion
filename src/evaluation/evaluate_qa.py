"""
Scores question answering on qa_benchmark.json, starting from object boxes.

    python src/evaluation/evaluate_qa.py            # symbolic reasoner, offline
    python src/evaluation/evaluate_qa.py --llm      # Gemini + Neo4j, as configured in .env

The benchmark is small and hand-written: it catches regressions, it does not measure
accuracy on unseen questions.
"""
import argparse
import json
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

BASE_DIR = Path(__file__).resolve().parents[2]
for _path in (BASE_DIR, BASE_DIR / "src" / "scene-graph" / "scene-graph-construction"):
    if str(_path) not in sys.path:
        sys.path.append(str(_path))

from geometry_relations import infer_geometric_relations  # noqa: E402
from src.reasoning.qa_engine import QAEngine  # noqa: E402

BENCHMARK = Path(__file__).with_name("qa_benchmark.json")


def scene_graph(scene: dict) -> dict:
    objects = [SimpleNamespace(label=name, bbox=box) for name, box in scene["objects"].items()]
    triplets = [{"subject": objects[i].label, "predicate": predicate, "object": objects[j].label,
                 "bbox_subject": objects[i].bbox, "bbox_object": objects[j].bbox, "confidence": score}
                for i, j, predicate, score in infer_geometric_relations(objects)]
    triplets += [{"subject": s, "predicate": p, "object": o, "confidence": 1.0, "inferred": True}
                 for s, p, o in scene.get("knowledge", [])]
    return {"triplets": triplets, "events": scene.get("events", [])}


def is_correct(answer: str, item: dict) -> bool:
    def contains(option: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(option)}", answer.lower()) is not None

    return (all(any(contains(option) for option in group.split("|")) for group in item["expect"])
            and not any(contains(word) for word in item.get("reject", [])))


def evaluate(use_llm: bool = False) -> dict:
    rows = []
    for scene in json.loads(BENCHMARK.read_text(encoding="utf-8"))["scenes"]:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scene.json"
            path.write_text(json.dumps(scene_graph(scene)), encoding="utf-8")
            engine = QAEngine(str(path)) if use_llm else QAEngine(str(path), api_key="")
            for item in scene["questions"]:
                result = engine.explain(item["q"])
                rows.append({"scene": scene["name"], "type": item["type"], "question": item["q"],
                             "answer": result.answer, "method": result.method,
                             "correct": is_correct(result.answer, item)})
            engine.close()
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["type"]].append(row["correct"])
    return {"total": len(rows), "correct": sum(r["correct"] for r in rows),
            "by_type": {t: f"{sum(c)}/{len(c)}" for t, c in sorted(by_type.items())}, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", action="store_true", help="Use Gemini and Neo4j")
    args = parser.parse_args()
    report = evaluate(args.llm)
    for row in report["rows"]:
        print(f"{'ok  ' if row['correct'] else 'FAIL'} [{row['type']}] {row['question']} -> {row['answer']}")
    print(f"\n{report['correct']}/{report['total']} correct, by type: {report['by_type']}")
