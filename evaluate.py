"""Сравнение методов: python evaluate.py -> таблица метрик и выдача по каждому вопросу."""
import json
from pathlib import Path

import numpy as np

from corpus import load_sections
from search import Searcher

HERE = Path(__file__).parent
FULL = "Structure-aware (+ подъём к родителю)"
TYPES = ["local", "hierarchical", "cross-reference"]


def check_questions(questions, sections):
    for q in questions:
        first, *rest = q["gold"]
        assert all(g in sections for g in q["gold"]), q
        if q["type"] == "local":
            assert not rest, q
        elif q["type"] == "hierarchical":
            assert rest and all(g.startswith(first + ".") for g in rest), q
        else:
            assert rest and all(g in sections[first].refs for g in rest), q
    assert all(sum(q["type"] == t for q in questions) >= 10 for t in TYPES)


def hit_at_5(result, gold):
    return float(any(sid in gold for sid in result[:5]))


def rr_at_10(result, gold):
    return next((1 / rank for rank, sid in enumerate(result[:10], 1) if sid in gold), 0.0)


def main():
    sections = load_sections()
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    check_questions(questions, sections)
    searcher = Searcher(sections)
    methods = {"Baseline": searcher.baseline,
               "Чанки по разделам": searcher.section_chunks_only,
               "+ оценка раздела по сумме чанков": lambda q: searcher.structure_aware(q, lift=False),
               FULL: searcher.structure_aware}
    print(f"Разделов: {len(sections)}, чанков: baseline {len(searcher.flat[1])}, "
          f"structure-aware {len(searcher.tree[1])}, вопросов: {len(questions)}\n")

    for q in questions:
        q["results"] = {name: search(q["question"]) for name, search in methods.items()}
    metrics = {name: np.array([[hit_at_5(q["results"][name], q["gold"]),
                                rr_at_10(q["results"][name], q["gold"])] for q in questions])
               for name in methods}

    lines = ["| Метод | Метрика | Все | " + " | ".join(TYPES) + " |", "|---|---|---|---|---|---|"]
    masks = [np.ones(len(questions), bool)] + [np.array([q["type"] == t for q in questions]) for t in TYPES]
    for name, values in metrics.items():
        for col, metric in enumerate(["Hit@5", "MRR@10"]):
            cells = " | ".join(f"{values[m, col].mean():.3f}" for m in masks)
            lines.append(f"| {name} | {metric} | {cells} |")

    # бутсрапинг
    diff = metrics[FULL][:, 1] - metrics["Baseline"][:, 1]
    samples = np.random.default_rng(0).choice(diff, (10_000, len(diff))).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    lines += ["", f"Разница MRR@10 (structure-aware − baseline): {diff.mean():+.3f}, "
                  f"95% интервал [{low:+.3f}; {high:+.3f}]"]

    print("\n".join(lines) + "\n")
    print("RR@10 по вопросам (baseline / structure-aware):")
    for i, q in enumerate(questions):
        print(f"  {q['id']}  {metrics['Baseline'][i, 1]:.2f} / {metrics[FULL][i, 1]:.2f}  {q['question']}")

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "rankings.json").write_text(json.dumps(questions, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
