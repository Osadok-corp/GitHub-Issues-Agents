import argparse
import json
import time

from config import EMBED_MODEL
from vector_db import build_index, search


def rank_of(hits, case):
    for place, hit in enumerate(hits, start=1):
        if hit["file"] == case["file"] and hit["name"] == case["function"]:
            return place
    return 0


def evaluate_search(cases):
    ranks = []
    indexes = {}
    for case in cases:
        key = (case["repo"], case.get("ref"))
        if key not in indexes:
            indexes[key] = build_index(*key)
        collection = indexes[key]
        rank = rank_of(search(collection, f"{case['title']}\n{case['body']}"), case)
        ranks.append(rank)
        print(f"  место {rank or '-'}: {case['title']}")

    total = len(ranks)
    print(f"\nМодель: {EMBED_MODEL}, примеров: {total}")
    print(f"hit@1 = {sum(r == 1 for r in ranks) / total:.2f}")
    print(f"hit@5 = {sum(r > 0 for r in ranks) / total:.2f}")
    print(f"MRR   = {sum(1 / r for r in ranks if r) / total:.2f}")


def evaluate_pipeline(cases):
    from main_pipeline import run_pipeline

    first, final, confirmed, rounds, seconds, failed = 0, 0, 0, 0, 0.0, 0
    for case in cases:
        start = time.time()
        try:
            report = run_pipeline({"title": case["title"], "body": case["body"]},
                                  case["repo"], case.get("ref"))
        except Exception as error:
            print(f"  ошибка на примере '{case['title']}': {error}")
            failed += 1
            continue
        seconds += time.time() - start

        expected = (case["file"], case["function"])
        first_answer = report["rounds"][0]["candidate"]
        answer = report["location"]
        first += (first_answer["file"], first_answer["function"]) == expected
        final += (answer["file"], answer["function"]) == expected
        confirmed += report["confirmed"]
        rounds += len(report["rounds"])

    total = len(cases) - failed
    print(f"\nПримеров: {total}, с ошибкой запуска: {failed}")
    if not total:
        return
    print(f"Точность без критика (первый ответ): {first / total:.2f}")
    print(f"Точность с критиком (итоговый ответ): {final / total:.2f}")
    print(f"Подтверждено критиком: {confirmed / total:.2f}")
    print(f"Среднее число раундов: {rounds / total:.2f}")
    print(f"Среднее время, с: {seconds / total:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Метрики")
    parser.add_argument("--full", action="store_true", help="прогнать весь пайплайн")
    parser.add_argument("--cases", default="demo_issues.json", help="файл с примерами")
    args = parser.parse_args()

    with open(args.cases, encoding="utf-8") as file:
        all_cases = json.load(file)

    if args.full:
        evaluate_pipeline(all_cases)
    else:
        evaluate_search(all_cases)