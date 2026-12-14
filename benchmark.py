import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from config import EMBED_MODEL, LLM_MODEL
from vector_db import build_index, chunk_python_source, get_client, search

REPOS_DIR = Path("bench_repos")
DEFAULT_REPOS = ["psf/requests", "pallets/flask", "pylint-dev/pylint", "pytest-dev/pytest"]


def load_instances(repos, limit):
    from datasets import load_dataset

    data = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    instances = sorted((x for x in data if x["repo"] in repos),
                       key=lambda x: (x["repo"], x["instance_id"]))
    return instances[:limit] if limit else instances


def git(folder, *args):
    subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True)


def checkout(repo, commit):
    folder = REPOS_DIR / repo.replace("/", "__")
    if not folder.exists():
        print(f"Клонирую {repo}...")
        REPOS_DIR.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", f"https://github.com/{repo}.git", str(folder)],
                       check=True)
    git(folder, "checkout", "--force", commit)
    return folder


def changed_lines(patch):
    changes = {}
    path, line = None, 0
    old_left = new_left = 0
    for row in patch.split("\n"):
        if old_left <= 0 and new_left <= 0:
            if row.startswith("--- "):
                path = row[6:] if row.startswith("--- a/") else None
            header = re.match(r"@@ -(\d+)(?:,(\d+))? \+\d+(?:,(\d+))? @@", row)
            if header:
                line = int(header.group(1))
                old_left = int(header.group(2) or 1)
                new_left = int(header.group(3) or 1)
            continue

        if row.startswith("-"):
            if path:
                changes.setdefault(path, set()).add(line)
            line += 1
            old_left -= 1
        elif row.startswith("+"):
            if path and row[1:].strip():
                changes.setdefault(path, set()).add(max(line - 1, 1))
            new_left -= 1
        elif not row.startswith("\\"):
            line += 1
            old_left -= 1
            new_left -= 1
    return changes


def gold_answers(folder, patch):
    gold = set()
    for path, lines in changed_lines(patch).items():
        file = folder / path
        if not path.endswith(".py") or not file.exists():
            continue
        source = file.read_text(encoding="utf-8", errors="replace")
        for chunk in chunk_python_source(source, path):
            meta = chunk["metadata"]
            if any(meta["start_line"] <= n <= meta["end_line"] for n in lines):
                gold.add((path, meta["name"]))
    return gold


def ranking_metrics(ranked, gold, ks=(1, 5, 10)):
    result = {}
    for k in ks:
        found = gold & set(ranked[:k])
        result[f"Acc@{k}"] = float(found == gold)
        result[f"Recall@{k}"] = len(found) / len(gold)
    places = [i for i, item in enumerate(ranked, start=1) if item in gold]
    result["MRR"] = 1 / places[0] if places else 0.0
    return result


def evaluate_search(collection, instance, gold):
    hits = search(collection, instance["problem_statement"], n_results=50)
    functions = [(h["file"], h["name"]) for h in hits]
    files = list(dict.fromkeys(h["file"] for h in hits))
    gold_files = {file for file, _ in gold}

    result = {}
    for name, value in ranking_metrics(functions, gold).items():
        result[f"function {name}"] = value
    for name, value in ranking_metrics(files, gold_files).items():
        result[f"file {name}"] = value
    return result


def evaluate_agents(collection, instance, gold):
    from langchain_core.callbacks import get_usage_metadata_callback

    from clf_agent import classify
    from main_pipeline import locate_with_critic

    start = time.time()
    with get_usage_metadata_callback() as usage:
        text = instance["problem_statement"]
        no_solutions = {"source": "none", "solutions": []}
        rounds = locate_with_critic(collection, text, classify(text), no_solutions, print)

    first = rounds[0]["candidate"]
    final = rounds[-1]["candidate"]
    gold_files = {file for file, _ in gold}
    confirmed = rounds[-1]["review"]["accepted"]
    final_ok = (final["file"], final["function"]) in gold
    return {
        "without critic: function": float((first["file"], first["function"]) in gold),
        "without critic: file": float(first["file"] in gold_files),
        "with critic: function": float(final_ok),
        "with critic: file": float(final["file"] in gold_files),
        "confirmed": float(confirmed),
        "confirmed and correct": float(confirmed and final_ok),
        "rounds": len(rounds),
        "tokens": sum(u["total_tokens"] for u in usage.usage_metadata.values()),
        "seconds": time.time() - start,
    }


def print_summary(rows, failed):
    if not rows:
        print("Нет ни одного посчитанного примера.")
        return
    print(f"\nПримеров: {len(rows)}, с ошибкой запуска: {failed}")
    print(f"Эмбеддинги: {EMBED_MODEL}, LLM: {LLM_MODEL}")
    for name in rows[0]["metrics"]:
        mean = sum(r["metrics"][name] for r in rows) / len(rows)
        print(f"  {name:28} {mean:.2f}")

    confirmed = sum(r["metrics"].get("confirmed", 0) for r in rows)
    if confirmed:
        right = sum(r["metrics"]["confirmed and correct"] for r in rows)
        print(f"  Точность среди подтверждённых критиком: {right / confirmed:.2f}")


def main():
    parser = argparse.ArgumentParser(description="SWE-bench Lite")
    parser.add_argument("--repos", nargs="+", default=DEFAULT_REPOS)
    parser.add_argument("--limit", type=int, help="взять только первые N задач")
    parser.add_argument("--full", action="store_true", help="оценивать агентов")
    args = parser.parse_args()

    instances = load_instances(args.repos, args.limit)
    print(f"Задач: {len(instances)}")

    output = Path("benchmark_full.jsonl" if args.full else "benchmark_search.jsonl")
    cache = {}
    rows, failed, skipped = [], 0, 0

    with output.open("w", encoding="utf-8") as log:
        for number, instance in enumerate(instances, start=1):
            print(f"[{number}/{len(instances)}] {instance['instance_id']}")
            try:
                folder = checkout(instance["repo"], instance["base_commit"])
                gold = gold_answers(folder, instance["patch"])
                if not gold:
                    skipped += 1
                    continue
                collection = build_index(str(folder), instance["base_commit"], cache=cache)
                evaluate = evaluate_agents if args.full else evaluate_search
                row = {"id": instance["instance_id"], "gold": sorted(gold),
                       "metrics": evaluate(collection, instance, gold)}
                get_client().delete_collection(collection.name)
                rows.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
            except Exception as error:
                print(f"  ошибка: {error}")
                failed += 1

    print_summary(rows, failed)
    print(f"Пропущено (в патче нет функций): {skipped}. Подробности: {output}")


if __name__ == "__main__":
    main()