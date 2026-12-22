import json
import os
import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict


DATASET = "princeton-nlp/SWE-bench_Lite"


class IssueInstance(TypedDict):
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str


@lru_cache(maxsize=1)
def _load_dataset():
    from datasets import load_dataset

    return load_dataset(DATASET, split="test")


def load_instances(repos=None, limit=None, instance_ids=None):
    instances = sorted(
        (row for row in _load_dataset()
         if (repos is None or row["repo"] in repos)
         and (instance_ids is None or row["instance_id"] in instance_ids)),
        key=lambda row: (row["repo"], row["instance_id"]),
    )
    if instance_ids is not None:
        missing = set(instance_ids) - {row["instance_id"] for row in instances}
        if missing:
            raise ValueError(f"Задачи SWE-bench Lite не найдены: {', '.join(sorted(missing))}")
    return instances[:limit] if limit is not None else instances


def issue_instance(row) -> IssueInstance:
    return IssueInstance(
        instance_id=row["instance_id"],
        repo=row["repo"],
        base_commit=row["base_commit"],
        problem_statement=row["problem_statement"],
    )


def run_git(folder, *args, input_bytes=None, timeout=30):
    # Keep local Git filters and line-ending settings out of benchmark snapshots.
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
           "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(
        ["git", "-C", str(folder), "-c", "core.autocrlf=false",
         "-c", "core.symlinks=false", *args],
        input=input_bytes, capture_output=True, timeout=timeout, env=env,
    )


@contextmanager
def checkout(instance: IssueInstance) -> Iterator[Path]:
    repo, commit = instance["repo"], instance["base_commit"]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*/[a-zA-Z0-9][a-zA-Z0-9_.-]*", repo):
        raise ValueError(f"Некорректный репозиторий SWE-bench Lite: {repo}")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Некорректный base_commit: {commit}")

    with TemporaryDirectory(prefix="swe-bench-lite-") as directory:
        folder = Path(directory)
        commands = (
            ("init", "--quiet", "--template="),
            ("fetch", "--quiet", "--depth=1", "--no-tags",
             f"https://github.com/{repo}.git", commit),
            ("checkout", "--quiet", "--detach", commit),
        )
        for args in commands:
            result = run_git(folder, *args, timeout=300)
            if result.returncode:
                error = result.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"git {args[0]} ({repo}@{commit}): {error}")
        yield folder


def make_prediction(instance: IssueInstance, patch=""):
    from config import LLM_MODEL

    return {
        "instance_id": instance["instance_id"],
        "model_name_or_path": LLM_MODEL,
        "model_patch": patch,
    }


def prediction_jsonl(prediction):
    return json.dumps(prediction, ensure_ascii=False) + "\n"


def solve_instance(instance: IssueInstance, *, include_summary=True, log=print):
    from clf_agent import classify
    from main_pipeline import analyze_location
    from patch_agent import generate_patch
    from vector_db import build_index, get_client

    issue_text = instance["problem_statement"]
    log(f"Получаю {instance['repo']} на коммите {instance['base_commit']}")
    with checkout(instance) as folder:
        log("Classifier: определяю тип проблемы")
        classification = classify(issue_text)
        log("Индексирую исходный снимок репозитория")
        collection = build_index(str(folder), instance["base_commit"])
        try:
            solutions = {"source": "none", "solutions": []}
            analysis = analyze_location(collection, issue_text, classification, solutions, log)
            log("Patch agent: готовлю и проверяю diff")
            patch, patch_error = generate_patch(
                folder, instance["base_commit"], collection, issue_text,
                analysis["location"], analysis["critic"], log,
            )
        finally:
            get_client().delete_collection(collection.name)

    report = {
        "issue": {"title": instance["instance_id"], "body": issue_text, "repo": instance["repo"]},
        "classification": classification,
        "search": solutions,
        **analysis,
        "swe_bench": {"dataset": DATASET, "base_commit": instance["base_commit"]},
        "prediction": make_prediction(instance, patch),
        "patch_error": patch_error,
    }
    if include_summary:
        from output_agent import make_report

        log("Summary agent: пишу отчёт")
        report["markdown"] = make_report({
            key: report[key] for key in ("issue", "classification", "search",
                                         "location", "confirmed", "critic")
        })
    return report


def analyze_swebench_issue(instance_id, *, log=print):
    instance_id = instance_id.strip()
    if not instance_id:
        raise ValueError("Укажите instance_id задачи SWE-bench Lite.")
    log(f"Загружаю {instance_id} из SWE-bench Lite")
    row, = load_instances(instance_ids={instance_id})
    return solve_instance(issue_instance(row), log=log)
