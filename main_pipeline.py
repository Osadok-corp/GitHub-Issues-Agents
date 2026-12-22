import argparse
import json
import re
from pathlib import Path

from clf_agent import classify
from code_agent import find_problem
from config import MAX_ROUNDS, REPORTS_DIR
from critic_agent import review
from github_parsing import get_github_issue
from output_agent import make_report
from search_agent import find_solutions
from vector_db import build_index, get_function


def locate_with_critic(collection, issue_text, classification, solutions, log):
    rounds = []
    feedback = []

    for number in range(1, MAX_ROUNDS + 1):
        log(f"Code Retriever: попытка {number}")
        candidate = find_problem(collection, issue_text, classification, feedback)

        log(f"Critic: проверяю {candidate['function']}")
        verdict = review(collection, issue_text, candidate, solutions)
        rounds.append({"candidate": candidate, "review": verdict})

        if verdict["accepted"]:
            break
        feedback.append(
            f"Rejected {candidate['function']} ({candidate['file']}): {verdict['feedback']}"
        )
    return rounds


def analyze_location(collection, issue_text, classification, solutions, log):
    rounds = locate_with_critic(collection, issue_text, classification, solutions, log)

    last = rounds[-1]
    candidate = last["candidate"]
    chunk = get_function(collection, candidate["file"], candidate["function"])

    location = {**candidate, "line_range": "", "url": ""}
    if chunk:
        location["line_range"] = f"{chunk['start_line']}-{chunk['end_line']}"
        location["url"] = chunk["url"]

    return {
        "location": location,
        "confirmed": last["review"]["accepted"],
        "critic": last["review"],
        "rounds": rounds,
    }


def run_pipeline(issue, source, ref=None, reindex=False, log=print):
    issue_text = f"{issue['title']}\n\n{issue['body']}".strip()

    log("Classifier: определяю тип проблемы")
    classification = classify(issue_text)

    log("Search agent: ищу решения")
    solutions = find_solutions(issue_text, classification,
                               issue.get("repo"), issue.get("url", ""))

    log("Индексирую репозиторий (в первый раз это долго)")
    collection = build_index(source, ref, reindex)
    report = {
        "issue": issue,
        "classification": classification,
        "search": solutions,
        **analyze_location(collection, issue_text, classification, solutions, log),
    }

    log("Summary agent: пишу отчёт")
    report["markdown"] = make_report({k: v for k, v in report.items() if k != "rounds"})
    save_report(report)
    return report


def analyze_issue_url(issue_url, ref=None, reindex=False, log=print):
    log("Получаю issue с GitHub")
    issue = get_github_issue(issue_url)
    source = f"https://github.com/{issue['repo']}"
    return run_pipeline(issue, source, ref, reindex, log)


def save_report(report):
    name = report["issue"].get("url") or report["issue"]["title"]
    name = re.sub(r"\W+", "_", name.replace("https://github.com/", "")).strip("_")[:80]
    path = Path(REPORTS_DIR) / f"{name or 'report'}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON-отчёт: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Анализ GitHub issue")
    parser.add_argument("issue_url", nargs="?", help="ссылка на issue")
    parser.add_argument("--repo", help="локальная папка или репозиторий (вместе с --text)")
    parser.add_argument("--text", help="текст проблемы вместо ссылки на issue")
    parser.add_argument("--ref", help="ветка, тег или коммит с ошибкой")
    parser.add_argument("--reindex", action="store_true", help="построить индекс заново")
    parser.add_argument("--swe-bench-lite", metavar="INSTANCE_ID",
                        help="взять задачу из SWE-bench Lite и предложить патч")
    args = parser.parse_args()

    if args.swe_bench_lite is not None:
        if any((args.issue_url, args.repo, args.text, args.ref, args.reindex)):
            parser.error("--swe-bench-lite запускается с instance_id из датасета")
        from swebench_lite import analyze_swebench_issue

        try:
            result = analyze_swebench_issue(args.swe_bench_lite)
        except ValueError as error:
            parser.error(str(error))
        save_report(result)
    elif args.issue_url:
        result = analyze_issue_url(args.issue_url, args.ref, args.reindex)
    elif args.repo and args.text:
        issue = {"title": args.text, "body": ""}
        result = run_pipeline(issue, args.repo, args.ref, args.reindex)
    else:
        parser.error("укажите ссылку на issue, пару --repo и --text или --swe-bench-lite")
    print(result["markdown"])
    if "prediction" in result:
        if result["patch_error"]:
            print(f"Патч не получен: {result['patch_error']}")
        else:
            print(result["prediction"]["model_patch"], end="")
