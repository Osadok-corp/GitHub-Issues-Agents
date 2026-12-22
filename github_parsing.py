import os
import re

import requests

API = "https://api.github.com"


def github_headers():
    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def github_get(url, params=None):
    response = requests.get(url, params=params, headers=github_headers(), timeout=30)
    response.raise_for_status()
    return response.json()


def get_github_issue(url):
    match = re.match(r"^https?://github\.com/([^/]+)/([^/]+)/issues/(\d+)", url.strip())
    if not match:
        raise ValueError("Нужна ссылка вида https://github.com/owner/repo/issues/123")
    owner, repo, number = match.groups()

    data = github_get(f"{API}/repos/{owner}/{repo}/issues/{number}")
    return {
        "url": data["html_url"],
        "repo": f"{owner}/{repo}",
        "title": data["title"],
        "body": data["body"] or "",
    }


def get_repo_raw_urls(repo_url, ref=None):
    match = re.match(r"^https?://github\.com/([^/]+)/([^/]+)", repo_url.strip())
    if not match:
        raise ValueError("Неверная ссылка на репозиторий GitHub.")
    owner, repo = match.groups()

    if ref is None:
        ref = github_get(f"{API}/repos/{owner}/{repo}")["default_branch"]

    tree = github_get(f"{API}/repos/{owner}/{repo}/git/trees/{ref}", {"recursive": 1})
    if tree.get("truncated"):
        print("Внимание: репозиторий очень большой, GitHub вернул не все файлы.")

    raw_urls = {
        item["path"]: f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{item['path']}"
        for item in tree["tree"]
        if item["type"] == "blob"
    }
    return raw_urls, ref


def parse_code_by_url(raw_url):
    response = requests.get(raw_url, timeout=30)
    response.raise_for_status()
    return response.text