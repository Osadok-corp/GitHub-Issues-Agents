import argparse
import ast
import hashlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from config import DB_PATH, EMBED_MAX_TOKENS, EMBED_MODEL
from github_parsing import get_repo_raw_urls, parse_code_by_url

SKIP_DIRS = {"tests", "test", "docs", "doc", "examples", "benchmarks"}
BATCH_SIZE = 100


@lru_cache
def get_model():
    model = SentenceTransformer(EMBED_MODEL, trust_remote_code=True)
    model.max_seq_length = EMBED_MAX_TOKENS
    return model


@lru_cache
def get_client():
    return chromadb.PersistentClient(path=DB_PATH)


def embed(texts):
    return get_model().encode(texts, batch_size=8, normalize_embeddings=True).tolist()


def embed_cached(texts, cache):
    if cache is None:
        return embed(texts)
    new_texts = [t for t in texts if t not in cache]
    if new_texts:
        cache.update(zip(new_texts, embed(new_texts)))
    return [cache[t] for t in texts]


def collection_name(source, ref):
    key = f"{source.rstrip('/').lower()}|{ref}|{EMBED_MODEL}"
    return "repo_" + hashlib.md5(key.encode()).hexdigest()[:16]


def is_wanted(path):
    return path.endswith(".py") and not SKIP_DIRS & set(path.split("/")[:-1])


def download(url):
    try:
        return parse_code_by_url(url)
    except Exception:
        return None


def load_files_from_github(repo_url, ref=None):
    raw_urls, ref = get_repo_raw_urls(repo_url, ref)
    paths = [p for p in raw_urls if is_wanted(p)]
    print(f"Найдено .py файлов: {len(paths)}. Скачиваю...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        sources = list(pool.map(download, [raw_urls[p] for p in paths]))
    files = {p: s for p, s in zip(paths, sources) if s is not None}
    return files, f"{repo_url.rstrip('/')}/blob/{ref}/"


def load_files_from_folder(folder):
    root = Path(folder)
    if not root.is_dir():
        raise ValueError(f"Папка не найдена: {folder}")
    files = {}
    for path in sorted(root.rglob("*.py")):
        rel_path = path.relative_to(root).as_posix()
        if is_wanted(rel_path):
            files[rel_path] = path.read_text(encoding="utf-8", errors="replace")
    return files


def chunk_python_source(source, rel_path, base_url=""):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    lines = source.split("\n")

    functions = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append((node, node.name))
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions.append((sub, f"{node.name}.{sub.name}"))

    chunks = []
    for node, name in functions:
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        end = node.end_lineno
        code = "\n".join(lines[start - 1:end])
        url = f"{base_url}{rel_path}#L{start}-L{end}" if base_url else ""
        chunks.append({
            "id": f"{rel_path}:{name}:{start}",
            "text": f"# file: {rel_path}\n# function: {name}\n{code}",
            "metadata": {"file": rel_path, "name": name,
                         "start_line": start, "end_line": end, "url": url},
        })
    return chunks


def build_index(source, ref=None, reindex=False, cache=None):
    client = get_client()
    name = collection_name(source, ref)
    existing = [c.name for c in client.list_collections()]

    if name in existing:
        collection = client.get_collection(name)
        if not reindex and source.startswith("http") and collection.count() > 0:
            return collection
        client.delete_collection(name)

    if source.startswith("http"):
        files, base_url = load_files_from_github(source, ref)
    else:
        files, base_url = load_files_from_folder(source), ""

    chunks = []
    for path, text in files.items():
        chunks += chunk_python_source(text, path, base_url)
    if not chunks:
        raise ValueError("В репозитории не нашлось Python-функций для индексации.")

    collection = client.create_collection(name, configuration={"hnsw": {"space": "cosine"}})
    try:
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            collection.add(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                embeddings=embed_cached([c["text"] for c in batch], cache),
                metadatas=[c["metadata"] for c in batch],
            )
            print(f"  в индексе: {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)}")
    except BaseException:
        client.delete_collection(name)
        raise
    return collection


def search(collection, query, n_results=5):
    result = collection.query(query_embeddings=embed([query]), n_results=n_results)
    return [{**meta, "code": doc}
            for doc, meta in zip(result["documents"][0], result["metadatas"][0])]


def get_function(collection, file, name):
    result = collection.get(where={"$and": [{"file": file}, {"name": name}]})
    if not result["ids"]:
        return None
    return {**result["metadatas"][0], "code": result["documents"][0]}


def find_usages(collection, name, limit=8):
    short_name = name.split(".")[-1]
    result = collection.get(where_document={"$contains": short_name + "("}, limit=limit)
    return [{**meta, "code": doc}
            for doc, meta in zip(result["documents"], result["metadatas"])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Индексация и поиск по коду")
    parser.add_argument("command", choices=["index", "search"])
    parser.add_argument("source", help="ссылка на GitHub или локальная папка")
    parser.add_argument("query", nargs="?", default="", help="запрос для search")
    parser.add_argument("--ref", help="ветка, тег или коммит")
    args = parser.parse_args()

    collection = build_index(args.source, args.ref, reindex=args.command == "index")
    if args.command == "index":
        print(f"Фрагментов в индексе: {collection.count()}")
    else:
        for hit in search(collection, args.query):
            print(f"{hit['file']}:{hit['start_line']}-{hit['end_line']}  {hit['name']}")