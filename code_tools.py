from langchain.tools import tool

from vector_db import find_usages, get_function, search


def format_chunks(chunks):
    if not chunks:
        return "Nothing found."
    return "\n\n---\n\n".join(
        f"{c['file']}:{c['start_line']}-{c['end_line']} ({c['name']})\n{c['code']}"
        for c in chunks
    )


def make_code_tools(collection):
    done_queries = set()

    @tool
    def search_code(query: str) -> str:
        """Search the repository's source code by meaning. Returns the most relevant functions."""
        print(f"  [search_code] {query}")
        if query.lower() in done_queries:
            return "You already made this search. Use its results and give your answer."
        done_queries.add(query.lower())
        return format_chunks(search(collection, query))

    @tool
    def read_function(file: str, function: str) -> str:
        """Read one function by exact file path and name (use 'Class.method' for methods)."""
        print(f"  [read_function] {file} :: {function}")
        chunk = get_function(collection, file, function)
        return format_chunks([chunk] if chunk else [])

    @tool
    def find_callers(function: str) -> str:
        """Find code that calls the given function. Helps to check where bad data comes from."""
        print(f"  [find_callers] {function}")
        return format_chunks(find_usages(collection, function))

    return [search_code, read_function, find_callers]