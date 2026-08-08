"""
tools/web_search.py

A web search tool backed by DuckDuckGo via the `ddgs` package. No API key
required, which keeps the demo runnable with just a Groq key.
"""

from __future__ import annotations

from core.tools import Tool


def web_search(query: str, max_results: int = 5) -> str:
    try:
        from ddgs import DDGS
    except ImportError:
        return "Error: the 'ddgs' package is not installed. Run: pip install ddgs"

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as e:
        return f"Error: web search failed: {e}"

    if not results:
        return f"No results found for query: {query}"

    lines = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "").strip()
        url = r.get("href", "").strip()
        snippet = r.get("body", "").strip()
        lines.append(f"{i}. {title}\n   URL: {url}\n   {snippet}")
    return "\n".join(lines)


web_search_tool = Tool(
    name="web_search",
    description="Search the web and return the top results (title, URL, snippet) for a query.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The search query."},
            "max_results": {
                "type": "integer",
                "description": "How many results to return (default 5, max ~10).",
            },
        },
        "required": ["query"],
    },
    function=web_search,
)
