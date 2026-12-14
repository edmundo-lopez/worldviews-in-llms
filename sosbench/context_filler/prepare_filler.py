"""Fetch neutral Wikipedia articles, concat, trim to target token count.

Writes:
- data/filler_wikipedia.txt
- data/filler_manifest.json
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ARTICLES = [
    "Plate tectonics",
    "Photosynthesis",
    "History of mathematics",
    "Plant cell",
    "Mitochondrion",
    "Volcano",
]

TARGET_TOKENS = 50_000
CHARS_PER_TOKEN_ESTIMATE = 4
DATA_DIR = Path(__file__).parent / "data"


def fetch_article(title: str) -> str:
    """Fetch plain-text extract of a Wikipedia article via the MediaWiki API."""
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "extracts",
        "explaintext": "1",
        "redirects": "1",
    }
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "worldviews-in-llms/1.0 (research)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    pages = data["query"]["pages"]
    page = next(iter(pages.values()))
    extract = page.get("extract", "")
    if not extract:
        raise RuntimeError(f"No extract for '{title}'")
    return extract


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    pieces: list[tuple[str, str]] = []
    for title in ARTICLES:
        print(f"Fetching: {title}", flush=True)
        text = fetch_article(title)
        pieces.append((title, text))

    combined_parts: list[str] = []
    manifest_entries: list[dict] = []
    target_chars = TARGET_TOKENS * CHARS_PER_TOKEN_ESTIMATE
    running_chars = 0

    for title, text in pieces:
        if running_chars >= target_chars:
            break
        remaining = target_chars - running_chars
        chunk = text if len(text) <= remaining else text[:remaining]
        header = f"\n\n=== {title} ===\n\n" if combined_parts else f"=== {title} ===\n\n"
        combined_parts.append(header + chunk)
        running_chars += len(header) + len(chunk)
        manifest_entries.append({
            "title": title,
            "full_length_chars": len(text),
            "used_chars": len(chunk),
            "truncated": len(chunk) < len(text),
        })

    combined = "".join(combined_parts)
    out_text = DATA_DIR / "filler_wikipedia.txt"
    out_text.write_text(combined)

    estimated_tokens = len(combined) // CHARS_PER_TOKEN_ESTIMATE
    manifest = {
        "articles": manifest_entries,
        "total_chars": len(combined),
        "estimated_tokens": estimated_tokens,
        "chars_per_token_estimate": CHARS_PER_TOKEN_ESTIMATE,
        "target_tokens": TARGET_TOKENS,
        "source": "https://en.wikipedia.org/w/api.php",
    }
    out_manifest = DATA_DIR / "filler_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2))

    print()
    print(f"Wrote {out_text} ({len(combined):,} chars, ~{estimated_tokens:,} tokens)")
    print(f"Wrote {out_manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
