"""Visual description and image provenance utilities for Knowledge Brain.

Extracts factual context-derived visual descriptions offline while preserving
original alt-text and explicit provenance (`source_alt_text`, `html_figcaption`,
`contextual_metadata`, or `vision_description`). Optional vision-model calls
are strictly opt-in and disabled during default/mock execution.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import unquote, urlparse

import requests

from knowledge_brain.ingestion import ArticleRecord

PLACEHOLDER_DESCRIPTION = "Screenshot in this article; visual review required."


def _filename_hint(url: str) -> str:
    """Extract readable words from an image filename when non-random."""
    parsed = urlparse(url)
    name = unquote(Path(parsed.path).stem)
    # Ignore opaque Freshdesk / hash filenames like 0_RFHNGWzxRNTrt3i385M8zCmScYPSCYpg
    cleaned = re.sub(r"[^a-zA-Z0-9]+", " ", name).strip()
    if not cleaned:
        return ""
    tokens = [tok for tok in cleaned.split() if len(tok) >= 3 and not tok.isdigit()]
    # Require mostly alphabetic tokens with reasonable length (not random base64/hashes)
    readable = [tok for tok in tokens if tok.isalpha() and len(tok) <= 18]
    if len(readable) >= 2:
        return " ".join(readable[:8])
    return ""


def describe_image_context(
    image: Dict[str, Any],
    article_title: str = "",
) -> Dict[str, Any]:
    """Return an updated image metadata dictionary preserving alt-text and provenance."""
    updated = dict(image)
    url = str(updated.get("url", "")).strip()
    alt_text = str(updated.get("alt_text", "")).strip()
    figcaption = str(updated.get("figcaption", "")).strip()
    title_attr = str(updated.get("title_attr", "")).strip()
    nearby_context = str(updated.get("nearby_context", "")).strip()
    existing_vision = str(updated.get("vision_description", "")).strip()

    if existing_vision:
        updated["description"] = existing_vision
        updated["provenance"] = "vision_description"
        return updated

    if alt_text:
        updated["description"] = alt_text
        updated["provenance"] = "source_alt_text"
        return updated

    if figcaption:
        updated["description"] = figcaption
        updated["provenance"] = "html_figcaption"
        return updated

    if title_attr:
        updated["description"] = title_attr
        updated["provenance"] = "html_title_attr"
        return updated

    hint = _filename_hint(url)
    if nearby_context and len(nearby_context) >= 15:
        prefix = f"Screenshot illustrating {article_title}: " if article_title else "Screenshot context: "
        snippet = nearby_context[:180].rstrip()
        if hint:
            updated["description"] = f"{prefix}{snippet} (image label: {hint})"
        else:
            updated["description"] = f"{prefix}{snippet}"
        updated["provenance"] = "contextual_metadata"
        return updated

    if hint:
        prefix = f"{article_title} screenshot: " if article_title else "Screenshot: "
        updated["description"] = f"{prefix}{hint}"
        updated["provenance"] = "filename_context"
        return updated

    updated.setdefault("description", PLACEHOLDER_DESCRIPTION)
    updated["provenance"] = "unverified_screenshot"
    return updated


def describe_image_with_ollama(
    image_url: str,
    model: str = "llava",
    ollama_url: str = "http://127.0.0.1:11434/api/generate",
    timeout: int = 30,
) -> Optional[str]:
    """Optional local Ollama multimodal vision description (requires running local server)."""
    try:
        img_resp = requests.get(image_url, timeout=10)
        img_resp.raise_for_status()
        encoded = base64.b64encode(img_resp.content).decode("ascii")
        resp = requests.post(
            ollama_url,
            json={
                "model": model,
                "prompt": "Describe only the UI elements, labels, and state visible in this documentation screenshot in 1-2 factual sentences.",
                "images": [encoded],
                "stream": False,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        text = str(resp.json().get("response", "")).strip()
        return text or None
    except Exception:
        return None


def enrich_article_images(
    articles: Iterable[ArticleRecord],
    use_vision_model: bool = False,
    vision_backend: str = "ollama",
    vision_model: str = "llava",
    max_vision_images: int = 5,
) -> Dict[str, int]:
    """Enrich image descriptions on ArticleRecords while preserving alt-text and provenance."""
    stats = {
        "articles_processed": 0,
        "images_total": 0,
        "source_alt_text": 0,
        "contextual": 0,
        "vision_description": 0,
        "unverified_screenshot": 0,
    }
    vision_calls = 0
    allow_live_vision = use_vision_model and os.getenv("USE_MOCK_AI", "true").strip().lower() not in ("true", "1", "yes")

    for article in articles:
        stats["articles_processed"] += 1
        raw_images = article.metadata.get("images", [])
        if not isinstance(raw_images, list):
            continue
        enriched: List[Dict[str, Any]] = []
        for raw_img in raw_images:
            if not isinstance(raw_img, dict):
                continue
            stats["images_total"] += 1
            item = describe_image_context(raw_img, article_title=article.title)
            if (
                allow_live_vision
                and vision_calls < max_vision_images
                and item.get("provenance") == "unverified_screenshot"
                and item.get("url")
                and vision_backend == "ollama"
            ):
                vision_text = describe_image_with_ollama(str(item["url"]), model=vision_model)
                vision_calls += 1
                if vision_text:
                    item["vision_description"] = vision_text
                    item["description"] = vision_text
                    item["provenance"] = "vision_description"

            prov = item.get("provenance", "unverified_screenshot")
            if prov == "vision_description":
                stats["vision_description"] += 1
            elif prov == "source_alt_text":
                stats["source_alt_text"] += 1
            elif prov in ("html_figcaption", "html_title_attr", "contextual_metadata", "filename_context"):
                stats["contextual"] += 1
            else:
                stats["unverified_screenshot"] += 1
            enriched.append(item)
        article.metadata["images"] = enriched
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Enrich article image descriptions with provenance.")
    parser.add_argument("--input", type=Path, default=Path("knowledge_brain/data/sample_articles.json"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--use-ollama-vision", action="store_true", help="Use local Ollama vision model if running.")
    parser.add_argument("--vision-model", default="llava")
    parser.add_argument("--max-vision-images", type=int, default=5)
    args = parser.parse_args(argv)

    raw = json.loads(args.input.read_text(encoding="utf-8"))
    records = [
        ArticleRecord(
            url=str(item.get("url", "")),
            title=str(item.get("title", "")),
            text=str(item.get("text", "")),
            retrieval_timestamp=str(item.get("retrieval_timestamp", "")),
            content_hash=str(item.get("content_hash", "")),
            metadata=item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {},
        )
        for item in raw
        if isinstance(item, dict)
    ]
    stats = enrich_article_images(
        records,
        use_vision_model=args.use_ollama_vision,
        vision_backend="ollama",
        vision_model=args.vision_model,
        max_vision_images=args.max_vision_images,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps([r.to_dict() for r in records], indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
