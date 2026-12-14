"""Structure-preserving document chunking for Knowledge Brain ingestion."""
from __future__ import annotations

from dataclasses import replace
import re
from typing import Iterable, List

from knowledge_brain.ingestion import ArticleRecord, compute_content_hash

HEADING_PATTERN = re.compile(r"^(?:#{1,3}\s+(.+)|([A-Z][A-Za-z0-9 &/>\-]{2,70}:))$")


def _split_oversized_block(block: str, max_chars: int) -> List[str]:
    """Split an oversized block on sentence or line boundaries."""
    if len(block) <= max_chars:
        return [block]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", block) if s.strip()]
    if len(sentences) <= 1:
        return [block[i : i + max_chars].strip() for i in range(0, len(block), max_chars) if block[i : i + max_chars].strip()]
    parts: List[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chars:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip() if current else sentence
    if current:
        parts.append(current)
    return parts


def chunk_article(article: ArticleRecord, max_chars: int = 1_600, overlap_chars: int = 180) -> List[ArticleRecord]:
    """Split an article at headings/paragraphs while retaining source metadata and traceable chunk IDs."""
    raw_blocks = [
        part.strip()
        for part in re.split(r"\n\s*\n|(?=^#{1,3}\s)", article.text or "", flags=re.MULTILINE)
        if part.strip()
    ]
    blocks: List[str] = []
    for raw_block in raw_blocks:
        blocks.extend(_split_oversized_block(raw_block, max_chars=max_chars))

    chunk_items: List[tuple[str, str]] = []
    current = ""
    current_heading = article.title
    chunk_heading = article.title

    for block in blocks or [article.text or ""]:
        first_line = block.splitlines()[0].strip() if block else ""
        heading_match = HEADING_PATTERN.match(first_line)
        if heading_match:
            detected = (heading_match.group(1) or heading_match.group(2) or "").strip().rstrip(":")
            if detected:
                current_heading = detected

        if current and len(current) + len(block) + 2 > max_chars:
            chunk_items.append((current, chunk_heading))
            overlap = current[-overlap_chars:] if overlap_chars else ""
            current = (overlap + "\n" + block).strip() if overlap else block
            chunk_heading = current_heading
        else:
            if not current:
                chunk_heading = current_heading
            current = (current + "\n\n" + block).strip()

    if current or not chunk_items:
        chunk_items.append((current, chunk_heading))

    total = len(chunk_items)
    result: List[ArticleRecord] = []
    for index, (text, heading) in enumerate(chunk_items):
        metadata = dict(article.metadata)
        chunk_id = f"{article.url}#chunk-{index}" if article.url else f"chunk-{index}"
        metadata.update({
            "chunk_id": chunk_id,
            "parent_url": article.url,
            "parent_title": article.title,
            "heading": heading or article.title,
            "chunk_index": index,
            "chunk_count": total,
            "char_count": len(text),
        })
        result.append(replace(article, text=text, content_hash=compute_content_hash(text), metadata=metadata))
    return result


def chunk_articles(articles: Iterable[ArticleRecord]) -> List[ArticleRecord]:
    return [chunk for article in articles for chunk in chunk_article(article)]
