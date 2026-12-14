"""Knowledge Brain Retrieval Module.

Provides hybrid retrieval combining:
1. Okapi BM25 lexical search over structure-preserving article chunks, and
2. Persistent dense semantic vector retrieval via SQLiteVectorStore
   (cosine similarity over local or configured semantic embeddings),
fused via Reciprocal Rank Fusion (RRF) and normalized hybrid scoring with strict
relevance gating to prevent unrelated citations.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Union

from knowledge_brain.chunking import chunk_article
from knowledge_brain.embeddings import SQLiteVectorStore, create_embedder
from knowledge_brain.ingestion import ArticleRecord

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_DATA_PATH = Path("knowledge_brain") / "data" / "sample_articles.json"

WORD_REGEX = re.compile(r"\b[a-zA-Z0-9_\-\.]{2,}\b")

DEFAULT_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
    "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "i", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "just", "me", "more", "most", "my", "myself", "no",
    "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our",
    "ours", "ourselves", "out", "over", "own", "same", "she", "should", "shouldn't",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "were",
    "weren't", "what", "when", "where", "which", "while", "who", "whom", "why",
    "with", "won't", "would", "wouldn't", "you", "your", "yours", "yourself",
}

GENERIC_QUERY_TERMS: Set[str] = {
    "answer", "answers", "available", "base", "brilliant", "directories",
    "documentation", "guide", "help", "include", "information", "knowledge",
    "know", "learn", "platform", "resource", "resources", "support",
}

HIGH_SPECIFICITY_TERMS: Set[str] = {
    "api", "ceo", "cpanel", "crm", "csv", "dns", "guarantee", "hubspot",
    "integration", "oauth", "plain", "price", "pricing", "refund", "salesforce",
    "sms", "sso", "sync",
}


@dataclass
class SearchResult:
    """Structured representation of a hybrid/chunk search match."""

    title: str
    url: str
    snippet: str
    score: float
    article: Optional[ArticleRecord] = None
    visual_evidence: List[Dict[str, str]] = field(default_factory=list)
    matched_terms: List[str] = field(default_factory=list)
    query_coverage: float = 0.0
    bm25_score: float = 0.0
    vector_score: float = 0.0
    hybrid_score: float = 0.0
    retrieval_mode: str = "hybrid"
    chunk_id: str = ""
    chunk_index: int = 0
    heading: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert search result to a standard dictionary."""
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "score": round(self.score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "vector_score": round(self.vector_score, 4),
            "hybrid_score": round(self.hybrid_score, 4),
            "retrieval_mode": self.retrieval_mode,
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "heading": self.heading,
            "visual_evidence": self.visual_evidence,
            "matched_terms": self.matched_terms,
            "query_coverage": round(self.query_coverage, 4),
        }


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Extract normalized lowercase tokens from text."""
    if not text:
        return []

    tokens = [t.lower() for t in WORD_REGEX.findall(text)]
    if remove_stopwords:
        filtered = [t for t in tokens if t not in DEFAULT_STOPWORDS]
        return filtered if filtered else tokens
    return tokens


def query_terms(text: str) -> List[str]:
    """Return product-specific terms suitable for relevance matching."""
    return [term for term in tokenize(text, remove_stopwords=True) if term not in GENERIC_QUERY_TERMS]


def load_articles_from_json(file_path: Union[str, Path]) -> List[ArticleRecord]:
    """Safely load article records from a JSON file."""
    path = Path(file_path)
    if not path.is_file():
        logger.warning("Articles file not found: %s", path.resolve())
        return []

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    except (json.JSONDecodeError, OSError) as err:
        logger.warning("Failed to parse JSON articles from %s: %s", path, err)
        return []

    if not isinstance(raw_data, list):
        logger.warning("Expected JSON array of articles in %s, got %s", path, type(raw_data).__name__)
        return []

    records: List[ArticleRecord] = []
    for item in raw_data:
        if isinstance(item, dict):
            rec = ArticleRecord(
                url=str(item.get("url", "")),
                title=str(item.get("title", "")),
                text=str(item.get("text", "")),
                retrieval_timestamp=str(item.get("retrieval_timestamp", "")),
                content_hash=str(item.get("content_hash", "")),
                metadata=item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {},
            )
            records.append(rec)

    logger.info("Successfully loaded %d article record(s) from %s", len(records), path)
    return records


def extract_relevant_snippet(
    text: str,
    query_tokens: Set[str],
    max_chars: int = 240,
) -> str:
    """Extract a concise, context-aware text snippet around matching query tokens."""
    if not text:
        return ""

    normalized_text = re.sub(r"\s+", " ", text).strip()
    if not normalized_text:
        return ""

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", normalized_text)
        if s.strip()
    ]
    if not sentences:
        sentences = [normalized_text]

    if not query_tokens:
        first = sentences[0]
        return first[:max_chars] + ("..." if len(first) > max_chars else "")

    best_idx = 0
    best_score = -1.0

    for idx, candidate in enumerate(sentences):
        cand_tokens = set(tokenize(candidate, remove_stopwords=False))
        overlap = cand_tokens.intersection(query_tokens)
        if not overlap:
            continue

        score = (len(overlap) * 3.0) + (len(overlap) / (len(cand_tokens) + 1.0))
        if score > best_score:
            best_score = score
            best_idx = idx

    chosen = sentences[best_idx]
    if len(chosen) <= max_chars:
        curr = chosen
        for next_idx in range(best_idx + 1, len(sentences)):
            nxt = sentences[next_idx]
            if len(curr) + len(nxt) + 1 <= max_chars:
                curr = f"{curr} {nxt}"
            else:
                remaining = max_chars - len(curr) - 4
                if remaining > 30:
                    curr = f"{curr} {nxt[:remaining]}..."
                break
        return curr

    lower_chosen = chosen.lower()
    first_match_pos = len(chosen)
    for token in query_tokens:
        pos = lower_chosen.find(token)
        if 0 <= pos < first_match_pos:
            first_match_pos = pos

    if first_match_pos < max_chars:
        return chosen[:max_chars].rstrip() + "..."

    start = max(0, first_match_pos - 40)
    end = min(len(chosen), start + max_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(chosen) else ""
    return prefix + chosen[start:end].strip() + suffix


def collect_visual_evidence(article: ArticleRecord, query_tokens: Set[str]) -> List[Dict[str, str]]:
    """Return query-relevant image descriptions while preserving their provenance."""
    items: List[Dict[str, str]] = []
    for image in article.metadata.get("images", []):
        if not isinstance(image, dict):
            continue
        description = str(image.get("vision_description") or image.get("description") or image.get("alt_text") or "").strip()
        if not description or description == "Screenshot in this article; visual review required.":
            continue
        description_tokens = set(tokenize(description, remove_stopwords=False))
        if query_tokens and not description_tokens.intersection(query_tokens):
            continue
        provenance = (
            "vision_description"
            if image.get("vision_description")
            else str(image.get("provenance") or "source_alt_text")
        )
        items.append(
            {
                "url": str(image.get("url", "")),
                "description": description,
                "source": provenance,
            }
        )
    return items


class KnowledgeRetriever:
    """Hybrid Lexical (BM25) + Persistent Semantic Vector Retriever over article chunks."""

    def __init__(
        self,
        articles: Optional[Sequence[Union[ArticleRecord, Dict[str, Any]]]] = None,
        articles_path: Optional[Union[str, Path]] = None,
        k1: float = 1.5,
        b: float = 0.75,
        title_boost: float = 2.5,
        vector_db_path: Optional[Union[str, Path]] = None,
        embedding_backend: Optional[str] = None,
        search_mode: str = "hybrid",
        chunk_max_chars: int = 1_600,
        chunk_overlap_chars: int = 180,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.title_boost = title_boost
        self.search_mode = search_mode if search_mode in ("hybrid", "bm25", "vector") else "hybrid"
        self.chunk_max_chars = chunk_max_chars
        self.chunk_overlap_chars = chunk_overlap_chars

        self.articles: List[ArticleRecord] = []
        self.chunks: List[ArticleRecord] = []
        self._article_by_url: Dict[str, ArticleRecord] = {}
        self._doc_lengths: List[float] = []
        self._doc_term_freqs: List[Counter] = []
        self._doc_freqs: Counter = Counter()
        self._avg_doc_length: float = 0.0
        self._chunk_idx_by_id: Dict[str, int] = {}

        resolved_path: Optional[Path] = None
        if articles is not None:
            resolved_vector_db = vector_db_path
        elif articles_path is not None:
            resolved_path = Path(articles_path)
            resolved_vector_db = vector_db_path or self._default_vector_db_for(resolved_path)
        else:
            full_data_path = Path("knowledge_brain") / "data" / "full_articles.json"
            if full_data_path.is_file():
                resolved_path = full_data_path
            elif DEFAULT_SAMPLE_DATA_PATH.is_file():
                resolved_path = DEFAULT_SAMPLE_DATA_PATH
            resolved_vector_db = vector_db_path or (
                self._default_vector_db_for(resolved_path) if resolved_path else None
            )

        self.vector_store = SQLiteVectorStore(
            db_path=resolved_vector_db,
            embedder=create_embedder(embedding_backend),
        )

        if articles is not None:
            self._load_records(articles)
        elif resolved_path is not None:
            self.load_from_file(resolved_path)
        else:
            logger.info("Retriever initialized with 0 articles (no articles or file provided).")

    @staticmethod
    def _default_vector_db_for(corpus_path: Path) -> Path:
        return corpus_path.with_name(f"{corpus_path.stem}_vectors.sqlite3")

    @property
    def embedding_backend(self) -> str:
        return self.vector_store.backend_name

    @property
    def vectors_persisted(self) -> bool:
        return self.vector_store.is_persistent

    def _load_records(self, items: Sequence[Union[ArticleRecord, Dict[str, Any]]]) -> None:
        normalized: List[ArticleRecord] = []
        for item in items:
            if isinstance(item, ArticleRecord):
                normalized.append(item)
            elif isinstance(item, dict):
                normalized.append(
                    ArticleRecord(
                        url=str(item.get("url", "")),
                        title=str(item.get("title", "")),
                        text=str(item.get("text", "")),
                        retrieval_timestamp=str(item.get("retrieval_timestamp", "")),
                        content_hash=str(item.get("content_hash", "")),
                        metadata=item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {},
                    )
                )

        self.articles = normalized
        self._build_index()

    def load_from_file(self, file_path: Union[str, Path]) -> None:
        records = load_articles_from_json(file_path)
        self.articles = records
        self._build_index()

    def _build_index(self) -> None:
        """Chunk articles and build both the BM25 index and persistent semantic vector store."""
        self.chunks = []
        self._article_by_url = {}
        self._doc_lengths.clear()
        self._doc_term_freqs.clear()
        self._doc_freqs.clear()
        self._chunk_idx_by_id.clear()

        for article in self.articles:
            if article.url:
                self._article_by_url[article.url] = article
            article_chunks = chunk_article(
                article,
                max_chars=self.chunk_max_chars,
                overlap_chars=self.chunk_overlap_chars,
            )
            self.chunks.extend(article_chunks)

        total_length = 0.0
        for idx, chunk in enumerate(self.chunks):
            chunk_id = str(chunk.metadata.get("chunk_id") or f"{chunk.url}#chunk-{idx}")
            self._chunk_idx_by_id[chunk_id] = idx

            title_tokens = tokenize(chunk.title, remove_stopwords=True)
            heading_text = str(chunk.metadata.get("heading", ""))
            image_text = " ".join(
                str(image.get("description", ""))
                for image in chunk.metadata.get("images", [])
                if isinstance(image, dict)
            )
            body_tokens = tokenize(f"{heading_text} {chunk.text} {image_text}", remove_stopwords=True)

            effective_len = len(body_tokens) + (len(title_tokens) * self.title_boost)
            self._doc_lengths.append(effective_len)
            total_length += effective_len

            tf: Counter = Counter(body_tokens)
            for t_token in title_tokens:
                tf[t_token] += self.title_boost
            self._doc_term_freqs.append(tf)

            unique_terms = set(body_tokens).union(title_tokens)
            for term in unique_terms:
                self._doc_freqs[term] += 1

        chunk_count = len(self.chunks)
        self._avg_doc_length = (total_length / chunk_count) if chunk_count > 0 else 0.0

        if self.chunks:
            self.vector_store.sync_chunks(self.chunks)
        else:
            self.vector_store.sync_chunks([])

        logger.debug(
            "Built hybrid index over %d articles (%d chunks, avg_len=%.1f, vector_backend=%s)",
            len(self.articles),
            chunk_count,
            self._avg_doc_length,
            self.embedding_backend,
        )

    def _compute_idf(self, term: str) -> float:
        n = self._doc_freqs.get(term, 0)
        n_docs = len(self.chunks)
        if n == 0 or n_docs == 0:
            return 0.0
        return math.log(((n_docs - n + 0.5) / (n + 0.5)) + 1.0)

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.0,
        mode: Optional[str] = None,
    ) -> List[SearchResult]:
        """Search indexed chunks using hybrid (BM25 + vector), bm25, or vector mode."""
        if not self.chunks or not query or not query.strip():
            return []

        query_tokens = query_terms(query)
        if not query_tokens:
            return []

        active_mode = (mode or self.search_mode).lower()
        if active_mode not in ("hybrid", "bm25", "vector"):
            active_mode = "hybrid"

        chunk_count = len(self.chunks)
        if chunk_count == 0 or self._avg_doc_length == 0.0:
            return []

        query_term_set = set(query_tokens)
        minimum_matched_terms = max(1, math.ceil(len(query_term_set) * 0.6))
        required_specific = query_term_set.intersection(HIGH_SPECIFICITY_TERMS)
        scores_bm25_needed = True

        # 1. BM25 lexical scoring over chunks
        bm25_scores = [0.0] * chunk_count
        if active_mode in ("hybrid", "bm25"):
            for term in query_term_set:
                idf = self._compute_idf(term)
                if idf <= 0.0:
                    continue
                for idx in range(chunk_count):
                    tf = self._doc_term_freqs[idx].get(term, 0.0)
                    if tf <= 0.0:
                        continue
                    doc_len = self._doc_lengths[idx]
                    numerator = tf * (self.k1 + 1.0)
                    denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self._avg_doc_length))
                    bm25_scores[idx] += idf * (numerator / denominator)

        # 2. Vector similarity scoring over persistent chunk embeddings
        vector_scores: Dict[int, float] = {}
        if active_mode in ("hybrid", "vector"):
            candidate_k = max(top_k * 8, 24)
            for chunk_id, sim in self.vector_store.search(query, top_k=candidate_k):
                idx = self._chunk_idx_by_id.get(chunk_id)
                if idx is not None:
                    vector_scores[idx] = sim

        # 3. Rank lists for Reciprocal Rank Fusion (RRF)
        bm25_ranked = [
            idx for idx, sc in sorted(enumerate(bm25_scores), key=lambda pair: pair[1], reverse=True) if sc > 0.0
        ]
        bm25_rank_pos = {idx: rank for rank, idx in enumerate(bm25_ranked[: max(top_k * 8, 24)], start=1)}
        vec_ranked = sorted(vector_scores.keys(), key=lambda idx: vector_scores[idx], reverse=True)
        vec_rank_pos = {idx: rank for rank, idx in enumerate(vec_ranked, start=1)}

        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        candidate_indices = set(bm25_rank_pos) | set(vec_rank_pos)
        if not candidate_indices:
            return []

        best_by_article: Dict[str, SearchResult] = {}
        rrf_k = 60.0

        for idx in candidate_indices:
            chunk = self.chunks[idx]
            bm25 = bm25_scores[idx]
            vec_sim = vector_scores.get(idx, 0.0)

            matched_terms = query_term_set.intersection(self._doc_term_freqs[idx])
            query_coverage = len(matched_terms) / len(query_term_set)

            # Relevance gating to prevent unrelated citations
            title_tokens_set = set(tokenize(chunk.title, remove_stopwords=True))
            specific_missing = any(req not in self._doc_term_freqs[idx] for req in required_specific)
            single_token_weak_dump = (
                len(query_term_set) == 1
                and vec_sim <= 0.0
                and len(chunk.text) > 1200
                and not any(t in title_tokens_set for t in query_term_set)
            )
            lexical_ok = (
                (not specific_missing)
                and (not single_token_weak_dump)
                and bm25 > min_score
                and len(matched_terms) >= minimum_matched_terms
            )
            semantic_ok = (
                (not specific_missing)
                and (not single_token_weak_dump)
                and vec_sim >= 0.48
                and (len(matched_terms) >= 1 or len(query_term_set) == 1)
            )

            if active_mode == "bm25":
                if not lexical_ok:
                    continue
                combined_score = bm25
            elif active_mode == "vector":
                if vec_sim < 0.42 or not matched_terms:
                    continue
                combined_score = vec_sim
            else:
                if not (lexical_ok or semantic_ok):
                    continue
                norm_bm25 = (bm25 / max_bm25) if max_bm25 > 0.0 else 0.0
                rrf = 0.0
                if idx in bm25_rank_pos:
                    rrf += 1.0 / (rrf_k + bm25_rank_pos[idx])
                if idx in vec_rank_pos:
                    rrf += 1.0 / (rrf_k + vec_rank_pos[idx])
                # Blend normalized BM25, semantic cosine similarity, and RRF consensus;
                # scale up so score remains intuitive (>0) while preserving hybrid ordering.
                combined_score = (0.55 * norm_bm25 + 0.30 * vec_sim + 0.15 * (rrf * 30.0)) * 10.0
                if bm25 > 0.0:
                    combined_score += bm25 * 0.25

            if combined_score <= min_score:
                continue

            parent_url = str(chunk.metadata.get("parent_url") or chunk.url)
            parent_article = self._article_by_url.get(parent_url) or chunk
            chunk_id = str(chunk.metadata.get("chunk_id") or f"{parent_url}#chunk-{idx}")
            chunk_index = int(chunk.metadata.get("chunk_index", 0))
            heading = str(chunk.metadata.get("heading") or parent_article.title)

            snippet = extract_relevant_snippet(
                text=chunk.text,
                query_tokens=query_term_set,
                max_chars=220,
            )

            candidate = SearchResult(
                title=parent_article.title,
                url=parent_article.url,
                snippet=snippet,
                score=combined_score,
                article=parent_article,
                visual_evidence=collect_visual_evidence(parent_article, query_term_set),
                matched_terms=sorted(matched_terms),
                query_coverage=query_coverage,
                bm25_score=bm25,
                vector_score=vec_sim,
                hybrid_score=combined_score,
                retrieval_mode=active_mode,
                chunk_id=chunk_id,
                chunk_index=chunk_index,
                heading=heading,
            )

            dedupe_key = parent_url or f"idx:{idx}"
            existing = best_by_article.get(dedupe_key)
            if existing is None or candidate.score > existing.score:
                best_by_article[dedupe_key] = candidate

        ranked_results = sorted(best_by_article.values(), key=lambda r: r.score, reverse=True)
        return ranked_results[:top_k]


def build_cli_parser() -> argparse.ArgumentParser:
    """Build command-line parser for the retriever tool."""
    parser = argparse.ArgumentParser(
        description=(
            "Knowledge Brain Hybrid Retriever CLI\n"
            "Performs hybrid search combining Okapi BM25 lexical scoring with persistent\n"
            "semantic vector retrieval over chunked Brilliant Directories articles."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "query",
        nargs="*",
        help="Search query text (e.g. 'mass email' or 'email forwarders').",
    )
    parser.add_argument(
        "--query",
        "-q",
        dest="query_flag",
        type=str,
        default=None,
        help="Alternative flag to specify search query.",
    )
    parser.add_argument(
        "--data",
        "-d",
        type=str,
        default=str(DEFAULT_SAMPLE_DATA_PATH),
        help=f"Path to JSON articles file (defaults to {DEFAULT_SAMPLE_DATA_PATH}).",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=3,
        help="Maximum number of relevant results to return (default: 3).",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "bm25", "vector"],
        default="hybrid",
        help="Retrieval mode (default: hybrid).",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable debug logging output.",
    )

    return parser


def format_search_results(
    query: str,
    results: List[SearchResult],
    total_articles: int,
    retrieval_mode: str = "hybrid",
    embedding_backend: str = "local_semantic_projection",
) -> str:
    """Format search results nicely for command-line display."""
    lines: List[str] = [
        "\n" + "=" * 65,
        f" KNOWLEDGE BRAIN RETRIEVER -- {retrieval_mode.upper()} SEARCH",
        "=" * 65,
        f"Query:               \"{query}\"",
        f"Articles Indexed:    {total_articles}",
        f"Embedding Backend:   {embedding_backend}",
        f"Matches Found:       {len(results)}",
        "-" * 65,
    ]

    if not results:
        lines.append("No matching documentation articles found for this query.")
        lines.append("Try rephrasing with different keywords (e.g. 'email', 'domain', 'cPanel').")
    else:
        for rank, res in enumerate(results, start=1):
            lines.append(f"\n[Rank {rank}] {res.title}")
            lines.append(
                f"  Score ({res.retrieval_mode}): {res.score:.4f} "
                f"(bm25={res.bm25_score:.4f}, vector={res.vector_score:.4f})"
            )
            lines.append(f"  Citation URL:     {res.url}")
            if res.chunk_id:
                lines.append(f"  Chunk Trace:      {res.chunk_id} (heading: {res.heading})")
            lines.append(f"  Relevant Snippet: {res.snippet}")

    lines.append("\n" + "-" * 65)
    lines.append(f"[NOTE] Retrieval mode: {retrieval_mode} (BM25 + persistent SQLite vector index: {embedding_backend}).")
    lines.append("=" * 65 + "\n")

    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for the retriever."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    query_parts = args.query if args.query else []
    query_str = args.query_flag if args.query_flag else " ".join(query_parts)

    data_path = Path(args.data)
    if not data_path.is_file():
        print(f"\n[WARNING] Data file not found: {data_path.resolve()}", file=sys.stderr)
        print("Please verify the path or run the ingestion crawler first:", file=sys.stderr)
        print("  python -m knowledge_brain.ingestion --limit 3 --output knowledge_brain/data/sample_articles.json\n", file=sys.stderr)

    retriever = KnowledgeRetriever(articles_path=data_path, search_mode=args.mode)

    if not query_str.strip():
        if args.query_flag is not None or not sys.stdin.isatty():
            print(format_search_results(query_str, [], len(retriever.articles), args.mode, retriever.embedding_backend))
            return 0

        print("\n" + "=" * 65)
        print(" KNOWLEDGE BRAIN RETRIEVER -- INTERACTIVE HYBRID SEARCH")
        print("=" * 65)
        print(f"Loaded {len(retriever.articles)} article(s) / {len(retriever.chunks)} chunk(s) from {data_path}")
        print("Enter a search question/keyword (or 'exit' to quit):")

        try:
            while True:
                user_input = input("\nSearch > ").strip()
                if not user_input or user_input.lower() in ("exit", "quit", "q"):
                    print("Exiting search.")
                    break
                results = retriever.search(user_input, top_k=args.top_k)
                print(format_search_results(user_input, results, len(retriever.articles), args.mode, retriever.embedding_backend))
        except (KeyboardInterrupt, EOFError):
            print("\nSearch ended.")
        return 0

    results = retriever.search(query_str, top_k=args.top_k)
    print(format_search_results(query_str, results, len(retriever.articles), args.mode, retriever.embedding_backend))
    return 0


if __name__ == "__main__":
    sys.exit(main())
