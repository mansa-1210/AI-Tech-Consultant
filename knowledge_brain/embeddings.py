"""Persistent semantic embeddings and SQLite vector retrieval for Knowledge Brain.

Provides:
1. LocalSemanticEmbedder: offline, deterministic 192-dimensional L2-normalized
   dense vector embeddings combining normalized word roots, semantic concept
   clusters, word bigrams, and character n-grams via signed sparse projection.
2. Optional OllamaEmbedder / GeminiEmbedder backends when explicitly configured
   (disabled by default so offline runs never call external paid APIs).
3. SQLiteVectorStore: persistent SQLite-backed vector index keyed by
   (chunk_id, content_hash, backend) for incremental updates and fast cosine
   similarity search.
"""
from __future__ import annotations

from array import array
from collections import Counter
import hashlib
import logging
import math
import operator
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import requests

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_DIM = 192
WORD_RE = re.compile(r"[a-zA-Z0-9]{2,}")

# Concept clusters connect related phrasing in dense vector space beyond exact
# lexical matches (e.g., "spreadsheet" <-> "csv", "mailbox" <-> "email account").
SEMANTIC_CONCEPT_CLUSTERS: Dict[str, Tuple[str, ...]] = {
    "concept_mailbox": ("mailbox", "mailboxes", "email account", "email accounts", "inbox", "imap", "pop3", "smtp", "webmail"),
    "concept_forward": ("forward", "forwarder", "forwarders", "forwarding", "alias", "redirect", "cpanel"),
    "concept_import": ("import", "importing", "csv", "spreadsheet", "excel", "upload", "migrate", "migration", "bulk upload"),
    "concept_domain": ("domain", "dns", "nameserver", "cname", "record", "website address", "custom domain", "directoryup"),
    "concept_campaign": ("newsletter", "mass email", "campaign", "bulk", "broadcast", "opted", "subscriber", "spam"),
    "concept_auth": ("login", "log in", "password", "reset", "locked", "access", "authentication", "two-factor"),
    "concept_billing": ("billing", "invoice", "payment", "refund", "charge", "subscription", "receipt", "price", "plan"),
    "concept_form": ("contact form", "inquiry", "form", "lead", "submit", "submission"),
    "concept_search": ("search", "filter", "browse", "find", "directory", "listing", "listings"),
    "concept_profile": ("member", "members", "profile", "profiles", "instructor", "agent", "user"),
    "concept_notify": ("notification", "notifications", "alert", "alerts", "sms", "text message", "email update"),
    "concept_crm": ("crm", "salesforce", "hubspot", "webhook", "api", "integration", "sync", "custom connection"),
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "have", "how", "i", "in", "is", "it", "may", "my", "of", "on", "or",
    "our", "the", "this", "to", "use", "using", "was", "we", "what", "when",
    "where", "which", "who", "why", "will", "with", "you", "your",
}


def _root(token: str) -> str:
    t = token.lower()
    if len(t) > 4:
        for suffix in ("ing", "ed", "es"):
            if t.endswith(suffix) and len(t) - len(suffix) >= 3:
                return t[: -len(suffix)]
        if t.endswith("s") and not t.endswith("ss"):
            return t[:-1]
    return t


def _hash_feature(feature: str, dim: int, projections: int = 3) -> List[Tuple[int, float]]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16).digest()
    coords: List[Tuple[int, float]] = []
    for i in range(projections):
        chunk = digest[i * 4 : (i + 1) * 4]
        val = int.from_bytes(chunk, "little", signed=False)
        idx = val % dim
        sign = 1.0 if ((val >> 31) & 1) == 0 else -1.0
        coords.append((idx, sign))
    return coords


def _l2_normalize(vec: List[float]) -> List[float]:
    norm_sq = sum(x * x for x in vec)
    if norm_sq <= 0.0:
        return vec
    inv = 1.0 / math.sqrt(norm_sq)
    return [x * inv for x in vec]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    return float(sum(map(operator.mul, a, b)))


class LocalSemanticEmbedder:
    """Offline deterministic dense semantic embedder using concept, root, and subword projection."""

    backend_name = "local_semantic_projection"

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self.dim = dim

    def embed_text(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        if not text or not text.strip():
            return vec

        lowered = text.lower()
        raw_words = [w for w in WORD_RE.findall(lowered) if w not in STOPWORDS]
        if not raw_words:
            raw_words = WORD_RE.findall(lowered)
        if not raw_words:
            return vec

        weights: Counter[str] = Counter()

        # 1. Normalized word roots (strongest lexical-semantic signal)
        roots = [_root(w) for w in raw_words]
        for root in roots:
            weights[f"w:{root}"] += 1.6

        # 2. Word bigrams for phrase semantics ("email account", "mass email", "csv import")
        for i in range(len(roots) - 1):
            weights[f"bg:{roots[i]}_{roots[i + 1]}"] += 1.2

        # 3. Character 3-grams for morphological similarity
        for word in raw_words:
            if len(word) >= 4:
                padded = f"<{word}>"
                for i in range(len(padded) - 2):
                    weights[f"c3:{padded[i : i + 3]}"] += 0.35

        # 4. Semantic concept clusters
        for concept, phrases in SEMANTIC_CONCEPT_CLUSTERS.items():
            hits = sum(1 for phrase in phrases if phrase in lowered)
            if hits:
                weights[f"sem:{concept}"] += 2.2 * min(hits, 3)

        for feature, raw_weight in weights.items():
            tf_weight = 1.0 + math.log(raw_weight) if raw_weight > 1.0 else raw_weight
            for idx, sign in _hash_feature(feature, self.dim):
                vec[idx] += sign * tf_weight

        return _l2_normalize(vec)

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        return [self.embed_text(t) for t in texts]


class OllamaEmbedder:
    """Optional local Ollama embedding backend (requires running Ollama service)."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://127.0.0.1:11434",
        timeout: int = 15,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.backend_name = f"ollama:{model}"
        self.dim = 0

    def embed_text(self, text: str) -> List[float]:
        resp = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        embedding = [float(x) for x in resp.json().get("embedding", [])]
        if embedding and not self.dim:
            self.dim = len(embedding)
        return _l2_normalize(embedding)

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        return [self.embed_text(t) for t in texts]


def create_embedder(backend: Optional[str] = None) -> Any:
    """Create the configured embedding backend, defaulting safely to offline local projection."""
    selected = (backend or os.getenv("EMBEDDING_BACKEND", "local_semantic_projection")).strip().lower()
    if selected == "ollama":
        model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        return OllamaEmbedder(model=model, base_url=base_url)
    return LocalSemanticEmbedder()


def _pack_vector(vec: Sequence[float]) -> bytes:
    arr = array("f", vec)
    return arr.tobytes()


def _unpack_vector(blob: bytes) -> List[float]:
    arr = array("f")
    arr.frombytes(blob)
    return list(arr)


class SQLiteVectorStore:
    """Persistent SQLite store for chunk embeddings and cosine similarity search."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        embedder: Optional[Any] = None,
    ) -> None:
        self.db_path = str(db_path) if db_path is not None else ":memory:"
        self.embedder = embedder or create_embedder()
        self._vectors: Dict[str, List[float]] = {}
        self._meta: Dict[str, Dict[str, Any]] = {}
        self._conn = self._connect()
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _ensure_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunk_vectors (
                    chunk_id TEXT PRIMARY KEY,
                    parent_url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    heading TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL
                )
                """
            )

    @property
    def backend_name(self) -> str:
        return str(getattr(self.embedder, "backend_name", "local_semantic_projection"))

    @property
    def is_persistent(self) -> bool:
        return self.db_path != ":memory:"

    def count(self) -> int:
        return len(self._vectors)

    def sync_chunks(self, chunks: Sequence[Any]) -> Dict[str, int]:
        """Incrementally sync chunk embeddings in SQLite by (chunk_id, content_hash, backend)."""
        backend = self.backend_name
        existing_rows: Dict[str, Tuple[str, str, bytes]] = {}
        cur = self._conn.execute(
            "SELECT chunk_id, content_hash, backend, vector FROM chunk_vectors"
        )
        for chunk_id, content_hash, row_backend, blob in cur.fetchall():
            existing_rows[chunk_id] = (content_hash, row_backend, blob)

        self._vectors.clear()
        self._meta.clear()

        target_ids = set()
        to_embed: List[Tuple[str, Any, str]] = []
        stats = {"cached": 0, "embedded": 0, "removed": 0}

        for chunk in chunks:
            meta = chunk.metadata if isinstance(chunk.metadata, dict) else {}
            chunk_id = str(meta.get("chunk_id") or f"{chunk.url}#chunk-{meta.get('chunk_index', 0)}")
            target_ids.add(chunk_id)
            parent_url = str(meta.get("parent_url") or chunk.url)
            heading = str(meta.get("heading") or chunk.title)
            chunk_index = int(meta.get("chunk_index", 0))

            self._meta[chunk_id] = {
                "chunk_id": chunk_id,
                "parent_url": parent_url,
                "title": chunk.title,
                "heading": heading,
                "chunk_index": chunk_index,
                "content_hash": chunk.content_hash,
            }

            cached = existing_rows.get(chunk_id)
            if cached and cached[0] == chunk.content_hash and cached[1] == backend:
                self._vectors[chunk_id] = _unpack_vector(cached[2])
                stats["cached"] += 1
            else:
                image_text = " ".join(
                    str(img.get("description", ""))
                    for img in meta.get("images", [])
                    if isinstance(img, dict)
                )
                doc_text = f"{chunk.title}\n{heading}\n{chunk.text}\n{image_text}".strip()
                to_embed.append((chunk_id, chunk, doc_text))

        stale_ids = [cid for cid in existing_rows if cid not in target_ids]
        if stale_ids:
            with self._conn:
                self._conn.executemany(
                    "DELETE FROM chunk_vectors WHERE chunk_id = ?",
                    [(cid,) for cid in stale_ids],
                )
            stats["removed"] = len(stale_ids)

        if to_embed:
            vectors = self.embedder.embed_batch([item[2] for item in to_embed])
            rows_to_upsert = []
            for (chunk_id, chunk, _), vec in zip(to_embed, vectors):
                self._vectors[chunk_id] = vec
                info = self._meta[chunk_id]
                rows_to_upsert.append((
                    chunk_id,
                    info["parent_url"],
                    info["title"],
                    info["heading"],
                    info["chunk_index"],
                    info["content_hash"],
                    backend,
                    len(vec),
                    _pack_vector(vec),
                ))
            with self._conn:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO chunk_vectors
                    (chunk_id, parent_url, title, heading, chunk_index, content_hash, backend, dim, vector)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_upsert,
                )
            stats["embedded"] = len(to_embed)

        return stats

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Return top_k (chunk_id, cosine_similarity) pairs sorted descending."""
        if not self._vectors or not query or not query.strip():
            return []
        q_vec = self.embedder.embed_text(query)
        if not q_vec:
            return []
        scored: List[Tuple[str, float]] = []
        for chunk_id, vec in self._vectors.items():
            sim = cosine_similarity(q_vec, vec)
            if sim > 0.0:
                scored.append((chunk_id, sim))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
