"""Tests for chunking, persistent SQLite vector embeddings, hybrid retrieval, vision provenance, and resumable sync."""
from __future__ import annotations

import json
from pathlib import Path

from knowledge_brain.chunking import chunk_article
from knowledge_brain.embeddings import LocalSemanticEmbedder, SQLiteVectorStore
from knowledge_brain.ingestion import ArticleRecord, parse_article_html
from knowledge_brain.retriever import KnowledgeRetriever
from knowledge_brain.sync import run_incremental
from knowledge_brain.vision import describe_image_context, enrich_article_images


def test_chunk_article_preserves_metadata_and_splits_oversized_text():
    long_text = "# Setup\n\n" + ("Configure domain mailboxes carefully. " * 60) + "\n\n## Advanced\n\n" + ("Verify DNS records before launch. " * 40)
    article = ArticleRecord(
        url="https://example.test/articles/1",
        title="Domain Mailboxes",
        text=long_text,
        retrieval_timestamp="2026-10-18T00:00:00+00:00",
        content_hash="abc",
        metadata={},
    )
    chunks = chunk_article(article, max_chars=800, overlap_chars=100)
    assert len(chunks) >= 3
    for idx, ch in enumerate(chunks):
        assert ch.metadata["chunk_id"] == f"https://example.test/articles/1#chunk-{idx}"
        assert ch.metadata["parent_url"] == "https://example.test/articles/1"
        assert ch.metadata["chunk_index"] == idx
        assert ch.metadata["chunk_count"] == len(chunks)
        assert ch.metadata["heading"]


def test_sqlite_vector_store_persists_and_reloads_incrementally(tmp_path: Path):
    db_path = tmp_path / "vectors.sqlite3"
    article = ArticleRecord(
        url="https://example.test/articles/mailboxes",
        title="Email Accounts",
        text="Create and manage domain mailboxes in Settings > Domain Manager > Mailboxes.",
        retrieval_timestamp="now",
        content_hash="h1",
        metadata={},
    )
    chunks = chunk_article(article)

    store1 = SQLiteVectorStore(db_path=db_path, embedder=LocalSemanticEmbedder())
    stats1 = store1.sync_chunks(chunks)
    assert stats1["embedded"] == len(chunks)
    assert stats1["cached"] == 0
    assert db_path.is_file()
    hits = store1.search("domain mailboxes settings", top_k=2)
    assert hits and hits[0][1] > 0.2
    store1.close()

    # Re-open from disk: should load cached vectors without re-embedding
    store2 = SQLiteVectorStore(db_path=db_path, embedder=LocalSemanticEmbedder())
    stats2 = store2.sync_chunks(chunks)
    assert stats2["cached"] == len(chunks)
    assert stats2["embedded"] == 0
    store2.close()


def test_hybrid_retriever_exposes_bm25_and_vector_scores_and_rejects_noise(tmp_path: Path):
    corpus_path = tmp_path / "articles.json"
    records = [
        {
            "url": "https://example.test/csv",
            "title": "Member CSV Import",
            "text": "Upload a CSV spreadsheet file to import member profiles in bulk.",
            "retrieval_timestamp": "now",
            "content_hash": "csv1",
            "metadata": {},
        },
        {
            "url": "https://example.test/dns",
            "title": "Custom Domain DNS",
            "text": "Point your custom domain nameservers and CNAME records to your directory website.",
            "retrieval_timestamp": "now",
            "content_hash": "dns1",
            "metadata": {},
        },
    ]
    corpus_path.write_text(json.dumps(records), encoding="utf-8")

    retriever = KnowledgeRetriever(articles_path=corpus_path, search_mode="hybrid")
    assert retriever.vectors_persisted is True
    assert len(retriever.chunks) == 2

    results = retriever.search("import member spreadsheet csv", top_k=2)
    assert results
    top = results[0]
    assert top.url == "https://example.test/csv"
    assert top.bm25_score > 0.0
    assert top.vector_score > 0.0
    assert top.hybrid_score > 0.0
    assert top.chunk_id == "https://example.test/csv#chunk-0"

    assert retriever.search("lunar mining insurance policy") == []


def test_html_image_provenance_and_offline_visual_enrichment():
    html = """<html><body><article class="article-body">
        <h1>Domain Setup</h1>
        <figure>
          <img src="/img/domain-dns-panel.png" title="DNS configuration table">
          <figcaption>Enter the CNAME record inside Domain Manager.</figcaption>
        </figure>
        <p>Open Settings &gt; Domain Manager to attach your domain.
          <img src="https://cdn.example.test/uploads/screenshot-connect-button.png">
        </p>
    </article></body></html>"""
    rec = parse_article_html(html, url="https://example.test/support/solutions/articles/1-domain")
    images = rec.metadata["images"]
    assert len(images) == 2
    assert images[0]["provenance"] == "html_figcaption"
    assert "CNAME record" in images[0]["description"]

    stats = enrich_article_images([rec], use_vision_model=False)
    assert stats["images_total"] == 2
    assert stats["vision_description"] == 0
    # Second image has contextual metadata + filename hint, never falsely labelled vision_description
    second = describe_image_context(images[1], article_title=rec.title)
    assert second["provenance"] in {"contextual_metadata", "filename_context"}


def test_sync_resumes_from_interrupted_checkpoint(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    checkpoint = tmp_path / "manifest_checkpoint.json"
    output = tmp_path / "articles.json"

    u1 = "https://example.test/support/solutions/articles/one"
    u2 = "https://example.test/support/solutions/articles/two"
    output.write_text(json.dumps([{
        "url": u1, "title": "one", "text": "doc 1", "retrieval_timestamp": "t0", "content_hash": "h1", "metadata": {}
    }]), encoding="utf-8")
    manifest.write_text(json.dumps({u1: {"content_hash": "h1", "active": True, "last_status": "ok"}}), encoding="utf-8")
    checkpoint.write_text(json.dumps({"status": "in_progress", "completed_urls": [u1]}), encoding="utf-8")

    fetched = []

    class ResumableFakeCrawler:
        request_delay = 0

        def fetch_sitemap(self):
            return [u1, u2]

        def ingest_single_article(self, url):
            fetched.append(url)
            return ArticleRecord(url=url, title="two", text="doc 2", retrieval_timestamp="t1", content_hash="h2", metadata={})

    stats = run_incremental(ResumableFakeCrawler(), manifest_path=manifest, output_path=output, resume=True)
    assert stats["resumed_skipped"] == 1
    assert stats["new"] == 1
    assert fetched == [u2]
    assert json.loads(checkpoint.read_text())["status"] == "completed"
