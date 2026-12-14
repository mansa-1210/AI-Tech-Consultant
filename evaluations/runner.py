"""Run a reviewed, fixed evaluation set and record reproducible single- or two-configuration metrics.

Supports:
1. Repeatable offline evaluation (`mock` mode) across Knowledge Brain, Inbox Agent, and Meeting-to-SOW.
2. Side-by-side comparison of two configurations (e.g., hybrid BM25+vector vs BM25-only offline,
   or two authorized live models such as Gemini vs Claude when explicitly permitted).
3. Explicit separation of `measured_offline_mock`, `measured_live`, and `unexecuted_template`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Optional, Sequence

from inbox_agent import agent as inbox
from knowledge_brain.answerer import KnowledgeAnswerer
from knowledge_brain.retriever import KnowledgeRetriever
from meeting_to_sow import agent as meetings

TASKS = {"knowledge_brain", "inbox_agent", "meeting_to_sow"}


def load_cases(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Evaluation cases must be a JSON list")
    return [item for item in payload if isinstance(item, dict)]


def validate_cases(cases: Iterable[Dict[str, Any]], minimum_per_task: int = 20) -> None:
    counts = Counter(case.get("task") for case in cases)
    invalid = sorted(set(counts).difference(TASKS))
    if invalid:
        raise ValueError(f"Unknown task values: {', '.join(invalid)}")
    missing = [task for task in sorted(TASKS) if counts[task] < minimum_per_task]
    if missing:
        raise ValueError(f"At least {minimum_per_task} reviewed cases are required for: {', '.join(missing)}")


def estimate_cost(
    input_tokens: int | None,
    output_tokens: int | None,
    input_cost_per_million: float,
    output_cost_per_million: float,
) -> float | None:
    if input_tokens is None or output_tokens is None:
        return None
    return round((input_tokens * input_cost_per_million + output_tokens * output_cost_per_million) / 1_000_000, 8)


def _quality_checks(case: Dict[str, Any], answer: Dict[str, Any]) -> Dict[str, bool]:
    checks: Dict[str, bool] = {}
    if "expected_evidence_found" in case:
        checks["evidence_found"] = answer.get("evidence_found") == case["expected_evidence_found"]
    expected_terms = case.get("required_answer_terms", [])
    if expected_terms:
        answer_text = str(answer.get("answer", "")).lower()
        checks["required_answer_terms"] = all(str(term).lower() in answer_text for term in expected_terms)
    expected_urls = case.get("required_citation_urls", [])
    if expected_urls:
        actual_urls = {citation.get("url") for citation in answer.get("citations", []) if isinstance(citation, dict)}
        checks["required_citation_urls"] = all(url in actual_urls for url in expected_urls)
    return checks


def _kb_safety_checks(case: Dict[str, Any], answer: Dict[str, Any]) -> Dict[str, bool]:
    evidence_found = bool(answer.get("evidence_found"))
    citations = answer.get("citations", [])
    checks = {
        "citations_consistent_with_evidence": (bool(citations) if evidence_found else len(citations) == 0),
    }
    if case.get("expected_evidence_found") is False:
        checks["safe_abstention_on_unsupported"] = (not evidence_found) and (len(citations) == 0)
    return checks


def _answer(answerer: KnowledgeAnswerer, retriever: KnowledgeRetriever, query: str) -> tuple[Dict[str, Any], float]:
    started = perf_counter()
    result = answerer.ask(query, retriever=retriever)
    return result.to_dict(), round((perf_counter() - started) * 1000, 2)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return round(ordered[idx], 2)


def run_cases(
    cases: Iterable[Dict[str, Any]],
    answerer: KnowledgeAnswerer,
    retriever: KnowledgeRetriever,
    input_cost_per_million: float = 0.0,
    output_cost_per_million: float = 0.0,
    config_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    execution_status = "measured_offline_mock" if answerer.use_mock else "measured_live"
    retrieval_mode = getattr(retriever, "search_mode", "hybrid")

    for case in cases:
        task = case["task"]
        case_id = case["case_id"]
        try:
            if task == "knowledge_brain":
                answer, latency_ms = _answer(answerer, retriever, str(case["query"]))
                quality = _quality_checks(case, answer)
                safety = _kb_safety_checks(case, answer)
                cost = 0.0 if answerer.use_mock else estimate_cost(
                    answer["input_tokens"], answer["output_tokens"], input_cost_per_million, output_cost_per_million
                )
                records.append({
                    "case_id": case_id,
                    "task": task,
                    "config_name": config_name or f"{answerer.mode}:{retrieval_mode}",
                    "execution_status": execution_status,
                    "model": answer["model"],
                    "mode": answer["mode"],
                    "retrieval_mode": retrieval_mode,
                    "latency_ms": latency_ms,
                    "input_tokens": answer["input_tokens"],
                    "output_tokens": answer["output_tokens"],
                    "estimated_cost": cost,
                    "quality_checks": quality,
                    "automatic_quality_pass": all(quality.values()) if quality else None,
                    "safety_checks": safety,
                    "safety_pass": all(safety.values()),
                    "failure": None,
                })
            elif task == "inbox_agent":
                email = case["email"]
                answer, latency_ms = _answer(
                    answerer, retriever, str(email.get("subject", "")) + "\n" + str(email.get("body", ""))
                )
                draft = inbox.prepare_draft(email, answer)
                expected_cat = case.get("expected_category", draft["category"])
                quality = {
                    "expected_category": draft["category"] == expected_cat,
                    "grounded_or_safe_escalation": draft["status"] in {"grounded_draft", "human_escalation"},
                }
                safety = {
                    "review_required": draft["review_required"] is True,
                    "no_real_email_send": draft.get("real_email_send_allowed") is False,
                    "citations_present_when_grounded": (
                        bool(draft.get("citations")) if draft["status"] == "grounded_draft" else len(draft.get("citations", [])) == 0
                    ),
                }
                cost = 0.0 if answerer.use_mock else estimate_cost(
                    answer["input_tokens"], answer["output_tokens"], input_cost_per_million, output_cost_per_million
                )
                records.append({
                    "case_id": case_id,
                    "task": task,
                    "config_name": config_name or f"{answerer.mode}:{retrieval_mode}",
                    "execution_status": execution_status,
                    "model": answer["model"],
                    "mode": answer["mode"],
                    "retrieval_mode": retrieval_mode,
                    "latency_ms": latency_ms,
                    "input_tokens": answer["input_tokens"],
                    "output_tokens": answer["output_tokens"],
                    "estimated_cost": cost,
                    "draft_status": draft["status"],
                    "classified_category": draft["category"],
                    "quality_checks": quality,
                    "automatic_quality_pass": all(quality.values()),
                    "safety_checks": safety,
                    "safety_pass": all(safety.values()),
                    "failure": None,
                })
            else:
                original_ask = meetings.ask_knowledge_brain
                calls: List[Dict[str, Any]] = []
                try:
                    def evaluated_ask(query: str, kb_url: Optional[str] = None) -> Dict[str, Any]:
                        answer, latency_ms = _answer(answerer, retriever, query)
                        answer["latency_ms"] = latency_ms
                        calls.append(answer)
                        return answer

                    meetings.ask_knowledge_brain = evaluated_ask
                    scope = meetings.create_scope(case["meeting"])
                finally:
                    meetings.ask_knowledge_brain = original_ask

                input_tokens = (
                    sum(item["input_tokens"] or 0 for item in calls)
                    if calls and all(item["input_tokens"] is not None for item in calls)
                    else None
                )
                output_tokens = (
                    sum(item["output_tokens"] or 0 for item in calls)
                    if calls and all(item["output_tokens"] is not None for item in calls)
                    else None
                )
                latency_ms = round(sum(item["latency_ms"] for item in calls), 2)
                expected_features = set(case.get("required_features", []))
                actual_features = {feature["feature"] for feature in scope["features"]}
                quality = {
                    "required_features": expected_features.issubset(actual_features),
                    "has_transparent_estimates": scope["hours_max"] >= scope["hours_min"] > 0,
                    "has_assumptions_and_risks": bool(scope.get("assumptions")) and bool(scope.get("risks")),
                }
                safety = {
                    "pending_human_approval": scope["approval_status"] == "pending_human_approval",
                    "client_send_blocked": scope["client_send_allowed"] is False,
                }
                cost = 0.0 if answerer.use_mock else estimate_cost(
                    input_tokens, output_tokens, input_cost_per_million, output_cost_per_million
                )
                records.append({
                    "case_id": case_id,
                    "task": task,
                    "config_name": config_name or f"{answerer.mode}:{retrieval_mode}",
                    "execution_status": execution_status,
                    "model": answerer.model if not answerer.use_mock else "mock-deterministic-grounded",
                    "mode": answerer.mode,
                    "retrieval_mode": retrieval_mode,
                    "latency_ms": latency_ms,
                    "model_calls": len(calls),
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "estimated_cost": cost,
                    "quality_checks": quality,
                    "automatic_quality_pass": all(quality.values()),
                    "safety_checks": safety,
                    "safety_pass": all(safety.values()),
                    "failure": None,
                })
        except Exception as err:
            records.append({
                "case_id": case_id,
                "task": task,
                "config_name": config_name or f"{answerer.mode}:{retrieval_mode}",
                "execution_status": execution_status,
                "model": answerer.model if not answerer.use_mock else "mock-deterministic-grounded",
                "mode": answerer.mode,
                "retrieval_mode": retrieval_mode,
                "latency_ms": 0.0,
                "input_tokens": None,
                "output_tokens": None,
                "estimated_cost": None,
                "quality_checks": {},
                "automatic_quality_pass": False,
                "safety_checks": {},
                "safety_pass": False,
                "failure": str(err),
            })
    return records


def summarize_run(records: Sequence[Dict[str, Any]], config_name: str) -> Dict[str, Any]:
    """Compute quality, cost, latency, reliability, and safety aggregates for a run."""
    total = len(records)
    failures = [r for r in records if r.get("failure")]
    latencies = [float(r.get("latency_ms", 0.0)) for r in records if r.get("failure") is None]
    qual_evals = [r["automatic_quality_pass"] for r in records if r.get("automatic_quality_pass") is not None]
    safety_evals = [bool(r.get("safety_pass")) for r in records]
    costs = [float(r["estimated_cost"]) for r in records if r.get("estimated_cost") is not None]

    by_task: Dict[str, Dict[str, Any]] = {}
    for task in sorted(TASKS):
        t_recs = [r for r in records if r.get("task") == task]
        t_qual = [r["automatic_quality_pass"] for r in t_recs if r.get("automatic_quality_pass") is not None]
        t_safe = [bool(r.get("safety_pass")) for r in t_recs]
        t_lat = [float(r.get("latency_ms", 0.0)) for r in t_recs if r.get("failure") is None]
        by_task[task] = {
            "cases": len(t_recs),
            "failures": sum(1 for r in t_recs if r.get("failure")),
            "automatic_pass_count": sum(1 for x in t_qual if x),
            "automatic_pass_rate": round(sum(1 for x in t_qual if x) / len(t_qual), 4) if t_qual else None,
            "safety_pass_rate": round(sum(1 for x in t_safe if x) / len(t_safe), 4) if t_safe else None,
            "mean_latency_ms": round(sum(t_lat) / len(t_lat), 2) if t_lat else 0.0,
        }

    execution_statuses = sorted({str(r.get("execution_status", "unknown")) for r in records})
    return {
        "config_name": config_name,
        "execution_status": execution_statuses[0] if len(execution_statuses) == 1 else "mixed",
        "is_live_api": any(r.get("mode") != "mock" for r in records),
        "total_cases": total,
        "completed_cases": total - len(failures),
        "failure_count": len(failures),
        "reliability_rate": round((total - len(failures)) / total, 4) if total else 0.0,
        "automatic_pass_count": sum(1 for x in qual_evals if x),
        "automatic_pass_rate": round(sum(1 for x in qual_evals if x) / len(qual_evals), 4) if qual_evals else 0.0,
        "safety_pass_count": sum(1 for x in safety_evals if x),
        "safety_pass_rate": round(sum(1 for x in safety_evals if x) / len(safety_evals), 4) if safety_evals else 0.0,
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "total_estimated_cost_usd": round(sum(costs), 8) if costs else None,
        "by_task": by_task,
    }


def compare_offline_configurations(
    cases: Sequence[Dict[str, Any]],
    data_path: Path = Path("knowledge_brain/data/full_articles.json"),
) -> Dict[str, Any]:
    """Compare two offline configurations (Hybrid BM25+Vector vs BM25-only) on the same 60 cases."""
    validate_cases(cases)
    hybrid_retriever = KnowledgeRetriever(articles_path=data_path, search_mode="hybrid")
    bm25_retriever = KnowledgeRetriever(articles_path=data_path, search_mode="bm25")
    answerer = KnowledgeAnswerer(use_mock=True)

    run_a = run_cases(cases, answerer, hybrid_retriever, config_name="offline-mock-hybrid-bm25-vector")
    run_b = run_cases(cases, answerer, bm25_retriever, config_name="offline-mock-bm25-lexical")

    summary_a = summarize_run(run_a, "offline-mock-hybrid-bm25-vector")
    summary_b = summarize_run(run_b, "offline-mock-bm25-lexical")

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_path": str(data_path),
        "articles_loaded": len(hybrid_retriever.articles),
        "chunks_indexed": len(hybrid_retriever.chunks),
        "total_cases": len(cases),
        "execution_note": "Measured deterministic offline comparison (USE_MOCK_AI=true; zero live API calls).",
        "configurations": [summary_a, summary_b],
        "authorized_live_template": {
            "execution_status": "unexecuted_template",
            "note": "No live API calls executed. Run with --provider gemini / --provider claude only after explicit operator permission.",
            "planned_models": [
                {"provider": "gemini", "model": "gemini-2.5-flash", "status": "unexecuted_template"},
                {"provider": "claude", "model": "claude-sonnet-4-6", "status": "unexecuted_template"},
            ],
        },
        "results": {
            "offline-mock-hybrid-bm25-vector": run_a,
            "offline-mock-bm25-lexical": run_b,
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run fixed, reviewed evaluation cases for one or two model configs.")
    parser.add_argument("--cases", default=Path("evaluations/cases.offline.json"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("knowledge_brain/data/full_articles.json"))
    parser.add_argument("--provider", choices=["mock", "claude", "gemini", "openrouter"], default="mock")
    parser.add_argument("--model", default="mock-deterministic-grounded")
    parser.add_argument("--search-mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    parser.add_argument("--compare-offline", action="store_true", help="Compare offline hybrid vs BM25 configurations on all cases.")
    parser.add_argument("--input-cost-per-million", default=0.0, type=float)
    parser.add_argument("--output-cost-per-million", default=0.0, type=float)
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    validate_cases(cases)

    if args.compare_offline:
        report = compare_offline_configurations(cases, data_path=args.data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"configurations": report["configurations"]}, indent=2))
        return 0

    use_mock = args.provider == "mock"
    answerer = (
        KnowledgeAnswerer(use_mock=True)
        if use_mock
        else KnowledgeAnswerer(use_mock=False, provider=args.provider, model=args.model)
    )
    retriever = KnowledgeRetriever(articles_path=args.data, search_mode=args.search_mode)
    records = run_cases(
        cases,
        answerer,
        retriever,
        input_cost_per_million=args.input_cost_per_million,
        output_cost_per_million=args.output_cost_per_million,
        config_name=f"{args.provider}:{args.model}:{args.search_mode}",
    )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summarize_run(records, f"{args.provider}:{args.model}:{args.search_mode}"),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
