"""Meeting-to-SOW multi-analyst workflow with Knowledge Brain HTTP feasibility, estimation, and follow-up comparison."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import requests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TRANSCRIPTS_PATH = DATA_DIR / "meeting_transcripts.json"
APPROVALS_PATH = DATA_DIR / "approvals.json"
KB_URL = os.getenv("KNOWLEDGE_BRAIN_URL", "http://127.0.0.1:8501/ask")

FEATURE_CATALOG = {
    "member import": ("member import", "member data import"),
    "csv import": ("csv import", "from csv", "spreadsheet import", "upload a csv"),
    "email notifications": ("email notifications", "email updates"),
    "sms notifications": ("sms notification", "sms notifications"),
    "agent profiles": ("agent profiles",),
    "property listings": ("property listings",),
    "search page": ("search page",),
    "contact form": ("contact form",),
    "instructor profiles": ("instructor profiles",),
    "custom integration": ("custom integration", "custom crm integration"),
    "salesforce": ("salesforce",),
    "crm connection": ("crm connection", "custom connection to our existing crm"),
    "custom dashboard": ("custom dashboard",),
    "admin dashboard": ("admin dashboard",),
}
CUSTOM_FEATURES = {"custom integration", "salesforce", "crm connection", "custom dashboard"}
UNSUPPORTED_PHRASES = (
    "not supported",
    "has been removed",
    "removed from",
    "no longer supported",
    "not available",
    "does not support",
    "cannot be used",
)
MODIFICATION_CUES = (
    "change", "update", "modify", "revised", "revise", "expand", "weekly",
    "daily", "monthly", "frequency", "phase 2", "switch", "replace",
)


def load_meetings() -> List[Dict[str, Any]]:
    return json.loads(TRANSCRIPTS_PATH.read_text(encoding="utf-8"))


def _resolved_kb_url() -> str:
    env_url = os.getenv("KNOWLEDGE_BRAIN_URL")
    return env_url.strip() if env_url and env_url.strip() else KB_URL


def ask_knowledge_brain(question: str, kb_url: Optional[str] = None) -> Dict[str, Any]:
    """Query Knowledge Brain HTTP API for product feasibility evidence."""
    target_url = kb_url or _resolved_kb_url()
    try:
        response = requests.post(target_url, json={"query": question}, timeout=8)
        data = response.json()
        if isinstance(data, dict):
            if response.status_code >= 400:
                return {
                    "answer": "",
                    "evidence_found": False,
                    "citations": [],
                    "evidence_status": data.get("evidence_status", "provider_unavailable"),
                    "is_mock": bool(data.get("is_mock", False)),
                    "http_status": response.status_code,
                }
            citations = data.get("citations", [])
            if not isinstance(citations, list):
                citations = []
            data["citations"] = [c for c in citations if isinstance(c, dict) and c.get("url")]
            return data
    except (requests.RequestException, ValueError):
        pass
    return {
        "answer": "",
        "evidence_found": False,
        "citations": [],
        "evidence_status": "provider_unavailable",
        "is_mock": False,
    }


def extract_features(transcript: str) -> List[Dict[str, str]]:
    text = transcript.lower()
    found = []
    for feature, phrases in FEATURE_CATALOG.items():
        if any(re.search(rf"\b{re.escape(phrase.lower())}\b", text) for phrase in phrases):
            classification = (
                "candidate_custom_or_needs_review"
                if feature in CUSTOM_FEATURES
                else "candidate_product_configuration"
            )
            found.append({"feature": feature, "initial_classification": classification})
    return found


def _comparison_key(feature: str) -> str:
    """Normalize alternate import phrasing for scope comparison only."""
    return "data import" if feature in {"member import", "csv import"} else feature


def _feature_has_specific_evidence(feature: str, result: Dict[str, Any]) -> bool:
    feature_terms = set(re.findall(r"[a-z0-9]+", feature.lower()))
    evidence_text = str(result.get("answer", "")) + " " + " ".join(
        f"{citation.get('title', '')} {citation.get('url', '')}"
        for citation in result.get("citations", [])
        if isinstance(citation, dict)
    )
    evidence_terms = set(re.findall(r"[a-z0-9]+", evidence_text.lower()))
    return feature_terms.issubset(evidence_terms)


class TranscriptAnalyst:
    """Extracts structured requirements, transcript evidence quotes, constraints, and open items."""

    def analyze(self, meeting: Dict[str, Any]) -> Dict[str, Any]:
        transcript = str(meeting.get("transcript", ""))
        lines = [line.strip() for line in transcript.splitlines() if line.strip()]
        catalog_features = extract_features(transcript)

        requirements: List[Dict[str, Any]] = []
        for idx, item in enumerate(catalog_features, start=1):
            feature = item["feature"]
            phrases = FEATURE_CATALOG.get(feature, (feature,))
            evidence_quote = ""
            line_number = None
            speaker = "Transcript"
            for l_idx, line in enumerate(lines, start=1):
                lowered = line.lower()
                if any(re.search(rf"\b{re.escape(p.lower())}\b", lowered) for p in phrases):
                    evidence_quote = line
                    line_number = l_idx
                    if ":" in line:
                        speaker = line.split(":", 1)[0].strip()
                    break
            requirements.append({
                "req_id": f"REQ-{idx:03d}",
                "feature": feature,
                "initial_classification": item["initial_classification"],
                "evidence_quote": evidence_quote,
                "line_number": line_number,
                "speaker": speaker,
            })

        # Extract additional client requirement statements or constraints not covered by catalog
        additional_requirements: List[Dict[str, Any]] = []
        constraints: Dict[str, Any] = {"timeline": None, "budget": None}
        for l_idx, line in enumerate(lines, start=1):
            lowered = line.lower()
            week_match = re.search(r"\b(\d+|one|two|three|four|five|six|eight|twelve)\s*[- ]?weeks?\b", lowered)
            if week_match:
                constraints["timeline"] = week_match.group(0)
            if "budget" in lowered:
                constraints["budget"] = line

            if line.lower().startswith("client:") or (":" not in line and any(k in lowered for k in ("need", "want", "require", "export", "report"))):
                already_covered = any(
                    re.search(rf"\b{re.escape(p.lower())}\b", lowered)
                    for item in catalog_features
                    for p in FEATURE_CATALOG.get(item["feature"], (item["feature"],))
                )
                if not already_covered and any(k in lowered for k in ("need", "want", "require", "export", "report", "connect", "build", "add")):
                    additional_requirements.append({
                        "line_number": l_idx,
                        "statement": line,
                    })

        if not requirements and additional_requirements:
            for idx, item in enumerate(additional_requirements, start=1):
                stmt = item["statement"]
                clean_stmt = stmt.split(":", 1)[-1].strip() if ":" in stmt else stmt
                is_custom = any(k in clean_stmt.lower() for k in ("custom", "integration", "api", "crm", "sync"))
                requirements.append({
                    "req_id": f"REQ-{idx:03d}",
                    "feature": clean_stmt[:80],
                    "initial_classification": (
                        "candidate_custom_or_needs_review" if is_custom else "candidate_product_configuration"
                    ),
                    "evidence_quote": stmt,
                    "line_number": item["line_number"],
                    "speaker": stmt.split(":", 1)[0].strip() if ":" in stmt else "Transcript",
                })

        return {
            "meeting_id": meeting.get("meeting_id"),
            "client": meeting.get("client"),
            "requirements": requirements,
            "additional_requirements": additional_requirements,
            "constraints": constraints,
            "line_count": len(lines),
        }


class ProductFeasibilityAnalyst:
    """Verifies requirement feasibility via Knowledge Brain HTTP API and classifies verified/unknown/unsupported."""

    def assess_feature(self, req: Dict[str, Any]) -> Dict[str, Any]:
        feature = str(req["feature"])
        initial_classification = str(req.get("initial_classification", "candidate_product_configuration"))
        result = ask_knowledge_brain(
            f"Is this supported by standard Brilliant Directories product settings or does it require custom work? Feature: {feature}"
        )
        specific_evidence = (
            bool(result.get("evidence_found") and result.get("answer") and result.get("citations"))
            and _feature_has_specific_evidence(feature, result)
        )
        provider_unavailable = result.get("evidence_status") == "provider_unavailable"
        answer_text = str(result.get("answer", ""))
        answer_lower = answer_text.lower()
        explicitly_unsupported = specific_evidence and any(p in answer_lower for p in UNSUPPORTED_PHRASES)

        if feature in CUSTOM_FEATURES or initial_classification == "candidate_custom_or_needs_review":
            feasibility_status = "unsupported"
            if provider_unavailable:
                feasibility = "provider_unavailable_needs_human_review"
            elif specific_evidence:
                feasibility = "evidence_found_needs_human_interpretation"
            else:
                feasibility = "unknown_needs_human_review"
        elif explicitly_unsupported:
            feasibility_status = "unsupported"
            feasibility = "unsupported_documented_limitation"
        elif specific_evidence:
            feasibility_status = "verified"
            feasibility = "evidence_found_needs_human_interpretation"
        elif provider_unavailable:
            feasibility_status = "unknown"
            feasibility = "provider_unavailable_needs_human_review"
        else:
            feasibility_status = "unknown"
            feasibility = "unknown_needs_human_review"

        return {
            "req_id": req.get("req_id"),
            "feature": feature,
            "initial_classification": initial_classification,
            "evidence_quote": req.get("evidence_quote", ""),
            "line_number": req.get("line_number"),
            "feasibility_status": feasibility_status,
            "feasibility": feasibility,
            "knowledge_answer": answer_text if specific_evidence else "",
            "citations": result.get("citations", []) if specific_evidence else [],
            "evidence_status": result.get("evidence_status", "insufficient_evidence"),
            "is_mock": bool(result.get("is_mock", False)),
        }

    def assess(self, requirements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [self.assess_feature(req) for req in requirements]


class ScopeAnalyst:
    """Produces structured scope, categorized deliverables, exclusions, assumptions, and risks."""

    def build_scope(
        self,
        meeting: Dict[str, Any],
        transcript_analysis: Dict[str, Any],
        checks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        verified_items = [c["feature"] for c in checks if c["feasibility_status"] == "verified"]
        unknown_items = [c["feature"] for c in checks if c["feasibility_status"] == "unknown"]
        unsupported_items = [c["feature"] for c in checks if c["feasibility_status"] == "unsupported"]

        objectives = [
            f"Validate and deliver the requested {item['feature']}."
            for item in checks
        ] or ["Run requirements discovery before defining deliverables."]

        exclusions = [
            "Fixed pricing, delivery dates, and technical commitments are not approved in this draft.",
            "Third-party services and custom work remain subject to discovery and written approval.",
        ]
        if unsupported_items:
            exclusions.append(
                "Unsupported or custom capabilities excluded until separate technical approval: "
                + ", ".join(unsupported_items)
                + "."
            )

        assumptions = [
            "Estimates are preliminary planning ranges, not a fixed quote.",
            "Unknown product feasibility must be verified by a human using cited documentation.",
            "Custom integrations require API, access, security, and data-mapping discovery.",
        ]
        constraints = transcript_analysis.get("constraints", {})
        if constraints.get("timeline"):
            assumptions.append(f"Client target timeline noted in transcript: {constraints['timeline']}.")
        if constraints.get("budget"):
            assumptions.append(f"Client budget constraint noted: {constraints['budget']}")

        risks = [
            "Unverified feature feasibility",
            "Scope and third-party API uncertainty",
            "Client access or feedback delays",
        ]
        if unknown_items:
            risks.append(f"Knowledge Brain lacked verified evidence for: {', '.join(unknown_items)}.")
        if unsupported_items:
            risks.append(f"Requested custom or unsupported scope items: {', '.join(unsupported_items)}.")

        return {
            "objectives": objectives,
            "deliverables": [item["feature"] for item in checks],
            "deliverables_by_feasibility": {
                "verified": verified_items,
                "unknown": unknown_items,
                "unsupported": unsupported_items,
            },
            "additional_requirements": transcript_analysis.get("additional_requirements", []),
            "constraints": constraints,
            "exclusions": exclusions,
            "client_responsibilities": [
                "Confirm requirements and acceptance criteria.",
                "Provide timely platform, data, and third-party access where required.",
                "Review feasibility findings and approve the final proposal.",
            ],
            "success_metrics": [
                "Human-approved acceptance criteria are met.",
                "Required data, access, and configuration are validated during discovery.",
            ],
            "next_steps": [
                "Review feature feasibility against cited documentation.",
                "Confirm assumptions, exclusions, acceptance criteria, and change impacts.",
                "Approve a revised scope before client delivery.",
            ],
            "assumptions": assumptions,
            "risks": risks,
        }


class EstimationAnalyst:
    """Computes transparent task-level hour estimates and timeline impact warnings."""

    def estimate_tasks(self, features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        tasks: List[Dict[str, Any]] = [
            {
                "task": "requirements and acceptance criteria",
                "hours_min": 3,
                "hours_max": 5,
                "assumption": "Planning estimate; validate in discovery.",
            }
        ]

        def add_task(task: Dict[str, Any]) -> None:
            if not any(existing["task"] == task["task"] for existing in tasks):
                tasks.append(task)

        for item in features:
            feature = item["feature"]
            if feature in {"member import", "csv import"}:
                add_task({
                    "task": "data import and validation",
                    "hours_min": 4,
                    "hours_max": 8,
                    "assumption": "Assumes clean source data and agreed field mapping.",
                })
            elif feature in CUSTOM_FEATURES:
                for task in [
                    {
                        "task": "custom integration discovery",
                        "hours_min": 4,
                        "hours_max": 8,
                        "assumption": "API access and documentation must be confirmed.",
                    },
                    {
                        "task": "custom integration implementation",
                        "hours_min": 12,
                        "hours_max": 24,
                        "assumption": "Depends on API, authentication, and data mapping.",
                    },
                ]:
                    add_task(task)
            elif "notification" in feature:
                for task in [
                    {
                        "task": "notifications discovery",
                        "hours_min": 2,
                        "hours_max": 4,
                        "assumption": "Confirm channels, triggers, consent, and templates.",
                    },
                    {
                        "task": "notification implementation",
                        "hours_min": 4,
                        "hours_max": 10,
                        "assumption": "Provider configuration and channel support require validation.",
                    },
                ]:
                    add_task(task)
            else:
                add_task({
                    "task": "configuration and implementation",
                    "hours_min": 8,
                    "hours_max": 16,
                    "assumption": "Depends on exact requirements and platform capability.",
                })

        tasks.extend([
            {
                "task": "QA and user acceptance testing",
                "hours_min": 5,
                "hours_max": 8,
                "assumption": "Includes agreed acceptance criteria and one review cycle.",
            },
            {
                "task": "deployment and handover",
                "hours_min": 3,
                "hours_max": 5,
                "assumption": "Assumes timely client access and review.",
            },
        ])
        return tasks

    def summarize(
        self,
        features: List[Dict[str, Any]],
        constraints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        tasks = self.estimate_tasks(features)
        hours_min = sum(task["hours_min"] for task in tasks)
        hours_max = sum(task["hours_max"] for task in tasks)
        timeline_warning = None
        if constraints and constraints.get("timeline"):
            timeline_str = str(constraints["timeline"]).lower()
            if "four" in timeline_str or "4" in timeline_str:
                if hours_max > 40:
                    timeline_warning = f"Target timeline ({constraints['timeline']}) is tight for {hours_min}–{hours_max} estimated hours plus discovery."
            elif ("six" in timeline_str or "6" in timeline_str) and hours_max > 55:
                timeline_warning = f"Target timeline ({constraints['timeline']}) requires strict scope control for {hours_min}–{hours_max} estimated hours."
        return {
            "tasks": tasks,
            "hours_min": hours_min,
            "hours_max": hours_max,
            "timeline_warning": timeline_warning,
        }


class ProposalReviewAnalyst:
    """Builds transparent draft proposals and enforces human approval gates."""

    def create_proposal(self, scope: Dict[str, Any]) -> Dict[str, Any]:
        features = scope.get("features", [])
        feasibility_summary = {
            "verified": sum(1 for f in features if f.get("feasibility_status") == "verified"),
            "unknown": sum(1 for f in features if f.get("feasibility_status") == "unknown"),
            "unsupported": sum(1 for f in features if f.get("feasibility_status") == "unsupported"),
        }
        return {
            "client": scope.get("client"),
            "meeting_id": scope.get("meeting_id"),
            "scope_version": scope.get("scope_version", 1),
            "title": f"Draft proposal: {scope.get('client', 'Client')}",
            "objectives": scope.get("objectives", []),
            "scope": scope.get("deliverables", []),
            "deliverables": scope.get("deliverables", []),
            "deliverables_by_feasibility": scope.get("deliverables_by_feasibility", {}),
            "feasibility_summary": feasibility_summary,
            "tasks": scope.get("tasks", []),
            "estimated_hours": f"{scope.get('hours_min', 0)}–{scope.get('hours_max', 0)} hours",
            "timeline_warning": scope.get("timeline_warning"),
            "assumptions": scope.get("assumptions", []),
            "exclusions": scope.get("exclusions", []),
            "client_responsibilities": scope.get("client_responsibilities", []),
            "risks": scope.get("risks", []),
            "success_metrics": scope.get("success_metrics", []),
            "next_steps": scope.get("next_steps", []),
            "approval_status": "pending_human_approval",
            "client_send_allowed": False,
            "notice": "Draft only. A human must verify feasibility, commercial terms, and approval before client delivery.",
        }

    def record_approval(
        self,
        meeting_id: str,
        decision: str,
        reviewer: str = "operator",
        notes: str = "",
        scope_version: int = 1,
    ) -> Dict[str, Any]:
        if decision not in {"approve", "request_changes", "reject"}:
            raise ValueError("decision must be approve, request_changes, or reject")
        approval_status = {
            "approve": "approved_baseline_ready_for_manual_send",
            "request_changes": "changes_requested",
            "reject": "rejected",
        }[decision]
        record = {
            "meeting_id": meeting_id,
            "scope_version": scope_version,
            "decision": decision,
            "approval_status": approval_status,
            "reviewer": reviewer,
            "notes": notes.strip(),
            "client_send_allowed": False,
            "automated_delivery": False,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        APPROVALS_PATH.parent.mkdir(parents=True, exist_ok=True)
        existing: List[Dict[str, Any]] = []
        try:
            loaded = json.loads(APPROVALS_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            pass
        existing.append(record)
        APPROVALS_PATH.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
        return record


TRANSCRIPT_ANALYST = TranscriptAnalyst()
FEASIBILITY_ANALYST = ProductFeasibilityAnalyst()
SCOPE_ANALYST = ScopeAnalyst()
ESTIMATION_ANALYST = EstimationAnalyst()
PROPOSAL_ANALYST = ProposalReviewAnalyst()


def estimate_tasks(features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return ESTIMATION_ANALYST.estimate_tasks(features)


def create_scope(meeting: Dict[str, Any]) -> Dict[str, Any]:
    transcript = str(meeting.get("transcript", ""))
    transcript_analysis = TRANSCRIPT_ANALYST.analyze(meeting)
    checks = FEASIBILITY_ANALYST.assess(transcript_analysis["requirements"])
    scope_sections = SCOPE_ANALYST.build_scope(meeting, transcript_analysis, checks)
    estimate = ESTIMATION_ANALYST.summarize(checks, constraints=transcript_analysis.get("constraints"))

    warnings: List[str] = []
    if estimate.get("timeline_warning"):
        warnings.append(str(estimate["timeline_warning"]))
    if any(c["feasibility_status"] == "unknown" for c in checks):
        warnings.append("One or more requirements have unknown platform feasibility and require human verification.")
    if any(c["feasibility_status"] == "unsupported" for c in checks):
        warnings.append("One or more requirements are custom or unsupported by standard settings.")

    return {
        "meeting_id": meeting.get("meeting_id"),
        "client": meeting.get("client"),
        "scope_version": 1,
        "source_transcript": transcript,
        "transcript_analysis": transcript_analysis,
        "objectives": scope_sections["objectives"],
        "features": checks,
        "deliverables": scope_sections["deliverables"],
        "deliverables_by_feasibility": scope_sections["deliverables_by_feasibility"],
        "additional_requirements": scope_sections["additional_requirements"],
        "tasks": estimate["tasks"],
        "exclusions": scope_sections["exclusions"],
        "client_responsibilities": scope_sections["client_responsibilities"],
        "success_metrics": scope_sections["success_metrics"],
        "next_steps": scope_sections["next_steps"],
        "agent_trace": [
            "TranscriptAnalyst extracted structured requirements and transcript evidence",
            "ProductFeasibilityAnalyst queried Knowledge Brain HTTP API (verified/unknown/unsupported)",
            "ScopeAnalyst organized deliverables, exclusions, assumptions, and risks",
            "EstimationAnalyst calculated task-level hour ranges and timeline checks",
            "ProposalReviewAnalyst held output pending human approval",
        ],
        "hours_min": estimate["hours_min"],
        "hours_max": estimate["hours_max"],
        "timeline_warning": estimate.get("timeline_warning"),
        "warnings": warnings,
        "assumptions": scope_sections["assumptions"],
        "risks": scope_sections["risks"],
        "approval_status": "pending_human_approval",
        "client_send_allowed": False,
        "is_mock_or_unverified": any(
            item["is_mock"] or item["feasibility_status"] != "verified" for item in checks
        ),
    }


def create_proposal(scope: Dict[str, Any]) -> Dict[str, Any]:
    """Create a client-readable proposal draft that can never be sent automatically."""
    return PROPOSAL_ANALYST.create_proposal(scope)


def record_scope_approval(
    meeting_id: str,
    decision: str,
    reviewer: str = "operator",
    notes: str = "",
    scope_version: int = 1,
) -> Dict[str, Any]:
    return PROPOSAL_ANALYST.record_approval(
        meeting_id=meeting_id,
        decision=decision,
        reviewer=reviewer,
        notes=notes,
        scope_version=scope_version,
    )


def compare_follow_up(original_scope: Dict[str, Any], followup_meeting: Dict[str, Any]) -> Dict[str, Any]:
    """Compare follow-up transcript against baseline scope and recalculate estimates when changed."""
    original_items = [item for item in original_scope.get("features", []) if item.get("feature")]
    original = {str(item["feature"]) for item in original_items}
    follow_up_extracted = extract_features(str(followup_meeting.get("transcript", "")))
    follow_up = {item["feature"] for item in follow_up_extracted}

    transcript = str(followup_meeting.get("transcript", ""))
    text = transcript.lower()
    sentences = [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]

    removed = {feature for feature in original if re.search(rf"\b(?:remove|drop|cancel)\s+{re.escape(feature)}\b", text)}
    replacements = {feature for feature in original if re.search(rf"\binstead of\s+{re.escape(feature)}\b", text)}
    removed_all = removed | replacements

    changes: List[Dict[str, Any]] = [
        {
            "feature": feature,
            "change": "removed_or_replaced",
            "scope_impact": "Remove from planned deliverables; confirm replacement.",
        }
        for feature in sorted(removed_all)
    ]

    original_keys = {_comparison_key(feature) for feature in original}
    additions = {feature for feature in follow_up if _comparison_key(feature) not in original_keys}
    for feature in sorted(additions):
        change_type = "out_of_scope" if feature in CUSTOM_FEATURES else "added"
        impact = (
            "Out-of-scope custom/unsupported request; requires separate discovery and approval."
            if change_type == "out_of_scope"
            else "New requirement; estimate and feasibility review needed."
        )
        changes.append({
            "feature": feature,
            "change": change_type,
            "scope_impact": impact,
        })

    # Detect modifications to retained baseline features (excluding explicit keep/remove sentences)
    modifications: List[str] = []
    for feature in sorted(original - removed_all):
        phrases = FEATURE_CATALOG.get(feature, (feature,))
        for sent in sentences:
            if any(re.search(rf"\b{re.escape(p.lower())}\b", sent) for p in phrases):
                if any(re.search(rf"\b{re.escape(cue)}\b", sent) for cue in MODIFICATION_CUES) and not re.search(r"\bkeep\b", sent):
                    modifications.append(feature)
                    changes.append({
                        "feature": feature,
                        "change": "modified",
                        "scope_impact": "Requirement modified in follow-up; verify updated acceptance criteria and hours.",
                    })
                    break

    # Build revised scope and recalculate estimates when changes exist
    # If a specific integration (e.g. "salesforce integration") was removed and a
    # generic "custom integration" in the baseline shared the exact same transcript
    # evidence quote without being re-requested in the follow-up, drop its tasks
    # during re-estimation while keeping the reported change list clean.
    co_removed_custom: set[str] = set()
    if "custom integration" in original and "custom integration" not in follow_up:
        custom_quote = next(
            (str(it.get("evidence_quote", "")) for it in original_items if it.get("feature") == "custom integration"),
            "",
        )
        for rem_feat in removed_all:
            rem_quote = next(
                (str(it.get("evidence_quote", "")) for it in original_items if it.get("feature") == rem_feat),
                "",
            )
            if (
                custom_quote
                and rem_quote
                and custom_quote == rem_quote
                and re.search(rf"\b(?:remove|drop|cancel)\s+{re.escape(rem_feat)}\s+integration\b", text)
            ):
                co_removed_custom.add("custom integration")

    revised_feature_names = [f for f in sorted((original - removed_all - co_removed_custom) | additions)]
    revised_reqs = [
        {
            "req_id": f"REV-{idx:03d}",
            "feature": feat,
            "initial_classification": (
                "candidate_custom_or_needs_review" if feat in CUSTOM_FEATURES else "candidate_product_configuration"
            ),
            "evidence_quote": transcript,
        }
        for idx, feat in enumerate(revised_feature_names, start=1)
    ]

    # Reuse original baseline feasibility checks where unchanged, and query KB for added/modified items
    orig_by_feature = {str(item["feature"]): item for item in original_items}
    revised_checks: List[Dict[str, Any]] = []
    for req in revised_reqs:
        feat = req["feature"]
        if feat in orig_by_feature and feat not in modifications:
            revised_checks.append(orig_by_feature[feat])
        else:
            revised_checks.append(FEASIBILITY_ANALYST.assess_feature(req))

    # Original baseline hours (fallback to calculating from original_items if caller passed minimal dict)
    if "hours_min" in original_scope and "hours_max" in original_scope:
        orig_min = int(original_scope["hours_min"])
        orig_max = int(original_scope["hours_max"])
    else:
        orig_est = ESTIMATION_ANALYST.summarize(original_items)
        orig_min = orig_est["hours_min"]
        orig_max = orig_est["hours_max"]

    revised_est = ESTIMATION_ANALYST.summarize(revised_checks)
    rev_min = revised_est["hours_min"]
    rev_max = revised_est["hours_max"]

    revised_scope_version = int(original_scope.get("scope_version", 1)) + (1 if changes else 0)
    revised_scope = {
        "meeting_id": original_scope.get("meeting_id"),
        "follow_up_meeting_id": followup_meeting.get("meeting_id"),
        "client": original_scope.get("client") or followup_meeting.get("client"),
        "scope_version": revised_scope_version,
        "features": revised_checks,
        "deliverables": [c["feature"] for c in revised_checks],
        "tasks": revised_est["tasks"],
        "hours_min": rev_min,
        "hours_max": rev_max,
        "approval_status": "pending_human_approval",
        "client_send_allowed": False,
    }

    return {
        "original_meeting_id": original_scope.get("meeting_id"),
        "follow_up_meeting_id": followup_meeting.get("meeting_id"),
        "baseline_approval_status": original_scope.get("approval_status", "pending_human_approval"),
        "changes": changes,
        "summary": {
            "added": sorted([c["feature"] for c in changes if c["change"] == "added"]),
            "removed_or_replaced": sorted([c["feature"] for c in changes if c["change"] == "removed_or_replaced"]),
            "modified": sorted([c["feature"] for c in changes if c["change"] == "modified"]),
            "out_of_scope": sorted([c["feature"] for c in changes if c["change"] == "out_of_scope"]),
        },
        "requires_reestimate": bool(changes),
        "estimate_comparison": {
            "original_hours_min": orig_min,
            "original_hours_max": orig_max,
            "revised_hours_min": rev_min,
            "revised_hours_max": rev_max,
            "delta_hours_min": rev_min - orig_min,
            "delta_hours_max": rev_max - orig_max,
            "revised_tasks": revised_est["tasks"],
        },
        "revised_scope": revised_scope,
        "approval_status": "pending_human_approval",
        "client_send_allowed": False,
    }


def load_transcript_by_id(meeting_id: str) -> Dict[str, Any]:
    for meeting in load_meetings():
        if meeting["meeting_id"] == meeting_id:
            return meeting
    raise KeyError(f"Unknown meeting id: {meeting_id}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Meeting-to-SOW CLI")
    parser.add_argument("--meeting-id", default="MEETING-001")
    parser.add_argument("--follow-up-id", default=None)
    args = parser.parse_args(argv)

    meeting = load_transcript_by_id(args.meeting_id)
    scope = create_scope(meeting)
    proposal = create_proposal(scope)
    output: Dict[str, Any] = {"scope": scope, "proposal": proposal}
    if args.follow_up_id:
        fu = load_transcript_by_id(args.follow_up_id)
        output["follow_up_comparison"] = compare_follow_up(scope, fu)
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
