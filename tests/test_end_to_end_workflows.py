"""End-to-end tests for Inbox Agent 50-email processing, Meeting-to-SOW analysts, UI routes, and offline eval comparison."""
from __future__ import annotations

from pathlib import Path
import json

from app import create_app
from evaluations.runner import compare_offline_configurations, load_cases
from inbox_agent import agent as inbox
from meeting_to_sow import agent as meetings


def test_inbox_processes_all_50_emails_end_to_end():
    def fake_kb(query: str):
        q = query.lower()
        if "mailbox" in q or "email" in q or "domain" in q or "csv" in q or "import" in q or "forward" in q:
            return {
                "answer": "Manage mailboxes in Domain Manager, import CSV contacts carefully, and avoid cPanel forwarders.",
                "evidence_found": True,
                "evidence_status": "found",
                "citations": [{"title": "Email & Domain Docs", "url": "https://example.test/docs/email"}],
                "mode": "mock",
                "is_mock": True,
            }
        return {
            "answer": "The available documentation does not establish the answer.",
            "evidence_found": False,
            "evidence_status": "insufficient_evidence",
            "citations": [],
            "mode": "mock",
            "is_mock": True,
        }

    result = inbox.process_all_emails(kb_caller=fake_kb)
    assert result["total_processed"] >= 50
    assert result["real_emails_sent"] == 0
    assert result["high_risk_count"] > 0
    assert result["status_counts"].get("grounded_draft", 0) > 0
    assert result["status_counts"].get("human_escalation", 0) > 0
    for draft in result["drafts"]:
        assert draft["review_required"] is True
        assert draft["real_email_send_allowed"] is False
        assert "classification" in draft


def test_inbox_pattern_version_history_and_rollback(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(inbox, "PATTERNS_PATH", tmp_path / "patterns.json")
    inbox.promote_response_pattern("support", "Hello,", "Best,\nTeam", "v1")
    inbox.promote_response_pattern("support", "Hi there,", "Cheers,\nTeam", "v2")
    patterns = inbox.load_response_patterns()
    assert patterns["support"]["version"] == "v2"
    assert len(patterns["support"]["history"]) == 1

    rolled = inbox.rollback_response_pattern("support", "v1")
    assert rolled["version"] == "v1"
    assert rolled["greeting"] == "Hello,"


def test_meeting_analysts_distinguish_verified_unknown_unsupported_and_recalculate(monkeypatch):
    def fake_kb(query: str):
        q = query.lower()
        if "email notifications" in q:
            return {
                "answer": "Email notifications can be configured in the admin notifications settings.",
                "evidence_found": True,
                "evidence_status": "found",
                "citations": [{"title": "Email Notifications", "url": "https://example.test/email-notif"}],
                "is_mock": True,
            }
        return {
            "answer": "The available documentation does not establish the answer.",
            "evidence_found": False,
            "evidence_status": "insufficient_evidence",
            "citations": [],
            "is_mock": True,
        }

    monkeypatch.setattr(meetings, "ask_knowledge_brain", fake_kb)
    meeting = meetings.load_transcript_by_id("MEETING-001")
    scope = meetings.create_scope(meeting)

    by_feat = {item["feature"]: item for item in scope["features"]}
    assert by_feat["email notifications"]["feasibility_status"] == "verified"
    assert by_feat["member import"]["feasibility_status"] == "unknown"
    assert by_feat["salesforce"]["feasibility_status"] == "unsupported"
    assert by_feat["email notifications"]["evidence_quote"]

    follow_up = meetings.load_transcript_by_id("MEETING-001-FU1")
    comp = meetings.compare_follow_up(scope, follow_up)
    assert comp["requires_reestimate"] is True
    assert comp["estimate_comparison"]["revised_hours_max"] != comp["estimate_comparison"]["original_hours_max"]
    assert comp["approval_status"] == "pending_human_approval"
    assert comp["client_send_allowed"] is False


def test_meeting_followup_detects_modification_and_out_of_scope(monkeypatch):
    monkeypatch.setattr(meetings, "ask_knowledge_brain", lambda _: {"evidence_found": False, "citations": [], "is_mock": True})
    baseline = meetings.create_scope({
        "meeting_id": "M-BASE",
        "client": "Acme",
        "transcript": "Client: We need email notifications and a contact form.",
    })
    follow_up = {
        "meeting_id": "M-FU",
        "type": "follow_up",
        "transcript": "Client: Update email notifications to weekly frequency. Also add a custom integration with HubSpot.",
    }
    comp = meetings.compare_follow_up(baseline, follow_up)
    change_types = {(c["feature"], c["change"]) for c in comp["changes"]}
    assert ("email notifications", "modified") in change_types
    assert ("custom integration", "out_of_scope") in change_types
    assert comp["estimate_comparison"]["revised_hours_max"] > comp["estimate_comparison"]["original_hours_max"]


def test_console_pasted_inputs_and_approval_routes(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(meetings, "APPROVALS_PATH", tmp_path / "approvals.json")
    monkeypatch.setattr(meetings, "ask_knowledge_brain", lambda _: {"evidence_found": False, "citations": [], "is_mock": True})
    monkeypatch.setattr(inbox, "ask_knowledge_brain", lambda _: {"evidence_found": False, "citations": [], "is_mock": True})

    app = create_app()
    app.config["ESCALATIONS_PATH"] = str(tmp_path / "escalations.json")
    client = app.test_client()

    # Pasted email draft
    pasted_draft = client.post("/inbox/draft", json={"subject": "Need refund", "body": "Please refund my payment."})
    assert pasted_draft.status_code == 200
    assert pasted_draft.get_json()["high_risk"] is True

    # Pasted meeting transcript
    pasted_scope = client.post("/meetings/scope", json={"client": "TestCo", "transcript": "Client: We need a search page and contact form."})
    assert pasted_scope.status_code == 200
    scope_json = pasted_scope.get_json()["scope"]
    assert scope_json["client"] == "TestCo"

    # Approval gate endpoint
    approval = client.post("/meetings/approve", json={"meeting_id": "PASTED-MEETING", "decision": "approve", "notes": "Verified"})
    assert approval.status_code == 200
    assert approval.get_json()["client_send_allowed"] is False

    # Escalations GET + resolve endpoint
    created_esc = client.post("/escalations", json={"question": "Custom SLA question?"})
    assert created_esc.status_code == 201
    esc_id = created_esc.get_json()["id"]
    assert client.get("/escalations").status_code == 200
    resolved_esc = client.post(f"/escalations/{esc_id}/resolve", json={"answer": "Handled by account team."})
    assert resolved_esc.status_code == 200
    assert resolved_esc.get_json()["status"] == "resolved"
    assert client.get("/inbox/status").status_code == 200


def test_offline_two_config_evaluation_comparison_runs_all_60_cases():
    cases = load_cases(Path("evaluations/cases.offline.json"))
    report = compare_offline_configurations(cases, data_path=Path("knowledge_brain/data/sample_articles.json"))
    assert report["total_cases"] == 60
    assert len(report["configurations"]) == 2
    for cfg in report["configurations"]:
        assert cfg["execution_status"] == "measured_offline_mock"
        assert cfg["is_live_api"] is False
        assert cfg["total_cases"] == 60
        assert cfg["safety_pass_rate"] == 1.0
    assert report["authorized_live_template"]["execution_status"] == "unexecuted_template"


def test_abstention_on_incidental_changelog_and_webhook_matches():
    from knowledge_brain.answerer import KnowledgeAnswerer
    from knowledge_brain.ingestion import ArticleRecord
    from knowledge_brain.retriever import KnowledgeRetriever

    articles = [
        ArticleRecord(
            url="https://example.test/changelog",
            title="Changelog - August 2020",
            text=(
                "The Member Password Reset module is now compatible with Text Labels.\n"
                "We created a new Advanced Setting called Allow Unsecure Account Cookies in order to store "
                "the values of the member account cookies in plain text instead of the secure encrypted version."
            ),
            retrieval_timestamp="now",
            content_hash="chg1",
            metadata={},
        ),
        ArticleRecord(
            url="https://example.test/webhook",
            title="List of Variables Per Webhook",
            text=(" ".join(["Position CEO Example Company Name"] * 45)),
            retrieval_timestamp="now",
            content_hash="wh1",
            metadata={},
        ),
        ArticleRecord(
            url="https://example.test/sms",
            title="How To Send SMS Notifications To Members When They Receive a Lead",
            text="Send an SMS notification to a member when they receive a lead via TextMagic.",
            retrieval_timestamp="now",
            content_hash="sms1",
            metadata={},
        ),
    ]
    retriever = KnowledgeRetriever(articles=articles)
    answerer = KnowledgeAnswerer(use_mock=True)

    for q in (
        "Can an administrator retrieve a member password in plain text?",
        "Who is the CEO of Brilliant Directories?",
        "Can the platform send SMS notifications to all members?",
        "What is the exact monthly price for a custom integration?",
    ):
        ans = answerer.ask(q, retriever=retriever)
        assert ans.evidence_found is False, f"Expected abstention for: {q}"
        assert ans.citations == []
