# Live Demo Walkthrough (All 3 Workflows + Failure Case)

Start the application in one command (safe `USE_MOCK_AI=true` mode, zero API cost):

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Open `http://127.0.0.1:8501/`.

## 1. Runtime Health & Architecture Check (30s)
- Point out the top status bar (`MOCK / SIMULATED MODE — deterministic local evidence (1535 articles); zero live AI API calls.`) and KPI cards (`1,535` articles, `4,176` chunks, `HYBRID` retrieval with `local_semantic_projection`, `50` emails, `4` transcripts).

## 2. Knowledge Brain — Supported Answer + Citations (60s)
- Click **Sample: Supported** (`Where are email accounts and mailboxes managed?`) and click **Ask Knowledge Brain**.
- Show the **Evidence Found** badge, grounded answer (`Settings > Domain Manager > Mailboxes`), **Retrieved Chunk Evidence** table (Hybrid, BM25, and Vector scores), and clickable **Citations**.

## 3. Knowledge Brain — Failure / Abstention & Escalation Case (60s)
- Click **Sample: Abstain** (`What is the exact monthly price for a custom integration?`) and click **Ask Knowledge Brain**.
- Show that the system refuses to hallucinate (`Insufficient Evidence — Abstained`), returns **zero citations**, and presents **Escalate Unanswered Question to Human**.
- Click **Escalate Unanswered Question to Human**, then resolve it inline in the **Human Escalation Queue** with a verified answer to demonstrate the closed-loop audit trail.

## 4. Inbox Agent — Grounded Draft, High-Risk Gate & 50-Email Batch (90s)
- Click **Process All 50 Emails** to process all 50 synthetic emails through the Knowledge Brain HTTP API (`real_emails_sent: 0`).
- Click a `support` row (or `EMAIL-001`) to load its grounded draft, then paste a high-risk email (`Subject: Duplicate billing charge`, `Body: Please refund my invoice.`) and click **Draft Pasted Email** to show the **HIGH RISK: Human Review Mandatory** flag.
- Click **Approve Draft** (unchanged) vs **Save Edit** (modified) and show the **Category Feedback & Autonomy Safeguards** table (`1/20` streak vs reset to `0/20` on edit/reject).

## 5. Meeting-to-Scope — Multi-Analyst Pipeline & Follow-Up Diff (90s)
- Select `MEETING-001 — Northstar Fitness` and click **Create Scope + Estimate**.
- Highlight the 5 analyst trace badges (`TranscriptAnalyst` through `ProposalReviewAnalyst`), `verified` / `unknown` / `unsupported` feasibility rows with transcript quotes and KB citations, task-level hour breakdown (`45–88 hours`), and `Client Send Blocked`.
- Select `Northstar Fitness: MEETING-001-FU1` and click **Compare Follow-Up Against Baseline** to show detected removals (`email notifications`, `salesforce`), additions (`sms notifications`), and recalculated effort (`45–88 hrs -> 29–56 hrs`), still gated pending human approval.
