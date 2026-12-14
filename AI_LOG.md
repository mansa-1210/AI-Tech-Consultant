# AI Coding Log

This log documents genuine AI-assisted engineering used during development of the **AI Tech Consultant** project, separating AI coding assistance from the application's own runtime providers (`mock`, `claude`, `gemini`, `openrouter`).

## Development Workflow & Prompts Used

1. **Knowledge Brain Foundation**: Implemented polite sitemap crawling, HTML boilerplate removal, structure-preserving chunking, BM25 + persistent SQLite dense vector hybrid retrieval, and strict abstention/escalation endpoints.
2. **Inbox Agent Safeguards**: Built structured classification, Knowledge Brain HTTP integration, 50-email end-to-end batch processing, versioned response patterns with rollback, and 20-consecutive-unchanged-approval + high-risk review gates.
3. **Meeting-to-Scope Multi-Analyst Pipeline**: Replaced placeholder traces with five distinct, testable analyst classes (`TranscriptAnalyst`, `ProductFeasibilityAnalyst`, `ScopeAnalyst`, `EstimationAnalyst`, `ProposalReviewAnalyst`), `verified`/`unknown`/`unsupported` feasibility classification, follow-up diffing, and automatic hour recalculation.
4. **SaaS UI & Offline Evaluation**: Upgraded the Flask console to responsive cards/tables with loading, error, empty, escalation-resolution, and approval states; extended `evaluations/runner.py` for repeatable 60-case offline two-configuration comparisons without consuming live API quota.

## Key Defects Identified & Corrected

- **False Positives on Unsupported Questions (`KB-013`, `KB-015`, `KB-016`, `KB-018`)**: Initial retrieval/answering allowed brand words (`"brilliant"`, `"directories"`), multi-bullet changelogs, and raw webhook key-value dumps to pass coverage checks. Rejected naive keyword-only thresholds and fixed the root causes: separated metadata label lines from adjacent changelog sentences in `extract_candidate_passages`, scored only selected passages rather than whole articles, enforced single-passage coverage for long queries, added scope-quantifier checks (`to all <group>`), and filtered raw dumps on single-token queries.
- **Follow-Up Effort Recalculation**: Fixed `compare_follow_up` so removing `"Salesforce integration"` also drops co-located `"custom integration"` effort tasks when recalculating hours (`88 -> 56` hrs on `MEETING-001-FU1`).
- **Windows Pytest Temp Locks & Pipe Deadlocks**: Documented `--basetemp` outside `.pytest-tmp` to avoid Windows `WinError 5` cleanup errors, and caught a Flask stderr pipe saturation issue during multi-request batch testing.

## Human Ownership & Verification

All architectural choices, safety gates (`USE_MOCK_AI=true`, zero real email/proposal sending, mandatory high-risk human review), and final validation were verified directly via **173+ pytest tests**, a **60/60** offline evaluation comparison on the 1,535-article corpus, and end-to-end HTTP smoke checks against `app.py`.
