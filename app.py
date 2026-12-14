"""One-command local console for all three AI Tech Consultant workflows."""
from __future__ import annotations

import argparse
import os
from typing import Any

from flask import Flask, jsonify, render_template_string, request

from inbox_agent import agent as inbox
from knowledge_brain.api import create_app as create_knowledge_app
from meeting_to_sow import agent as meetings

CONSOLE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Tech Consultant — Operations Console</title>
<style>
  :root {
    --bg: #f3f6fb;
    --surface: #ffffff;
    --surface-soft: #f8fafd;
    --border: #dce3ee;
    --text: #111827;
    --muted: #556377;
    --accent: #1d4ed8;
    --accent-hover: #1e40af;
    --ok-bg: #e7f6ec;
    --ok-fg: #14532d;
    --warn-bg: #fff6db;
    --warn-fg: #713f12;
    --bad-bg: #fdeaea;
    --bad-fg: #7f1d1d;
    --info-bg: #e8f0fe;
    --info-fg: #1e3a8a;
    --shadow: 0 1px 3px rgba(15, 23, 42, .06), 0 4px 14px rgba(15, 23, 42, .04);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font: 14.5px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
  }
  .topbar {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    padding: 1.15rem 1.5rem;
    border-bottom: 1px solid #1e293b;
  }
  .topbar-inner {
    max-width: 1220px;
    margin: 0 auto;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
  }
  .brand h1 { margin: 0; font-size: 1.35rem; letter-spacing: -.01em; }
  .brand p { margin: .15rem 0 0; font-size: .88rem; color: #cbd5e1; }
  .mode-pill {
    background: var(--warn-bg);
    color: var(--warn-fg);
    border: 1px solid #eab308;
    border-radius: 999px;
    padding: .35rem .85rem;
    font-size: .82rem;
    font-weight: 700;
  }
  .mode-pill.live { background: #dcfce7; color: #14532d; border-color: #22c55e; }
  .container { max-width: 1220px; margin: 1.25rem auto 2.5rem; padding: 0 1rem; }
  .kpis {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: .8rem;
    margin-bottom: 1rem;
  }
  @media (max-width: 820px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .kpi {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: .75rem .95rem;
    box-shadow: var(--shadow);
  }
  .kpi-label { font-size: .76rem; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); font-weight: 700; }
  .kpi-val { font-size: 1.25rem; font-weight: 800; margin-top: .15rem; color: var(--text); }
  .kpi-sub { font-size: .78rem; color: var(--muted); margin-top: .1rem; }
  .tabs {
    display: flex;
    gap: .45rem;
    flex-wrap: wrap;
    margin-bottom: 1rem;
  }
  .tab-btn {
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: .48rem .9rem;
    font-weight: 600;
    cursor: pointer;
  }
  .tab-btn.active {
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }
  .grid { display: grid; grid-template-columns: 1fr; gap: 1.15rem; }
  section.module {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem;
    box-shadow: var(--shadow);
  }
  section.module.hidden { display: none; }
  .mod-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: .75rem;
    flex-wrap: wrap;
    margin-bottom: .75rem;
    padding-bottom: .65rem;
    border-bottom: 1px solid #edf2f7;
  }
  .mod-header h2 { margin: 0; font-size: 1.15rem; }
  .mod-header p { margin: .15rem 0 0; font-size: .86rem; color: var(--muted); }
  h3 { margin: .95rem 0 .4rem; font-size: .96rem; }
  label { display: block; font-weight: 600; margin: .55rem 0 .25rem; font-size: .86rem; color: #334155; }
  input[type=text], select, textarea {
    width: 100%;
    font: inherit;
    padding: .52rem .7rem;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    background: #fff;
    color: var(--text);
  }
  input[type=text]:focus, select:focus, textarea:focus {
    outline: 2px solid #93c5fd;
    border-color: var(--accent);
  }
  textarea { min-height: 82px; resize: vertical; }
  .row { display: flex; gap: .55rem; flex-wrap: wrap; align-items: center; margin-top: .65rem; }
  .cols2 { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
  @media (max-width: 820px) { .cols2 { grid-template-columns: 1fr; } }
  button {
    font: inherit;
    font-weight: 600;
    font-size: .88rem;
    padding: .5rem .9rem;
    border-radius: 7px;
    border: 1px solid var(--accent);
    background: var(--accent);
    color: #fff;
    cursor: pointer;
    transition: background .15s ease;
  }
  button:hover:not(:disabled) { background: var(--accent-hover); }
  button.secondary { background: #fff; color: var(--accent); border-color: #bfd3f8; }
  button.secondary:hover:not(:disabled) { background: #eff6ff; }
  button.ghost { background: #f8fafc; color: #334155; border-color: var(--border); font-size: .82rem; padding: .35rem .65rem; }
  button.danger { background: #b91c1c; border-color: #b91c1c; }
  button.danger:hover:not(:disabled) { background: #991b1b; }
  button.success { background: #15803d; border-color: #15803d; }
  button.success:hover:not(:disabled) { background: #166534; }
  button:disabled { opacity: .55; cursor: not-allowed; }
  .card {
    margin-top: .9rem;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: .95rem;
    background: var(--surface-soft);
  }
  .alert {
    margin-top: .75rem;
    padding: .65rem .85rem;
    border-radius: 8px;
    font-size: .88rem;
    font-weight: 500;
  }
  .alert-ok { background: var(--ok-bg); color: var(--ok-fg); border: 1px solid #bbf7d0; }
  .alert-warn { background: var(--warn-bg); color: var(--warn-fg); border: 1px solid #fde68a; }
  .alert-err { background: var(--bad-bg); color: var(--bad-fg); border: 1px solid #fecaca; }
  .alert-info { background: var(--info-bg); color: var(--info-fg); border: 1px solid #bfdbfe; }
  .badge {
    display: inline-block;
    padding: .16rem .58rem;
    border-radius: 999px;
    font-size: .76rem;
    font-weight: 700;
    margin: .15rem .35rem .15rem 0;
  }
  .b-ok { background: var(--ok-bg); color: var(--ok-fg); }
  .b-warn { background: var(--warn-bg); color: var(--warn-fg); }
  .b-bad { background: var(--bad-bg); color: var(--bad-fg); }
  .b-info { background: var(--info-bg); color: var(--info-fg); }
  ul { margin: .35rem 0 .65rem 1.25rem; padding: 0; }
  li { margin-bottom: .25rem; }
  table { width: 100%; border-collapse: collapse; margin: .5rem 0; font-size: .87rem; background: #fff; border-radius: 6px; overflow: hidden; }
  th, td { text-align: left; border-bottom: 1px solid #e5eaf2; padding: .5rem .6rem; vertical-align: top; }
  th { background: #eef3f9; font-weight: 700; color: #1e293b; }
  tr.clickable:hover { background: #f1f6fd; cursor: pointer; }
  details { margin-top: .75rem; }
  summary { cursor: pointer; font-weight: 600; font-size: .84rem; color: var(--muted); }
  pre { white-space: pre-wrap; background: #eef2f6; padding: .75rem; border-radius: 6px; max-height: 300px; overflow: auto; font-size: .8rem; }
  .answer-box { background: #fff; border: 1px solid var(--border); border-radius: 7px; padding: .85rem; white-space: pre-wrap; margin: .6rem 0; }
  .muted { color: var(--muted); font-size: .84rem; }
  .empty-state { padding: .85rem; border: 1px dashed #cbd5e1; border-radius: 8px; color: var(--muted); text-align: center; background: #fff; margin-top: .75rem; }
</style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <h1>AI Tech Consultant</h1>
        <p>Shared Knowledge Brain HTTP API &bull; Grounded Inbox Review &bull; Multi-Analyst Meeting-to-Scope</p>
      </div>
      <div id="mode" class="mode-pill">Checking runtime mode...</div>
    </div>
  </header>

  <main class="container">
    <div class="kpis">
      <div class="kpi"><div class="kpi-label">Knowledge Corpus</div><div id="kpi-articles" class="kpi-val">—</div><div id="kpi-chunks" class="kpi-sub">Loading index...</div></div>
      <div class="kpi"><div class="kpi-label">Retrieval Engine</div><div id="kpi-ret" class="kpi-val">Hybrid</div><div id="kpi-embed" class="kpi-sub">BM25 + SQLite Vectors</div></div>
      <div class="kpi"><div class="kpi-label">Inbox Queue</div><div id="kpi-emails" class="kpi-val">—</div><div class="kpi-sub">Zero auto-send safeguard</div></div>
      <div class="kpi"><div class="kpi-label">Meeting Transcripts</div><div id="kpi-meetings" class="kpi-val">—</div><div class="kpi-sub">Human approval mandatory</div></div>
    </div>

    <div class="tabs" role="tablist" aria-label="Workspace modules">
      <button class="tab-btn active" onclick="showTab('all', this)">All Workflows</button>
      <button class="tab-btn" onclick="showTab('kb', this)">1. Knowledge Brain</button>
      <button class="tab-btn" onclick="showTab('inbox', this)">2. Inbox Agent</button>
      <button class="tab-btn" onclick="showTab('meeting', this)">3. Meeting-to-Scope</button>
    </div>

    <div class="grid">
      <!-- 1. KNOWLEDGE BRAIN -->
      <section id="mod-kb" class="module">
        <div class="mod-header">
          <div>
            <h2>1. Knowledge Brain Chat &amp; Escalations</h2>
            <p>Hybrid BM25 + persistent semantic vector search with strict grounding, citations, and safe abstention.</p>
          </div>
          <div class="row" style="margin-top:0">
            <button class="ghost" onclick="setSampleQuery('Where are email accounts and mailboxes managed?')">Sample: Supported</button>
            <button class="ghost" onclick="setSampleQuery('What is the exact monthly price for a custom integration?')">Sample: Abstain</button>
          </div>
        </div>
        <label for="q">Ask a product or technical documentation question</label>
        <textarea id="q" placeholder="Where are email accounts and mailboxes managed?"></textarea>
        <div class="row">
          <button id="btn-ask" onclick="ask(this)">Ask Knowledge Brain</button>
          <button id="btn-esc-refresh" class="secondary" onclick="loadEscalations(this)">Refresh Escalations</button>
        </div>
        <div id="kb-out"><div class="empty-state">Ask any documentation question above to inspect grounded answers, chunk scores, and clickable citations.</div></div>
        <div id="kb-escalations"></div>
      </section>

      <!-- 2. INBOX AGENT -->
      <section id="mod-inbox" class="module">
        <div class="mod-header">
          <div>
            <h2>2. Inbox Agent Review &amp; Autonomy Safeguards</h2>
            <p>Classifies emails, drafts replies via Knowledge Brain HTTP API, tracks 20-unchanged approvals, and blocks high-risk auto-sends.</p>
          </div>
        </div>
        <div class="cols2">
          <div>
            <label for="email">Select synthetic customer email (50 loaded)</label>
            <select id="email"></select>
            <div class="row">
              <button id="btn-draft-sel" onclick="draftSelected(this)">Draft Selected Email</button>
              <button id="btn-process-all" class="secondary" onclick="processAllEmails(this)">Process All 50 Emails</button>
            </div>
          </div>
          <div>
            <label for="pasted-subject">Or paste a customer email</label>
            <input type="text" id="pasted-subject" placeholder="Subject (e.g., Where do I configure mailboxes?)">
            <textarea id="pasted-body" placeholder="Paste customer email body here..."></textarea>
            <div class="row">
              <button id="btn-draft-paste" onclick="draftPasted(this)">Draft Pasted Email</button>
              <button id="btn-inbox-status" class="secondary" onclick="loadInboxStatus(this)">Refresh Feedback &amp; Autonomy</button>
            </div>
          </div>
        </div>
        <div id="inbox-out"><div class="empty-state">Select a stored email or paste a customer inquiry to generate a cited draft for human review.</div></div>
        <div id="inbox-batch-out"></div>
        <div id="inbox-status-out"></div>
      </section>

      <!-- 3. MEETING TO SCOPE -->
      <section id="mod-meeting" class="module">
        <div class="mod-header">
          <div>
            <h2>3. Meeting-to-Scope &amp; Follow-Up Comparison</h2>
            <p>Multi-analyst pipeline verifying requirements via Knowledge Brain HTTP API, generating estimates, and comparing scope changes.</p>
          </div>
        </div>
        <div class="cols2">
          <div>
            <label for="meeting">Select stored initial meeting transcript</label>
            <select id="meeting"></select>
            <label for="pasted-client">Or paste a meeting transcript</label>
            <input type="text" id="pasted-client" placeholder="Client name (optional when pasted)">
            <textarea id="pasted-meeting" placeholder="Client: We need member CSV import, email notifications, and a search page..."></textarea>
            <div class="row">
              <button id="btn-scope" onclick="scopeMeeting(this)">Create Scope + Estimate</button>
            </div>
          </div>
          <div>
            <label for="followup">Select stored follow-up transcript</label>
            <select id="followup"></select>
            <label for="pasted-followup">Or paste a follow-up transcript</label>
            <textarea id="pasted-followup" placeholder="Client: Remove Salesforce integration. Add SMS notifications instead of email notifications..."></textarea>
            <div class="row">
              <button id="btn-compare" onclick="compareFollowUp(this)">Compare Follow-Up Against Baseline</button>
            </div>
          </div>
        </div>
        <div id="meeting-out"><div class="empty-state">Select a stored transcript or paste meeting notes to generate feasibility checks, hour estimates, and a draft proposal.</div></div>
        <div id="followup-out"></div>
      </section>
    </div>
  </main>

<script>
let currentEmailObj = null;
let currentDraftObj = null;
let currentScopeObj = null;
let allEmails = [];

function esc(s) {
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function badge(text, cls='b-info') {
  return `<span class="badge ${cls}">${esc(text)}</span>`;
}

function showTab(tab, btn) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  const map = { kb: 'mod-kb', inbox: 'mod-inbox', meeting: 'mod-meeting' };
  Object.entries(map).forEach(([k, id]) => {
    const el = document.getElementById(id);
    if (tab === 'all' || tab === k) el.classList.remove('hidden');
    else el.classList.add('hidden');
  });
}

function setSampleQuery(text) {
  document.getElementById('q').value = text;
}

function renderCitations(citations) {
  if (!citations || !citations.length) return '<p class="muted">No supporting citations attached.</p>';
  return '<ul>' + citations.map(c =>
    `<li><a href="${esc(c.url)}" target="_blank" rel="noopener noreferrer">${esc(c.title || c.url)}</a> <span class="muted">(${esc(c.url)})</span></li>`
  ).join('') + '</ul>';
}

function rawDetails(obj) {
  return `<details><summary>Inspect Raw JSON Payload</summary><pre>${esc(JSON.stringify(obj, null, 2))}</pre></details>`;
}

async function requestJson(url, options = {}, triggerBtn = null, loadingLabel = 'Working...') {
  const prevText = triggerBtn ? triggerBtn.textContent : '';
  if (triggerBtn) { triggerBtn.disabled = true; triggerBtn.textContent = loadingLabel; }
  try {
    const res = await fetch(url, options);
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; }
    catch { data = { error: text || `HTTP ${res.status}` }; }
    return { ok: res.ok, status: res.status, data };
  } catch (err) {
    return { ok: false, status: 0, data: { error: `Network error: ${err && err.message ? err.message : err}` } };
  } finally {
    if (triggerBtn) { triggerBtn.disabled = false; triggerBtn.textContent = prevText; }
  }
}

function postJson(url, body, triggerBtn = null, loadingLabel = 'Working...') {
  return requestJson(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }, triggerBtn, loadingLabel);
}

/* ---------------- 1. KNOWLEDGE BRAIN ---------------- */
async function ask(btn) {
  const query = document.getElementById('q').value.trim();
  const box = document.getElementById('kb-out');
  if (!query) {
    box.innerHTML = '<div class="alert alert-warn">Please enter a question before querying Knowledge Brain.</div>';
    return;
  }
  box.innerHTML = '<div class="alert alert-info">Searching Knowledge Brain (hybrid BM25 + persistent vector store)...</div>';
  const { ok, status, data } = await postJson('/ask', { query }, btn, 'Searching...');
  if (!ok && status !== 503) {
    box.innerHTML = `<div class="alert alert-err">${esc(data.error || 'Request failed')}</div>`;
    return;
  }

  const evBadge = data.evidence_found
    ? badge('Evidence Found', 'b-ok')
    : badge(data.evidence_status === 'provider_unavailable' ? 'Provider Unavailable (HTTP 503)' : 'Insufficient Evidence — Abstained', 'b-bad');
  const modeBadge = badge(`Mode: ${data.mode || 'unknown'}`, 'b-info');
  const retBadge = badge(`Retrieval: ${data.retrieval_mode || 'hybrid'} (${data.embedding_backend || 'local'})`, 'b-info');

  let chunksHtml = '';
  if (data.retrieved_chunks && data.retrieved_chunks.length) {
    chunksHtml = '<h3>Retrieved Chunk Evidence</h3><table><tr><th>Article &amp; Heading</th><th>Scores</th><th>Snippet</th></tr>' +
      data.retrieved_chunks.map(ch =>
        `<tr><td><strong>${esc(ch.title)}</strong><br><span class="muted">${esc(ch.heading || 'Body')}</span></td><td>Hybrid ${esc(ch.score)}<br><span class="muted">BM25 ${esc(ch.bm25_score)} &bull; Vec ${esc(ch.vector_score)}</span></td><td>${esc(ch.snippet)}</td></tr>`
      ).join('') + '</table>';
  }

  let visualHtml = '';
  if (data.visual_evidence && data.visual_evidence.length) {
    visualHtml = '<h3>Visual Evidence</h3><ul>' + data.visual_evidence.map(v =>
      `<li>${badge(v.source, 'b-info')} ${esc(v.description)} &mdash; <a href="${esc(v.url)}" target="_blank" rel="noopener">Image link</a></li>`
    ).join('') + '</ul>';
  }

  const escBtn = !data.evidence_found
    ? `<div class="row"><button class="secondary" onclick="escalateLastQuestion(this)">Escalate Unanswered Question to Human</button></div>`
    : '';
  window._lastKbQuery = query;
  window._lastKbReason = data.evidence_status || 'insufficient_evidence';

  box.innerHTML = `<div class="card">
    <div>${evBadge}${modeBadge}${retBadge}</div>
    <div class="answer-box">${esc(data.answer || data.error || '')}</div>
    <h3>Citations</h3>${renderCitations(data.citations)}
    ${chunksHtml}${visualHtml}${escBtn}${rawDetails(data)}
  </div>`;
}

async function escalateLastQuestion(btn) {
  const question = window._lastKbQuery || document.getElementById('q').value.trim();
  const reason = window._lastKbReason || 'insufficient_evidence';
  const { ok, data } = await postJson('/escalations', { question, reason }, btn, 'Escalating...');
  const escBox = document.getElementById('kb-escalations');
  if (!ok) {
    escBox.innerHTML = `<div class="alert alert-err">${esc(data.error || 'Failed to create escalation')}</div>` + escBox.innerHTML;
    return;
  }
  await loadEscalations();
  escBox.insertAdjacentHTML('afterbegin', `<div class="alert alert-ok">Escalation recorded (ID: ${esc(String(data.id).slice(0, 8))}) for human review.</div>`);
}

async function resolveEscalation(id, btn) {
  const input = document.getElementById(`esc-ans-${id}`);
  const answer = input ? input.value.trim() : '';
  if (!answer) {
    document.getElementById('kb-escalations').insertAdjacentHTML('afterbegin', '<div class="alert alert-warn">Enter an approved answer before resolving.</div>');
    return;
  }
  const { ok, data } = await postJson(`/escalations/${encodeURIComponent(id)}/resolve`, { answer }, btn, 'Saving...');
  if (!ok) {
    document.getElementById('kb-escalations').insertAdjacentHTML('afterbegin', `<div class="alert alert-err">${esc(data.error || 'Resolve failed')}</div>`);
    return;
  }
  await loadEscalations();
}

async function loadEscalations(btn = null) {
  const box = document.getElementById('kb-escalations');
  const { ok, data } = await requestJson('/escalations', {}, btn, 'Refreshing...');
  if (!ok) {
    box.innerHTML = `<div class="alert alert-err">${esc(data.error || 'Failed to load escalations')}</div>`;
    return;
  }
  const items = Array.isArray(data) ? data : [];
  if (!items.length) {
    box.innerHTML = '<div class="card"><h3>Human Escalation Queue (0)</h3><p class="muted">No unanswered questions escalated yet.</p></div>';
    return;
  }
  const rows = items.slice(-8).reverse().map(it => {
    const actionCell = it.status === 'resolved'
      ? esc(it.approved_answer || '-')
      : `<div class="row" style="margin-top:0"><input type="text" id="esc-ans-${esc(it.id)}" placeholder="Enter verified answer..." style="max-width:260px"><button class="ghost" onclick="resolveEscalation('${esc(it.id)}', this)">Resolve</button></div>`;
    return `<tr><td><code>${esc(String(it.id).slice(0, 8))}</code></td><td>${esc(it.question)}</td><td>${badge(it.status, it.status === 'resolved' ? 'b-ok' : 'b-warn')}</td><td>${actionCell}</td></tr>`;
  }).join('');
  box.innerHTML = `<div class="card"><h3>Human Escalation Queue (${items.length})</h3><table><tr><th>ID</th><th>Question</th><th>Status</th><th>Resolution</th></tr>${rows}</table></div>`;
}

/* ---------------- 2. INBOX AGENT ---------------- */
async function draftSelected(btn) {
  const id = document.getElementById('email').value;
  currentEmailObj = allEmails.find(x => x.id === id) || { id };
  await runDraft({ email_id: id }, btn);
}

async function draftPasted(btn) {
  const subject = document.getElementById('pasted-subject').value.trim();
  const body = document.getElementById('pasted-body').value.trim();
  if (!subject && !body) {
    document.getElementById('inbox-out').innerHTML = '<div class="alert alert-warn">Please paste a subject or customer email body first.</div>';
    return;
  }
  currentEmailObj = { id: 'PASTED-' + Date.now(), from: 'pasted-customer@example.test', subject, body };
  await runDraft(currentEmailObj, btn);
}

async function runDraft(payload, btn = null) {
  const box = document.getElementById('inbox-out');
  box.innerHTML = '<div class="alert alert-info">Classifying email and querying Knowledge Brain HTTP API...</div>';
  const { ok, data } = await postJson('/inbox/draft', payload, btn, 'Drafting...');
  if (!ok || data.error) {
    box.innerHTML = `<div class="alert alert-err">${esc(data.error || 'Failed to prepare draft')}</div>`;
    return;
  }
  currentDraftObj = data;
  if (!currentEmailObj || (payload.email_id && currentEmailObj.id !== payload.email_id)) {
    currentEmailObj = allEmails.find(x => x.id === payload.email_id) || { id: data.email_id, subject: data.subject, from: data.from };
  }

  const statusBadge = data.status === 'grounded_draft' ? badge('Grounded Draft', 'b-ok') : badge(data.status, 'b-warn');
  const riskBadge = data.high_risk ? badge('HIGH RISK: Human Review Mandatory', 'b-bad') : badge('Standard Risk', 'b-info');
  const autoState = data.category_autonomy_state || {};
  const autoBadge = badge(`Autonomy Streak: ${autoState.consecutive_unchanged_sends || 0}/20`, autoState.autonomy_eligible ? 'b-ok' : 'b-info');
  const sendBadge = badge('Real Email Send Blocked', 'b-warn');
  const cls = data.classification || {};

  const warnings = [];
  if (data.escalation_reason) warnings.push(`Escalation reason: ${data.escalation_reason}`);
  if (data.risk_reasons && data.risk_reasons.length) warnings.push(`Risk flags: ${data.risk_reasons.join(', ')}`);

  box.innerHTML = `<div class="card">
    <div>${badge('Category: ' + data.category + (cls.confidence ? ` (${Math.round(cls.confidence * 100)}%)` : ''), 'b-info')}${statusBadge}${riskBadge}${autoBadge}${sendBadge}</div>
    ${warnings.length ? `<div class="alert alert-warn">${esc(warnings.join(' | '))}</div>` : ''}
    <label for="draft-editor">Editable Draft Response (Prompt: ${esc(data.prompt_version)}) <span id="edit-indicator" class="badge b-ok">Unchanged</span></label>
    <textarea id="draft-editor" style="min-height:155px" oninput="updateEditIndicator()">${esc(data.draft)}</textarea>
    <div class="row">
      <button class="success" onclick="submitReview('approve', this)">Approve Draft</button>
      <button class="secondary" onclick="submitReview('edit', this)">Save Edit</button>
      <button class="danger" onclick="submitReview('reject', this)">Reject Draft</button>
    </div>
    <h3>Supporting Citations</h3>${renderCitations(data.citations)}
    <div id="review-result"></div>
    ${rawDetails(data)}
  </div>`;
}

function updateEditIndicator() {
  const editor = document.getElementById('draft-editor');
  const ind = document.getElementById('edit-indicator');
  if (!editor || !ind || !currentDraftObj) return;
  const unchanged = editor.value === currentDraftObj.draft;
  ind.textContent = unchanged ? 'Unchanged' : 'Modified by Reviewer';
  ind.className = 'badge ' + (unchanged ? 'b-ok' : 'b-warn');
}

async function submitReview(decision, btn) {
  if (!currentDraftObj || !currentEmailObj) return;
  const editor = document.getElementById('draft-editor');
  const finalText = editor ? editor.value : '';
  const resBox = document.getElementById('review-result');
  const { ok, data } = await postJson('/inbox/review', {
    email: currentEmailObj,
    draft: currentDraftObj,
    decision,
    edited_draft: finalText,
    final_sent_draft: finalText,
  }, btn, 'Recording...');
  if (!ok || data.error) {
    resBox.innerHTML = `<div class="alert alert-err">${esc(data.error || 'Review failed')}</div>`;
    return;
  }
  const fb = data.feedback || {};
  const catState = (data.state && data.state.categories && data.state.categories[fb.category]) || {};
  resBox.innerHTML = `<div class="alert ${fb.decision === 'reject' ? 'alert-warn' : 'alert-ok'}">
    ${badge('Recorded: ' + fb.decision, fb.decision === 'reject' ? 'b-bad' : 'b-ok')}
    ${badge('Unchanged: ' + fb.unchanged_final_text, fb.unchanged_final_text ? 'b-ok' : 'b-warn')}
    ${badge('Streak: ' + (catState.consecutive_unchanged_sends || 0) + '/20', 'b-info')}
    <span>${esc(data.notice)}</span>
  </div>`;
  loadInboxStatus();
}

async function processAllEmails(btn) {
  const box = document.getElementById('inbox-batch-out');
  box.innerHTML = '<div class="alert alert-info">Processing all 50 emails through Knowledge Brain HTTP API...</div>';
  const { ok, data } = await postJson('/inbox/process-all', {}, btn, 'Processing 50...');
  if (!ok || data.error) {
    box.innerHTML = `<div class="alert alert-err">${esc(data.error || 'Batch processing failed')}</div>`;
    return;
  }
  window._lastBatchDrafts = data.drafts || [];
  const rows = window._lastBatchDrafts.map((d, idx) =>
    `<tr class="clickable" onclick="openBatchEmail(${idx})" title="Click to open in review editor"><td>${esc(d.email_id)}</td><td>${esc(d.subject)}</td><td>${esc(d.category)}</td><td>${badge(d.status, d.status === 'grounded_draft' ? 'b-ok' : 'b-warn')}</td><td>${d.high_risk ? badge('High', 'b-bad') : 'Standard'}</td><td>${(d.citations || []).length}</td></tr>`
  ).join('');
  box.innerHTML = `<div class="card">
    <h3>Batch Run Complete: ${esc(data.total_processed)} Emails Processed (Real Emails Sent: ${esc(data.real_emails_sent)})</h3>
    <p class="muted">Click any row to inspect &amp; review its draft. Statuses: ${esc(JSON.stringify(data.status_counts))} &bull; High-Risk: ${esc(data.high_risk_count)}</p>
    <div style="max-height:260px;overflow:auto">
      <table><tr><th>ID</th><th>Subject</th><th>Category</th><th>Status</th><th>Risk</th><th>Citations</th></tr>${rows}</table>
    </div>
  </div>`;
}

function openBatchEmail(idx) {
  const d = (window._lastBatchDrafts || [])[idx];
  if (!d) return;
  const sel = document.getElementById('email');
  if (sel && d.email_id) sel.value = d.email_id;
  currentEmailObj = allEmails.find(x => x.id === d.email_id) || { id: d.email_id, subject: d.subject, from: d.from };
  runDraft({ email_id: d.email_id });
}

async function loadInboxStatus(btn = null) {
  const box = document.getElementById('inbox-status-out');
  const { ok, data } = await requestJson('/inbox/status', {}, btn, 'Refreshing...');
  if (!ok) {
    box.innerHTML = `<div class="alert alert-err">${esc(data.error || 'Failed to load inbox status')}</div>`;
    return;
  }
  const cats = (data.state && data.state.categories) || {};
  const summary = data.feedback_summary || {};
  const patterns = data.patterns || {};
  const rows = Object.keys({ ...cats, ...summary }).sort().map(cat => {
    const cs = cats[cat] || {};
    const fs = summary[cat] || {};
    const canTrial = cs.autonomy_eligible && !cs.autonomy_trial_enabled && !['billing', 'custom_work', 'account_access'].includes(cat);
    const btnHtml = canTrial ? `<button class="secondary" onclick="enableTrial('${esc(cat)}', this)">Enable Trial</button>` : (cs.autonomy_trial_enabled ? badge('Operator Approved', 'b-ok') : '<span class="muted">Blocked / &lt;20</span>');
    const ver = (patterns[cat] && patterns[cat].version) || 'inbox-template-v1';
    return `<tr><td><strong>${esc(cat)}</strong></td><td>${cs.consecutive_unchanged_sends || 0}/20</td><td>${cs.autonomy_eligible ? badge('Eligible', 'b-ok') : 'No'}</td><td>${cs.autonomy_trial_enabled ? badge('Active', 'b-ok') : 'Off'}</td><td>${fs.reviews || 0} (edits: ${fs.edits || 0}, rejects: ${fs.rejections || 0})</td><td><code>${esc(ver)}</code></td><td>${btnHtml}</td></tr>`;
  }).join('');
  box.innerHTML = `<div class="card">
    <h3>Category Feedback, Pattern Versions &amp; Autonomy Safeguards</h3>
    ${rows ? `<table><tr><th>Category</th><th>Unchanged Streak</th><th>Eligible</th><th>Trial</th><th>Feedback</th><th>Pattern Ver</th><th>Operator Action</th></tr>${rows}</table>` : '<p class="muted">No human reviews recorded yet. Review a draft above to track feedback and the 20-approval autonomy threshold.</p>'}
  </div>`;
}

async function enableTrial(category, btn) {
  const { ok, data } = await postJson('/inbox/autonomy/enable', { category, operator_approved: true }, btn, 'Enabling...');
  const box = document.getElementById('inbox-status-out');
  if (!ok || data.error) {
    box.insertAdjacentHTML('afterbegin', `<div class="alert alert-err">${esc(data.error || 'Unable to enable autonomy trial')}</div>`);
    return;
  }
  await loadInboxStatus();
  box.insertAdjacentHTML('afterbegin', `<div class="alert alert-ok">${esc(data.notice)}</div>`);
}

/* ---------------- 3. MEETING TO SCOPE ---------------- */
async function scopeMeeting(btn) {
  const pasted = document.getElementById('pasted-meeting').value.trim();
  const clientName = document.getElementById('pasted-client').value.trim();
  const payload = pasted
    ? { transcript: pasted, client: clientName || 'Pasted Client Transcript' }
    : { meeting_id: document.getElementById('meeting').value };

  const box = document.getElementById('meeting-out');
  box.innerHTML = '<div class="alert alert-info">Running 5-analyst pipeline and querying Knowledge Brain HTTP API...</div>';
  const { ok, data } = await postJson('/meetings/scope', payload, btn, 'Analyzing...');
  if (!ok || data.error) {
    box.innerHTML = `<div class="alert alert-err">${esc(data.error || 'Failed to generate scope')}</div>`;
    return;
  }

  const scope = data.scope;
  const proposal = data.proposal;
  currentScopeObj = scope;

  const featRows = (scope.features || []).map(f => {
    const cls = f.feasibility_status === 'verified' ? 'b-ok' : (f.feasibility_status === 'unsupported' ? 'b-bad' : 'b-warn');
    const cits = (f.citations || []).map(c => `<a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.title)}</a>`).join('<br>') || '<span class="muted">None</span>';
    return `<tr><td><strong>${esc(f.feature)}</strong><br><span class="muted">${esc(f.req_id || '')}</span></td><td>${badge(f.feasibility_status || f.feasibility, cls)}</td><td>${esc(f.evidence_quote || '-')}</td><td>${cits}</td></tr>`;
  }).join('');

  const taskRows = (scope.tasks || []).map(t =>
    `<tr><td>${esc(t.task)}</td><td>${esc(t.hours_min)}&ndash;${esc(t.hours_max)} hrs</td><td>${esc(t.assumption)}</td></tr>`
  ).join('');

  const traceHtml = (scope.agent_trace || []).map(s => badge(s.split(' ')[0], 'b-info')).join('');
  const warnHtml = (scope.warnings || []).length
    ? `<div class="alert alert-warn"><strong>Warnings:</strong><ul>${scope.warnings.map(w => `<li>${esc(w)}</li>`).join('')}</ul></div>`
    : '';

  box.innerHTML = `<div class="card">
    <div>
      ${badge('Client: ' + scope.client, 'b-info')}
      ${badge('Approval: ' + proposal.approval_status, 'b-warn')}
      ${badge('Estimated: ' + proposal.estimated_hours, 'b-info')}
      ${badge('Client Send Blocked', 'b-bad')}
    </div>
    <div style="margin-top:.4rem">${traceHtml}</div>
    <p class="muted">${esc(proposal.notice)}</p>
    ${warnHtml}
    <h3>Requirements &amp; Feasibility (via Knowledge Brain HTTP API)</h3>
    ${featRows ? `<table><tr><th>Requirement</th><th>Feasibility</th><th>Transcript Evidence</th><th>KB Citations</th></tr>${featRows}</table>` : '<p class="muted">No specific features extracted; discovery required.</p>'}
    <h3>Task-Level Hour Estimates</h3>
    <table><tr><th>Task</th><th>Hours</th><th>Assumption</th></tr>${taskRows}</table>
    <div class="cols2">
      <div><h3>Deliverables &amp; Objectives</h3><ul>${(proposal.objectives || []).map(o => `<li>${esc(o)}</li>`).join('')}</ul></div>
      <div><h3>Assumptions, Exclusions &amp; Risks</h3><ul>${(scope.assumptions || []).concat(scope.exclusions || [], scope.risks || []).map(r => `<li>${esc(r)}</li>`).join('')}</ul></div>
    </div>
    <div class="row">
      <button class="success" onclick="approveMeeting('approve', this)">Approve Baseline (Manual Delivery Only)</button>
      <button class="secondary" onclick="approveMeeting('request_changes', this)">Request Changes</button>
      <button class="danger" onclick="approveMeeting('reject', this)">Reject Scope</button>
    </div>
    <div id="meeting-approval-out"></div>
    ${rawDetails(data)}
  </div>`;
}

async function approveMeeting(decision, btn) {
  if (!currentScopeObj) return;
  const out = document.getElementById('meeting-approval-out');
  const { ok, data } = await postJson('/meetings/approve', {
    meeting_id: currentScopeObj.meeting_id || 'PASTED-MEETING',
    scope_version: currentScopeObj.scope_version || 1,
    decision,
    notes: 'Reviewed in UI',
  }, btn, 'Saving...');
  if (!ok || data.error) {
    out.innerHTML = `<div class="alert alert-err">${esc(data.error || 'Approval failed')}</div>`;
    return;
  }
  out.innerHTML = `<div class="alert ${decision === 'reject' ? 'alert-warn' : 'alert-ok'}">
    ${badge('Decision: ' + data.decision, decision === 'reject' ? 'b-bad' : 'b-ok')}
    ${badge('Status: ' + data.approval_status, 'b-info')}
    ${badge('Automated Client Send: Blocked', 'b-warn')}
  </div>`;
}

async function compareFollowUp(btn) {
  const pastedOrig = document.getElementById('pasted-meeting').value.trim();
  const pastedFu = document.getElementById('pasted-followup').value.trim();
  const payload = {
    meeting_id: document.getElementById('meeting').value,
    follow_up_meeting_id: document.getElementById('followup').value,
  };
  if (currentScopeObj && pastedOrig) payload.original_scope = currentScopeObj;
  if (pastedFu) payload.follow_up_transcript = pastedFu;

  const box = document.getElementById('followup-out');
  box.innerHTML = '<div class="alert alert-info">Comparing follow-up requirements against baseline and recalculating estimates...</div>';
  const { ok, data } = await postJson('/meetings/compare', payload, btn, 'Comparing...');
  if (!ok || data.error) {
    box.innerHTML = `<div class="alert alert-err">${esc(data.error || 'Comparison failed')}</div>`;
    return;
  }

  const changeRows = (data.changes || []).map(c => {
    const cls = c.change === 'added' ? 'b-info' : (c.change === 'out_of_scope' || c.change === 'removed_or_replaced' ? 'b-bad' : 'b-warn');
    return `<tr><td><strong>${esc(c.feature)}</strong></td><td>${badge(c.change, cls)}</td><td>${esc(c.scope_impact)}</td></tr>`;
  }).join('');
  const est = data.estimate_comparison || {};
  const revTasks = (est.revised_tasks || []).map(t =>
    `<tr><td>${esc(t.task)}</td><td>${esc(t.hours_min)}&ndash;${esc(t.hours_max)} hrs</td><td>${esc(t.assumption)}</td></tr>`
  ).join('');

  box.innerHTML = `<div class="card">
    <div>
      ${badge('Follow-Up Comparison', 'b-info')}
      ${badge(data.requires_reestimate ? 'Re-estimation Required' : 'No Scope Change', data.requires_reestimate ? 'b-warn' : 'b-ok')}
      ${badge('Approval: ' + data.approval_status, 'b-warn')}
      ${badge('Client Send Blocked', 'b-bad')}
    </div>
    <h3>Recalculated Effort</h3>
    <p>Original: <strong>${esc(est.original_hours_min)}&ndash;${esc(est.original_hours_max)} hrs</strong> &rarr;
       Revised: <strong>${esc(est.revised_hours_min)}&ndash;${esc(est.revised_hours_max)} hrs</strong>
       (Delta: <strong>${est.delta_hours_min >= 0 ? '+' : ''}${esc(est.delta_hours_min)} to ${est.delta_hours_max >= 0 ? '+' : ''}${esc(est.delta_hours_max)} hrs</strong>)</p>
    <h3>Detected Scope Changes</h3>
    ${changeRows ? `<table><tr><th>Feature</th><th>Change Type</th><th>Scope Impact</th></tr>${changeRows}</table>` : '<p class="muted">No additions, removals, modifications, or out-of-scope requests detected.</p>'}
    ${revTasks ? `<h3>Revised Task Estimates</h3><table><tr><th>Task</th><th>Hours</th><th>Assumption</th></tr>${revTasks}</table>` : ''}
    ${rawDetails(data)}
  </div>`;
}

async function load() {
  const hRes = await requestJson('/health');
  if (hRes.ok) {
    const h = hRes.data;
    const modeEl = document.getElementById('mode');
    if (h.mode === 'mock') {
      modeEl.textContent = `MOCK / SIMULATED MODE — deterministic local evidence (${h.articles_loaded} articles); zero live AI API calls.`;
      modeEl.className = 'mode-pill';
    } else {
      modeEl.textContent = `LIVE PROVIDER MODE (${h.mode}: ${h.model}) — verify citations before use.`;
      modeEl.className = 'mode-pill live';
    }
    document.getElementById('kpi-articles').textContent = h.articles_loaded ?? '—';
    document.getElementById('kpi-chunks').textContent = `${h.chunks_indexed || h.articles_loaded || 0} chunks indexed`;
    document.getElementById('kpi-ret').textContent = (h.retrieval_mode || 'hybrid').toUpperCase();
    document.getElementById('kpi-embed').textContent = h.embedding_backend || 'local_semantic_projection';
  }

  const eRes = await requestJson('/inbox/emails');
  if (eRes.ok && Array.isArray(eRes.data)) {
    allEmails = eRes.data;
    document.getElementById('kpi-emails').textContent = allEmails.length;
    document.getElementById('email').innerHTML = allEmails.map(x => `<option value="${esc(x.id)}">${esc(x.id)}: ${esc(x.subject)}</option>`).join('');
  }

  const mRes = await requestJson('/meetings');
  if (mRes.ok && Array.isArray(mRes.data)) {
    const m = mRes.data;
    document.getElementById('kpi-meetings').textContent = m.length;
    document.getElementById('meeting').innerHTML = m.filter(x => x.type === 'initial').map(x => `<option value="${esc(x.meeting_id)}">${esc(x.meeting_id)} — ${esc(x.client)}</option>`).join('');
    document.getElementById('followup').innerHTML = m.filter(x => x.type === 'follow_up').map(x => `<option value="${esc(x.meeting_id)}">${esc(x.client)}: ${esc(x.meeting_id)}</option>`).join('');
  }
  loadInboxStatus();
}
load();
</script>
</body>
</html>
"""


def create_app() -> Flask:
    app = create_knowledge_app()

    @app.get("/")
    def console() -> str:
        return render_template_string(CONSOLE_HTML)

    @app.get("/inbox/emails")
    def inbox_emails() -> Any:
        return jsonify(inbox.load_emails())

    @app.get("/inbox/status")
    def inbox_status() -> Any:
        return jsonify({
            "state": inbox.load_state(),
            "feedback_summary": inbox.feedback_summary(),
            "patterns": inbox.load_response_patterns(),
        })

    @app.post("/inbox/draft")
    def inbox_draft() -> Any:
        payload = request.get_json(silent=True) or {}
        if "email_id" in payload and not payload.get("body") and not payload.get("subject"):
            email_id = payload.get("email_id")
            email = next((item for item in inbox.load_emails() if item.get("id") == email_id), None)
            if email is None:
                return jsonify({"error": "Unknown email_id"}), 404
        else:
            subject = str(payload.get("subject", "")).strip()
            body = str(payload.get("body", "")).strip()
            if not subject and not body:
                return jsonify({"error": "Provide either email_id or pasted subject/body"}), 400
            email = {
                "id": str(payload.get("id") or "PASTED-EMAIL"),
                "from": str(payload.get("from") or "pasted-customer@example.test"),
                "subject": subject,
                "body": body,
                "provenance": "ui_pasted_email",
            }
        return jsonify(inbox.prepare_draft(email))

    @app.post("/inbox/process-all")
    def inbox_process_all() -> Any:
        return jsonify(inbox.process_all_emails())

    @app.post("/inbox/review")
    def inbox_review() -> Any:
        payload = request.get_json(silent=True) or {}
        email = payload.get("email")
        draft = payload.get("draft")
        decision = payload.get("decision")
        if not isinstance(email, dict) or not isinstance(draft, dict):
            return jsonify({"error": "email and draft objects are required"}), 400
        try:
            return jsonify(inbox.record_review(email, draft, decision, payload.get("edited_draft"), payload.get("final_sent_draft")))
        except ValueError as error:
            return jsonify({"error": str(error)}), 400

    @app.post("/inbox/autonomy/enable")
    def inbox_autonomy_enable() -> Any:
        payload = request.get_json(silent=True) or {}
        category = str(payload.get("category", "")).strip()
        operator_approved = bool(payload.get("operator_approved", False))
        try:
            return jsonify(inbox.enable_autonomy_trial(category, operator_approved))
        except ValueError as error:
            return jsonify({"error": str(error)}), 400

    @app.post("/inbox/patterns")
    def inbox_patterns() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            saved = inbox.promote_response_pattern(
                category=str(payload.get("category", "")),
                greeting=str(payload.get("greeting", "")),
                closing=str(payload.get("closing", "")),
                version=str(payload.get("version", "")),
            )
            return jsonify(saved), 200
        except ValueError as error:
            return jsonify({"error": str(error)}), 400

    @app.get("/meetings")
    def list_meetings() -> Any:
        return jsonify(meetings.load_meetings())

    @app.post("/meetings/scope")
    def meeting_scope() -> Any:
        payload = request.get_json(silent=True) or {}
        pasted_transcript = str(payload.get("transcript", "")).strip()
        if pasted_transcript:
            meeting_obj = {
                "meeting_id": str(payload.get("meeting_id") or "PASTED-MEETING"),
                "client": str(payload.get("client") or "Pasted Client Transcript"),
                "type": "initial",
                "transcript": pasted_transcript,
                "provenance": "ui_pasted_transcript",
            }
        else:
            try:
                meeting_obj = meetings.load_transcript_by_id(payload.get("meeting_id", ""))
            except KeyError:
                return jsonify({"error": "Unknown meeting_id"}), 404
        scope = meetings.create_scope(meeting_obj)
        return jsonify({"scope": scope, "proposal": meetings.create_proposal(scope)})

    @app.post("/meetings/compare")
    def meeting_compare() -> Any:
        payload = request.get_json(silent=True) or {}
        if isinstance(payload.get("original_scope"), dict):
            original_scope = payload["original_scope"]
        else:
            try:
                original_scope = meetings.create_scope(meetings.load_transcript_by_id(payload.get("meeting_id", "")))
            except KeyError:
                return jsonify({"error": "Unknown meeting_id"}), 404

        pasted_followup = str(payload.get("follow_up_transcript", "")).strip()
        if pasted_followup:
            follow_up = {
                "meeting_id": str(payload.get("follow_up_meeting_id") or "PASTED-FOLLOWUP"),
                "client": original_scope.get("client", "Client"),
                "type": "follow_up",
                "transcript": pasted_followup,
                "provenance": "ui_pasted_followup",
            }
        else:
            try:
                follow_up = meetings.load_transcript_by_id(payload.get("follow_up_meeting_id", ""))
            except KeyError:
                return jsonify({"error": "Unknown meeting_id or follow_up_meeting_id"}), 404
            if follow_up.get("type") != "follow_up":
                return jsonify({"error": "follow_up_meeting_id must identify a follow-up meeting"}), 400

        return jsonify(meetings.compare_follow_up(original_scope, follow_up))

    @app.post("/meetings/approve")
    def meeting_approve() -> Any:
        payload = request.get_json(silent=True) or {}
        meeting_id = str(payload.get("meeting_id", "")).strip()
        decision = str(payload.get("decision", "")).strip()
        if not meeting_id:
            return jsonify({"error": "meeting_id is required"}), 400
        try:
            record = meetings.record_scope_approval(
                meeting_id=meeting_id,
                decision=decision,
                reviewer=str(payload.get("reviewer") or "operator"),
                notes=str(payload.get("notes") or ""),
                scope_version=int(payload.get("scope_version") or 1),
            )
            return jsonify(record), 200
        except ValueError as error:
            return jsonify({"error": str(error)}), 400

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all AI Tech Consultant workflows.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    os.environ.setdefault("KNOWLEDGE_BRAIN_URL", f"http://{args.host}:{args.port}/ask")
    create_app().run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
