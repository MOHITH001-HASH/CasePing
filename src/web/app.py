"""Hardened Flask web UI + async REST API with startup index caching, LRU results, and rate limits."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import os
import secrets
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

_ROOT_DIR = str(Path(__file__).resolve().parents[2])
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from flask import Flask, jsonify, render_template_string, request, send_file, session

from src.config import Settings
from src.export_pdf import export_case_note_pdf, render_case_note_markdown, save_debug_log
from src.llm.client import GeminiAndGroqClient
from src.pipeline import CasePingPipeline
from src.storage.bm25_index import BM25Index
from src.storage.sqlite_store import SQLiteLawStore

logger = logging.getLogger(__name__)

_MAX_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB
_MAX_PDF_PAGES = 25
_MAX_CASE_CHARS = 25_000
_MAX_CACHE_ENTRIES = 128
_MAX_JOB_RECORDS = 128
_MAX_IN_FLIGHT_JOBS = 20
_OUTPUT_TTL_SECONDS = 3600
_MAX_OUTPUT_FILES = 100

HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CasePing — Legal Research Workspace</title>
  <style>
    :root {
      --bg: #f3f7f4;
      --surface: #ffffff;
      --surface-soft: #f3f8f5;
      --ink: #131c18;
      --muted: #5a6b65;
      --border: #dce5df;
      --input-border: #cedad3;
      --teal: #0f5c54;
      --teal-hover: #0b4741;
      --mint: #e4efea;
      --mint-text: #0f5c54;
      --amber-bg: #fcf2df;
      --amber-border: #f3deb8;
      --amber-ink: #7a4b12;
      --serif: Georgia, Cambria, "Times New Roman", Times, serif;
      --sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--sans);
      background: var(--bg);
      color: var(--ink);
      font-size: 14.5px;
      line-height: 1.5;
    }
    .topbar {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
    }
    .topbar-inner {
      max-width: 1120px;
      margin: 0 auto;
      padding: 0.75rem 1.5rem;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 0.65rem;
      font-weight: 700;
      font-size: 1.15rem;
      color: var(--ink);
      text-decoration: none;
    }
    .brand-icon {
      width: 34px;
      height: 34px;
      border-radius: 9px;
      background: var(--teal);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      color: #ffffff;
      flex-shrink: 0;
    }
    .workspace-pill {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      background: var(--mint);
      color: var(--mint-text);
      padding: 0.35rem 0.85rem;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 500;
    }
    .workspace-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #147a6e;
    }
    .page {
      max-width: 1120px;
      margin: 0 auto;
      padding: 2rem 1.5rem 3rem;
    }
    .eyebrow {
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--teal);
      margin-bottom: 0.35rem;
    }
    h1.hero-title {
      font-family: var(--serif);
      font-size: 2.35rem;
      font-weight: 500;
      line-height: 1.15;
      margin: 0 0 0.5rem;
      letter-spacing: -0.015em;
      color: var(--ink);
    }
    .hero-sub {
      margin: 0 0 1.75rem;
      color: var(--muted);
      font-size: 0.98rem;
    }
    .layout-row {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 300px;
      gap: 1.5rem;
      align-items: start;
      margin-bottom: 2rem;
    }
    @media (max-width: 900px) {
      .layout-row { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.5rem;
      box-shadow: 0 1px 2px rgba(19, 28, 24, 0.03);
    }
    .card-title {
      margin: 0 0 0.2rem;
      font-size: 1.18rem;
      font-weight: 700;
      color: var(--ink);
    }
    .card-sub {
      margin: 0 0 1.15rem;
      color: var(--muted);
      font-size: 0.88rem;
    }
    .sample-box {
      background: var(--surface-soft);
      border: 1px solid #e1ebe5;
      border-radius: 12px;
      padding: 1rem 1.1rem;
      margin-bottom: 1.15rem;
    }
    .sample-row {
      display: flex;
      gap: 0.75rem;
      align-items: center;
    }
    .sample-row select { flex: 1; }
    .two-col {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1rem;
      margin-bottom: 1rem;
    }
    @media (max-width: 640px) {
      .two-col { grid-template-columns: 1fr; }
    }
    .field {
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
      margin-bottom: 1rem;
    }
    .two-col .field { margin-bottom: 0; }
    .field-label {
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--ink);
    }
    input[type=text], input[type=password], select {
      width: 100%;
      height: 42px;
      padding: 0.5rem 0.75rem;
      border: 1px solid var(--input-border);
      border-radius: 10px;
      font-family: inherit;
      font-size: 0.92rem;
      color: var(--ink);
      background: #ffffff;
    }
    input[type=text]:focus, input[type=password]:focus, select:focus, textarea:focus {
      outline: 2px solid rgba(15, 92, 84, 0.2);
      border-color: var(--teal);
    }
    .check-row {
      display: inline-flex;
      align-items: center;
      gap: 0.55rem;
      font-size: 0.9rem;
      color: var(--ink);
      margin-bottom: 1rem;
      cursor: pointer;
    }
    .check-row input[type=checkbox] {
      width: 16px;
      height: 16px;
      accent-color: var(--teal);
      margin: 0;
    }
    .file-row {
      display: flex;
      align-items: center;
      gap: 0.75rem;
      flex-wrap: wrap;
    }
    input[type=file] {
      font-family: inherit;
      font-size: 0.84rem;
      color: var(--muted);
    }
    input[type=file]::file-selector-button {
      height: 36px;
      padding: 0 1rem;
      margin-right: 0.75rem;
      border: 1px solid #d2e2da;
      border-radius: 10px;
      background: var(--mint);
      color: var(--mint-text);
      font-weight: 600;
      font-size: 0.86rem;
      cursor: pointer;
    }
    input[type=file]::file-selector-button:hover {
      background: #d7e7e0;
    }
    .file-hint {
      font-size: 0.82rem;
      color: var(--muted);
    }
    textarea {
      width: 100%;
      min-height: 130px;
      padding: 0.75rem 0.85rem;
      border: 1px solid var(--input-border);
      border-radius: 10px;
      font-family: inherit;
      font-size: 0.92rem;
      line-height: 1.5;
      color: var(--ink);
      resize: vertical;
      background: #ffffff;
    }
    .btn-row {
      display: flex;
      align-items: center;
      gap: 0.75rem;
      flex-wrap: wrap;
    }
    .btn-primary {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 0.45rem;
      height: 40px;
      padding: 0 1.2rem;
      border: 1px solid var(--teal);
      border-radius: 10px;
      background: var(--teal);
      color: #ffffff;
      font-family: inherit;
      font-size: 0.9rem;
      font-weight: 600;
      text-decoration: none;
      cursor: pointer;
      white-space: nowrap;
    }
    .btn-primary:hover { background: var(--teal-hover); }
    .btn-primary:disabled { opacity: 0.65; cursor: wait; }
    .btn-outline {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 0.45rem;
      height: 40px;
      padding: 0 1.1rem;
      border: 1px solid var(--input-border);
      border-radius: 10px;
      background: #ffffff;
      color: var(--ink);
      font-family: inherit;
      font-size: 0.9rem;
      font-weight: 600;
      text-decoration: none;
      cursor: pointer;
      white-space: nowrap;
    }
    .btn-outline:hover { background: #f8faf9; }
    .btn-disabled {
      opacity: 0.55;
      pointer-events: none;
      cursor: default;
    }
    .sidebar {
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
    }
    .serif-title {
      font-family: var(--serif);
      font-size: 1.22rem;
      font-weight: 500;
      margin: 0 0 0.25rem;
      color: var(--ink);
    }
    .statute-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      margin-top: 0.85rem;
    }
    .statute-pill {
      display: inline-flex;
      align-items: center;
      padding: 0.28rem 0.68rem;
      border-radius: 999px;
      background: var(--mint);
      color: var(--mint-text);
      font-size: 0.8rem;
      font-weight: 600;
    }
    .index-note {
      margin-top: 0.85rem;
      font-size: 0.78rem;
      color: var(--muted);
    }
    .callout-amber {
      background: var(--amber-bg);
      border: 1px solid var(--amber-border);
      border-radius: 14px;
      padding: 1.15rem 1.25rem;
      color: var(--amber-ink);
    }
    .callout-amber h3 {
      margin: 0 0 0.35rem;
      font-size: 0.95rem;
      font-weight: 700;
      color: var(--amber-ink);
    }
    .callout-amber p {
      margin: 0;
      font-size: 0.86rem;
      line-height: 1.48;
    }
    .results-heading {
      font-family: var(--serif);
      font-size: 1.65rem;
      font-weight: 500;
      margin: 0 0 0.25rem;
      color: var(--ink);
    }
    .results-sub {
      margin: 0 0 1rem;
      color: var(--muted);
      font-size: 0.9rem;
    }
    .badge-soft {
      display: inline-flex;
      align-items: center;
      padding: 0.25rem 0.7rem;
      border-radius: 999px;
      background: var(--mint);
      color: var(--mint-text);
      font-size: 0.78rem;
      font-weight: 600;
      margin: 0.35rem 0 0.85rem;
    }
    .divider {
      border: 0;
      border-top: 1px solid #e7eeea;
      margin: 1rem 0;
    }
    .subhead {
      font-size: 0.94rem;
      font-weight: 700;
      color: var(--ink);
      margin: 0 0 0.25rem;
    }
    .muted-copy {
      margin: 0;
      color: var(--muted);
      font-size: 0.88rem;
    }
    .section-ref-box {
      background: var(--surface-soft);
      border: 1px solid #e1ebe5;
      border-radius: 12px;
      padding: 1rem 1.1rem;
      margin-top: 0.65rem;
    }
    .section-ref-title {
      margin: 0 0 0.25rem;
      font-size: 0.92rem;
      font-weight: 700;
      color: var(--teal);
    }
    pre.note-body {
      margin: 0.5rem 0 0;
      font-family: var(--sans);
      font-size: 0.88rem;
      line-height: 1.55;
      white-space: pre-wrap;
      color: var(--ink);
    }
    .error-banner {
      background: #fef2f2;
      border: 1px solid #fecaca;
      color: #991b1b;
      padding: 0.85rem 1rem;
      border-radius: 10px;
      margin-bottom: 1.25rem;
      font-size: 0.9rem;
    }
    .status-banner {
      background: var(--mint);
      border: 1px solid #cce0d7;
      color: var(--mint-text);
      padding: 0.7rem 1rem;
      border-radius: 10px;
      margin-bottom: 1rem;
      font-size: 0.88rem;
      display: none;
    }
    footer.workspace-footer {
      margin-top: 2rem;
      font-size: 0.8rem;
      color: var(--muted);
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a href="/" class="brand">
        <span class="brand-icon" aria-hidden="true">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 3v18" />
            <path d="M5 7h14" />
            <path d="M3 14l2-7 2 7a2 2 0 0 1-4 0Z" />
            <path d="M17 14l2-7 2 7a2 2 0 0 1-4 0Z" />
            <path d="M8 21h8" />
          </svg>
        </span>
        <span>CasePing</span>
      </a>
      <span class="workspace-pill"><span class="workspace-dot"></span>Case workspace</span>
    </div>
  </header>

  <main class="page">
    <div class="eyebrow">Legal research workspace</div>
    <h1 class="hero-title">From case facts to applicable sections.</h1>
    <p class="hero-sub">Prepare a case file and explore relevant Indian statutory provisions for professional review.</p>

    <div id="error-box" class="error-banner" {% if not error %}style="display:none"{% endif %}>
      <strong>Error:</strong> <span id="error-text">{{ error }}</span>
    </div>

    <div class="layout-row">
      <section class="card">
        <h2 class="card-title">Case analysis</h2>
        <p class="card-sub">Start with a sample or enter your own case details.</p>

        <form method="get" class="sample-box">
          <div class="field-label" style="margin-bottom: 0.45rem;">Load sample case</div>
          <div class="sample-row">
            <select name="sample" aria-label="Load sample case">
              <option value="">Choose a sample</option>
              {% for key, label in sample_options %}
                <option value="{{ key }}" {% if selected_sample == key %}selected{% endif %}>{{ label }}</option>
              {% endfor %}
            </select>
            <input type="hidden" name="provider" value="{{ provider }}" />
            <input type="hidden" name="custom_act" value="{{ custom_act }}" />
            <button type="submit" class="btn-primary">Load sample</button>
          </div>
        </form>

        <form id="analyze-form" method="post" enctype="multipart/form-data">
          <input type="hidden" name="csrf_token" id="csrf_token" value="{{ csrf_token }}" />
          {% if token_required %}
            <label class="field">
              <span class="field-label">Workspace access code</span>
              <input type="password" name="access_token" value="" placeholder="Required access code" required />
            </label>
          {% endif %}
          <div class="two-col">
            <label class="field">
              <span class="field-label">Case ID</span>
              <input type="text" name="case_id" value="{{ case_id }}" maxlength="80" />
            </label>
            <label class="field">
              <span class="field-label">LLM provider</span>
              <select name="provider">
                <option value="gemini" {% if provider == 'gemini' %}selected{% endif %}>Gemini (with Groq fallback)</option>
                <option value="groq" {% if provider == 'groq' %}selected{% endif %}>Groq (fast free tier)</option>
              </select>
            </label>
          </div>

          <label class="field">
            <span class="field-label">Override act (optional)</span>
            <input type="text" name="custom_act" value="{{ custom_act }}" placeholder="e.g. SYNTHETIC" maxlength="40" />
          </label>

          <label class="check-row">
            <input type="checkbox" name="include_illustrations" {% if include_illustrations %}checked{% endif %} />
            <span>Include statutory illustrations</span>
          </label>

          <div class="field">
            <span class="field-label">Upload case file</span>
            <div class="file-row">
              <input type="file" name="case_file" accept=".txt,.pdf" />
              <span class="file-hint">TXT or PDF (max 2 MB, 25 pages)</span>
            </div>
          </div>

          <label class="field">
            <span class="field-label">Case facts</span>
            <textarea id="case_text" name="case_text" maxlength="25000" placeholder="Paste the relevant facts of the case here...">{{ case_text }}</textarea>
          </label>

          <div class="btn-row">
            <button id="submit-btn" type="submit" class="btn-primary">Analyse case &rarr;</button>
            <button type="button" class="btn-outline" onclick="document.getElementById('case_text').value='';">Clear text</button>
          </div>
        </form>
      </section>

      <aside class="sidebar">
        <div class="card">
          <h2 class="serif-title">Available statutes</h2>
          <p class="card-sub" style="margin-bottom: 0;">Research indexes in the workspace.</p>
          {% set act_labels = {
            'BNS': 'BNS',
            'IPC': 'IPC',
            'CONTRACT_1872': 'Contract',
            'CONSUMER_2019': 'Consumer',
            'HMA_1955': 'HMA',
            'SMA_1954': 'SMA',
            'SPECIFIC_RELIEF_1963': 'Specific Relief',
            'TPA_1882': 'TPA'
          } %}
          <div class="statute-pills">
            {% for act_name in loaded_acts %}
              {% if act_name != 'SYNTHETIC' %}
                <span class="statute-pill">{{ act_labels.get(act_name, act_name) }}</span>
              {% endif %}
            {% else %}
              <span class="muted-copy">None</span>
            {% endfor %}
          </div>
          <div class="index-note">Search mode: {{ 'Hybrid BM25 + Vector' if vectors_ready else 'BM25 index active' }}</div>
        </div>

        <div class="callout-amber">
          <h3>For professional review</h3>
          <p>Suggested sections require review by a qualified lawyer. This tool does not provide legal advice.</p>
        </div>
      </aside>
    </div>

    <h2 class="results-heading">Analysis results</h2>
    <p class="results-sub">Review suggested provisions and export the case note.</p>

    <div id="status-banner" class="status-banner"></div>

    <div class="btn-row" style="margin-bottom: 1.25rem;">
      <span id="download-pdf-slot">
        {% if pdf_filename %}
          <a class="btn-primary" href="/download/{{ pdf_filename }}">&darr; Download PDF case note</a>
        {% else %}
          <span class="btn-primary btn-disabled">&darr; Download PDF case note</span>
        {% endif %}
      </span>
      <span id="download-debug-slot">
        {% if debug_filename %}
          <a class="btn-outline" href="/download/{{ debug_filename }}">&darr; Download debug log (JSON)</a>
        {% else %}
          <span class="btn-outline btn-disabled">&darr; Download debug log (JSON)</span>
        {% endif %}
      </span>
    </div>

    <div class="layout-row" style="margin-bottom: 0;">
      <section class="card">
        <h3 class="card-title">Case note</h3>
        <span class="badge-soft" id="review-badge">Professional review</span>

        <div id="note-output-container">
          {% if markdown_output %}
            <hr class="divider" />
            <div class="section-ref-box">
              <div class="section-ref-title">Generated case note</div>
              <pre class="note-body">{{ markdown_output }}</pre>
            </div>
          {% else %}
            <div style="margin-top: 0.25rem;">
              <div class="subhead">Case summary</div>
              <p class="muted-copy">A concise summary of the submitted facts appears here.</p>
            </div>
            <hr class="divider" />
            <div>
              <div class="subhead">Suggested sections</div>
              <div class="section-ref-box">
                <div class="section-ref-title">Section reference</div>
                <p class="muted-copy">Supporting facts, reasoning and statutory text appear here.</p>
              </div>
            </div>
          {% endif %}
        </div>
      </section>

      <aside class="sidebar">
        <div class="callout-amber">
          <h3>Review reminder</h3>
          <p>Verify all suggestions against official statutory sources.</p>
        </div>
      </aside>
    </div>

    <footer class="workspace-footer">CasePing &middot; Legal research workspace</footer>
  </main>

  <script>
    (function () {
      const form = document.getElementById("analyze-form");
      if (!form || !window.fetch) return;

      const submitBtn = document.getElementById("submit-btn");
      const errorBox = document.getElementById("error-box");
      const errorText = document.getElementById("error-text");
      const statusBanner = document.getElementById("status-banner");
      const pdfSlot = document.getElementById("download-pdf-slot");
      const debugSlot = document.getElementById("download-debug-slot");
      const noteContainer = document.getElementById("note-output-container");

      function escapeHtml(str) {
        const div = document.createElement("div");
        div.textContent = str;
        return div.innerHTML;
      }

      function renderResult(data, fromLocalBackup) {
        if (data.pdf_filename) {
          pdfSlot.innerHTML = '<a class="btn-primary" href="/download/' + encodeURIComponent(data.pdf_filename) + '">&darr; Download PDF case note</a>';
        } else {
          pdfSlot.innerHTML = '<span class="btn-primary btn-disabled">&darr; Download PDF case note</span>';
        }
        if (data.debug_filename) {
          debugSlot.innerHTML = '<a class="btn-outline" href="/download/' + encodeURIComponent(data.debug_filename) + '">&darr; Download debug log (JSON)</a>';
        } else {
          debugSlot.innerHTML = '<span class="btn-outline btn-disabled">&darr; Download debug log (JSON)</span>';
        }
        noteContainer.innerHTML =
          '<hr class="divider" />' +
          '<div class="section-ref-box">' +
            '<div class="section-ref-title">' + (fromLocalBackup ? 'Recovered browser note' : 'Generated case note') + '</div>' +
            '<pre class="note-body">' + escapeHtml(data.markdown_output || '') + '</pre>' +
          '</div>';
      }

      // Crash resilience: if no server-rendered output is present, show subtle notice if a local note exists
      {% if not markdown_output %}
      try {
        const saved = localStorage.getItem("caseping_last_note");
        if (saved) {
          const parsed = JSON.parse(saved);
          if (parsed && parsed.markdown_output) {
            statusBanner.style.display = "block";
            statusBanner.innerHTML = 'Saved note found in this browser. <a href="#" id="restore-local" style="color:inherit;font-weight:700;">Restore last note</a>';
            document.getElementById("restore-local").addEventListener("click", function (ev) {
              ev.preventDefault();
              renderResult({ markdown_output: parsed.markdown_output }, true);
              statusBanner.style.display = "none";
            });
          }
        }
      } catch (_) {}
      {% endif %}

      async function pollJob(jobId) {
        for (let i = 0; i < 150; i++) {
          await new Promise((r) => setTimeout(r, 1200));
          const res = await fetch("/api/jobs/" + encodeURIComponent(jobId), { credentials: "same-origin" });
          const data = await res.json();
          if (data.status === "done") {
            statusBanner.style.display = "block";
            statusBanner.textContent = data.cached
              ? "Loaded from workspace result cache in <50ms (0 LLM calls)."
              : "Analysis complete.";
            renderResult(data, false);
            try {
              localStorage.setItem("caseping_last_note", JSON.stringify({
                markdown_output: data.markdown_output,
                saved_at: Date.now()
              }));
            } catch (_) {}
            submitBtn.disabled = false;
            submitBtn.innerHTML = "Analyse case &rarr;";
            return;
          }
          if (data.status === "error" || !res.ok) {
            throw new Error(data.error || "Analysis failed.");
          }
          statusBanner.style.display = "block";
          statusBanner.textContent = data.status === "running"
            ? "Analysing facts, statutory sections, and guardrails..."
            : "Queued for analysis...";
        }
        throw new Error("Analysis timed out while waiting in queue.");
      }

      form.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        errorBox.style.display = "none";
        statusBanner.style.display = "block";
        statusBanner.textContent = "Submitting case for analysis...";
        submitBtn.disabled = true;
        submitBtn.textContent = "Analysing...";

        try {
          const fd = new FormData(form);
          const res = await fetch("/api/analyze", {
            method: "POST",
            body: fd,
            credentials: "same-origin"
          });
          const data = await res.json();
          if (!res.ok) {
            throw new Error(data.error || ("Request rejected (" + res.status + ")"));
          }
          if (data.status === "done") {
            statusBanner.textContent = data.cached
              ? "Loaded from workspace result cache in <50ms (0 LLM calls)."
              : "Analysis complete.";
            renderResult(data, false);
            try {
              localStorage.setItem("caseping_last_note", JSON.stringify({
                markdown_output: data.markdown_output,
                saved_at: Date.now()
              }));
            } catch (_) {}
            submitBtn.disabled = false;
            submitBtn.innerHTML = "Analyse case &rarr;";
            return;
          }
          await pollJob(data.job_id);
        } catch (err) {
          statusBanner.style.display = "none";
          errorText.textContent = err && err.message ? err.message : "Unable to analyse case.";
          errorBox.style.display = "block";
          submitBtn.disabled = false;
          submitBtn.innerHTML = "Analyse case &rarr;";
        }
      });
    })();
  </script>
</body>
</html>
"""


class _ResultLRUCache:
    """Thread-safe O(1) bounded LRU cache mapping input digest -> generated markdown + artifacts."""

    def __init__(self, max_entries: int = _MAX_CACHE_ENTRIES) -> None:
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._data: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            val = self._data.get(key)
            if val is None:
                return None
            self._data.move_to_end(key)
            return dict(val)

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._data[key] = dict(value)
            self._data.move_to_end(key)
            while len(self._data) > self._max_entries:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class _SlidingWindowRateLimiter:
    """Bounded-memory O(1) amortized sliding-window rate limiter per client IP."""

    def __init__(self, *, per_minute: int, per_day: int, max_clients: int = 2048) -> None:
        self.per_minute = per_minute
        self.per_day = per_day
        self.max_clients = max_clients
        self._lock = threading.Lock()
        self._clients: OrderedDict[str, deque[float]] = OrderedDict()

    def allow(self, client_ip: str) -> tuple[bool, int]:
        if self.per_minute <= 0 and self.per_day <= 0:
            return True, 0
        now = time.monotonic()
        with self._lock:
            dq = self._clients.get(client_ip)
            if dq is None:
                dq = deque()
                self._clients[client_ip] = dq
                while len(self._clients) > self.max_clients:
                    self._clients.popitem(last=False)
            else:
                self._clients.move_to_end(client_ip)

            day_cutoff = now - 86400.0
            while dq and dq[0] < day_cutoff:
                dq.popleft()

            if self.per_day > 0 and len(dq) >= self.per_day:
                retry = max(1, int(86400.0 - (now - dq[0])))
                return False, retry

            if self.per_minute > 0:
                min_cutoff = now - 60.0
                recent_count = 0
                oldest_recent = now
                for ts in reversed(dq):
                    if ts >= min_cutoff:
                        recent_count += 1
                        oldest_recent = ts
                    else:
                        break
                if recent_count >= self.per_minute:
                    retry = max(1, int(60.0 - (now - oldest_recent)))
                    return False, retry

            dq.append(now)
            return True, 0


def _discover_samples(data_dir: Path) -> dict[str, tuple[str, str, str]]:
    """Return {sample_key: (label, case_id, text)} from data/samples and data/cases."""
    samples: dict[str, tuple[str, str, str]] = {}
    samples_dir = data_dir / "samples"
    if samples_dir.exists():
        for p in sorted(samples_dir.glob("*.txt")):
            key = f"sample:{p.stem}"
            samples[key] = (f"[Sample] {p.stem}", p.stem, p.read_text(encoding="utf-8").strip())

    cases_dir = data_dir / "cases"
    if cases_dir.exists():
        for p in sorted(cases_dir.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            cid = str(data.get("case_id", p.stem))
            key = f"case:{p.stem}"
            samples[key] = (f"[Eval Case] {cid}", cid, str(data.get("text", "")).strip())
    return samples


def _read_uploaded_file(file_storage) -> str:
    """Safely read .txt or .pdf uploads within size and page limits."""
    filename = (file_storage.filename or "").lower()
    raw = file_storage.read(_MAX_UPLOAD_BYTES + 1)
    if not raw:
        return ""
    if len(raw) > _MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded file exceeds the 2 MB limit.")
    if filename.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        if len(reader.pages) > _MAX_PDF_PAGES:
            raise ValueError(f"Uploaded PDF exceeds the {_MAX_PDF_PAGES}-page limit.")
        extracted = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        return extracted[:_MAX_CASE_CHARS]
    if not filename.endswith(".txt"):
        raise ValueError("Only .txt and .pdf case files are supported.")
    return raw.decode("utf-8", errors="replace").strip()[:_MAX_CASE_CHARS]


def _client_ip() -> str:
    fwd = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    return fwd or (request.remote_addr or "unknown")


def _cleanup_web_outputs(web_outputs_dir: Path) -> None:
    """Prune expired web-generated files in outputs/web/ only (never touches outputs/)."""
    try:
        now = time.time()
        files = sorted(
            (p for p in web_outputs_dir.iterdir() if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        remaining: list[Path] = []
        for p in files:
            if (now - p.stat().st_mtime) > _OUTPUT_TTL_SECONDS:
                p.unlink(missing_ok=True)
            else:
                remaining.append(p)
        while len(remaining) > _MAX_OUTPUT_FILES:
            oldest = remaining.pop(0)
            oldest.unlink(missing_ok=True)
    except OSError:
        pass


def create_app(
    *,
    settings: Settings | None = None,
    llm_clients: dict[str, Any] | None = None,
) -> Flask:
    app = Flask(__name__)
    app.secret_key = os.getenv("SECRET_KEY") or secrets.token_hex(32)
    app.config["MAX_CONTENT_LENGTH"] = _MAX_UPLOAD_BYTES
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    base_settings = settings or Settings()
    web_outputs_dir = base_settings.project_root / "outputs" / "web"
    web_outputs_dir.mkdir(parents=True, exist_ok=True)

    # Preload SQLite corpus + BM25 JSON/PKL indexes ONCE at startup (eliminates per-POST disk load).
    store = SQLiteLawStore(base_settings.sqlite_path, preload=True)
    bm25_indexes = BM25Index.discover_indexes(base_settings.processed_dir)
    loaded_acts = sorted(bm25_indexes.keys())

    vectors_ready = (base_settings.chroma_dir / "chroma.sqlite3").exists()
    vector_store = None
    if vectors_ready and os.getenv("DISABLE_VECTORS", "").strip().lower() not in {"1", "true", "yes"}:
        try:
            from src.storage.vector_store import ChromaVectorStore

            vector_store = ChromaVectorStore(base_settings.chroma_dir, base_settings.embedding_model)
        except Exception:
            vectors_ready = False
            vector_store = None

    shared_llms: dict[str, Any] = dict(llm_clients or {})
    llm_lock = threading.Lock()

    def _get_llm(provider_name: str):
        key = provider_name.lower()
        with llm_lock:
            if key not in shared_llms:
                shared_llms[key] = GeminiAndGroqClient(Settings(llm_provider=key))
            return shared_llms[key]

    samples = _discover_samples(base_settings.data_dir)
    sample_options = [(k, v[0]) for k, v in samples.items()]

    access_token = os.getenv("CASEPING_ACCESS_TOKEN", "").strip()
    per_min = int(os.getenv("CASEPING_RATE_LIMIT_PER_MIN", "6"))
    per_day = int(os.getenv("CASEPING_RATE_LIMIT_PER_DAY", "60"))
    rate_limiter = _SlidingWindowRateLimiter(per_minute=per_min, per_day=per_day)
    result_cache = _ResultLRUCache(max_entries=_MAX_CACHE_ENTRIES)

    executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="caseping-worker")
    app.extensions["caseping_executor"] = executor
    jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
    jobs_lock = threading.Lock()

    def _get_csrf_token() -> str:
        tok = session.get("_csrf_token")
        if not tok:
            tok = secrets.token_urlsafe(24)
            session["_csrf_token"] = tok
        return tok

    def _verify_csrf() -> bool:
        expected = session.get("_csrf_token", "")
        provided = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
        return bool(expected and provided and hmac.compare_digest(str(expected), str(provided)))

    def _verify_access_token() -> bool:
        if not access_token:
            return True
        provided = request.form.get("access_token") or request.headers.get("X-Access-Token", "")
        return bool(provided and hmac.compare_digest(access_token, str(provided).strip()))

    def _cache_key(
        case_text: str, provider: str, custom_act: str, include_illustrations: bool
    ) -> str:
        norm = " ".join(case_text.split())
        raw = f"{norm}|{provider.lower()}|{custom_act.upper()}|{int(include_illustrations)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _execute_analysis(
        *,
        case_id: str,
        case_text: str,
        provider: str,
        custom_act: str,
        include_illustrations: bool,
    ) -> dict[str, Any]:
        c_key = _cache_key(case_text, provider, custom_act, include_illustrations)
        cached = result_cache.get(c_key)
        if cached is not None:
            pdf_ok = (web_outputs_dir / cached["pdf_filename"]).exists()
            dbg_ok = (web_outputs_dir / cached["debug_filename"]).exists()
            if pdf_ok and dbg_ok:
                cached["cached"] = True
                return cached

        run_settings = replace(base_settings, llm_provider=provider)
        pipeline = CasePingPipeline(
            settings=run_settings,
            store=store,
            bm25_indexes=bm25_indexes,
            llm=_get_llm(provider),
            vector_store=vector_store,
            reranker=None,
        )
        note, _ = pipeline.run(
            case_id=case_id,
            case_text=case_text,
            custom_act=custom_act or None,
        )
        markdown_output = render_case_note_markdown(
            note, include_illustrations=include_illustrations
        )
        safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in case_id)[:40] or "case"
        unique = secrets.token_hex(6)
        pdf_filename = f"{safe_id}_{unique}.pdf"
        debug_filename = f"{safe_id}_{unique}_debug.json"
        export_case_note_pdf(
            note,
            web_outputs_dir / pdf_filename,
            include_illustrations=include_illustrations,
        )
        save_debug_log(note, web_outputs_dir / debug_filename)
        _cleanup_web_outputs(web_outputs_dir)

        payload = {
            "markdown_output": markdown_output,
            "pdf_filename": pdf_filename,
            "debug_filename": debug_filename,
            "cached": False,
        }
        result_cache.put(c_key, payload)
        return payload

    def _parse_and_validate_submission() -> tuple[dict[str, Any] | None, str | None, int]:
        if not _verify_csrf():
            return None, "Invalid or expired form session. Refresh the page and try again.", 403
        if not _verify_access_token():
            return None, "Invalid workspace access code.", 401

        allowed, retry_s = rate_limiter.allow(_client_ip())
        if not allowed:
            return None, f"Rate limit reached. Please retry in {retry_s} seconds.", 429

        case_id = (request.form.get("case_id") or "web_case_01").strip()[:80] or "web_case_01"
        custom_act = (request.form.get("custom_act") or "").strip()[:40]
        provider = (request.form.get("provider") or base_settings.llm_provider).strip().lower()
        if provider not in {"gemini", "groq"}:
            provider = "gemini"
        include_illustrations = bool(request.form.get("include_illustrations"))
        case_text = request.form.get("case_text", "")

        uploaded = request.files.get("case_file")
        if uploaded and uploaded.filename:
            try:
                uploaded_text = _read_uploaded_file(uploaded)
            except ValueError as exc:
                return None, str(exc), 400
            if uploaded_text:
                case_text = uploaded_text
                if case_id == "web_case_01":
                    case_id = Path(uploaded.filename).stem

        case_text = case_text.strip()
        if not case_text:
            return None, "Please enter or upload case facts before running analysis.", 400
        if len(case_text) > _MAX_CASE_CHARS:
            return None, f"Case text exceeds maximum length ({_MAX_CASE_CHARS:,} characters).", 400

        return (
            {
                "case_id": case_id,
                "case_text": case_text,
                "provider": provider,
                "custom_act": custom_act,
                "include_illustrations": include_illustrations,
            },
            None,
            200,
        )

    @app.errorhandler(413)
    def _payload_too_large(_err):
        msg = "Request exceeds the 2 MB upload limit."
        if request.path.startswith("/api/"):
            return jsonify({"error": msg}), 413
        return (
            render_template_string(
                HTML_TEMPLATE,
                csrf_token=_get_csrf_token(),
                token_required=bool(access_token),
                sample_options=sample_options,
                selected_sample="",
                loaded_acts=loaded_acts,
                vectors_ready=vectors_ready,
                case_id="web_case_01",
                custom_act="",
                provider=base_settings.llm_provider,
                include_illustrations=False,
                case_text="",
                markdown_output="",
                pdf_filename="",
                debug_filename="",
                error=msg,
            ),
            413,
        )

    @app.route("/healthz", methods=["GET"])
    def healthz():
        with jobs_lock:
            in_flight = sum(1 for j in jobs.values() if j["status"] in {"queued", "running"})
        return jsonify(
            {
                "status": "ok",
                "acts_loaded": len(loaded_acts),
                "sections_cached": len(store._sections_cache),
                "result_cache_entries": len(result_cache),
                "in_flight_jobs": in_flight,
            }
        )

    @app.route("/api/analyze", methods=["POST"])
    def api_analyze():
        params, err, status_code = _parse_and_validate_submission()
        if err or params is None:
            return jsonify({"error": err}), status_code

        c_key = _cache_key(
            params["case_text"],
            params["provider"],
            params["custom_act"],
            params["include_illustrations"],
        )
        cached = result_cache.get(c_key)
        if cached is not None:
            if (
                (web_outputs_dir / cached["pdf_filename"]).exists()
                and (web_outputs_dir / cached["debug_filename"]).exists()
            ):
                cached["cached"] = True
                return jsonify({"status": "done", **cached}), 200

        with jobs_lock:
            in_flight = sum(1 for j in jobs.values() if j["status"] in {"queued", "running"})
            if in_flight >= _MAX_IN_FLIGHT_JOBS:
                return (
                    jsonify({"error": "Workspace queue is full. Please retry in a few seconds."}),
                    429,
                )
            job_id = uuid.uuid4().hex
            jobs[job_id] = {"status": "queued", "created_at": time.time()}
            while len(jobs) > _MAX_JOB_RECORDS:
                jobs.popitem(last=False)

        def _worker():
            with jobs_lock:
                if job_id in jobs:
                    jobs[job_id]["status"] = "running"
            try:
                res = _execute_analysis(**params)
                with jobs_lock:
                    if job_id in jobs:
                        jobs[job_id].update({"status": "done", **res})
            except Exception:
                logger.exception("Async analysis job %s failed", job_id)
                with jobs_lock:
                    if job_id in jobs:
                        jobs[job_id].update(
                            {
                                "status": "error",
                                "error": "Analysis failed due to an upstream model or input issue. Please retry.",
                            }
                        )

        executor.submit(_worker)
        return jsonify({"job_id": job_id, "status": "queued"}), 202

    @app.route("/api/jobs/<job_id>", methods=["GET"])
    def api_job_status(job_id: str):
        with jobs_lock:
            job = jobs.get(job_id)
            snapshot = dict(job) if job else None
        if snapshot is None:
            return jsonify({"error": "Job not found or expired."}), 404
        return jsonify(snapshot), 200

    @app.route("/", methods=["GET", "POST"])
    def index():
        selected_sample = request.args.get("sample", "")
        case_id = request.form.get("case_id", "web_case_01")
        custom_act = request.form.get("custom_act", request.args.get("custom_act", "")).strip()
        provider = request.form.get("provider", request.args.get("provider", base_settings.llm_provider))
        include_illustrations = bool(request.form.get("include_illustrations"))
        case_text = request.form.get("case_text", "")

        if request.method == "GET" and selected_sample in samples:
            _, case_id, case_text = samples[selected_sample]

        markdown_output = ""
        pdf_filename = ""
        debug_filename = ""
        error = ""

        if request.method == "POST":
            params, err, _status_code = _parse_and_validate_submission()
            if err or params is None:
                error = err or "Invalid submission."
            else:
                try:
                    res = _execute_analysis(**params)
                    markdown_output = res["markdown_output"]
                    pdf_filename = res["pdf_filename"]
                    debug_filename = res["debug_filename"]
                except Exception:
                    logger.exception("Synchronous analysis failed")
                    error = "Analysis failed due to an upstream model or input issue. Please retry."

        return render_template_string(
            HTML_TEMPLATE,
            csrf_token=_get_csrf_token(),
            token_required=bool(access_token),
            sample_options=sample_options,
            selected_sample=selected_sample,
            loaded_acts=loaded_acts,
            vectors_ready=vectors_ready,
            case_id=case_id,
            custom_act=custom_act,
            provider=provider,
            include_illustrations=include_illustrations,
            case_text=case_text,
            markdown_output=markdown_output,
            pdf_filename=pdf_filename,
            debug_filename=debug_filename,
            error=error,
        )

    @app.route("/download/<filename>")
    def download_pdf(filename: str):
        safe_name = Path(filename).name
        target = web_outputs_dir / safe_name
        if not target.is_file():
            return jsonify({"error": "File not found or expired."}), 404
        return send_file(target, as_attachment=True)

    return app


if __name__ == "__main__":
    create_app().run(debug=True, port=5000)
