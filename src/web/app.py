"""Flask web UI for loading sample cases, uploading .txt/.pdf case files, and exporting PDF case notes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT_DIR = str(Path(__file__).resolve().parents[2])
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from flask import Flask, render_template_string, request, send_file

from src.config import Settings
from src.export_pdf import export_case_note_pdf, render_case_note_markdown, save_debug_log
from src.llm.client import GeminiAndGroqClient
from src.pipeline import CasePingPipeline
from src.storage.bm25_index import BM25Index
from src.storage.sqlite_store import SQLiteLawStore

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
    input[type=text], select {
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
    input[type=text]:focus, select:focus, textarea:focus {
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
      min-height: 140px;
      padding: 0.75rem 0.85rem;
      border: 1px solid var(--input-border);
      border-radius: 10px;
      font-family: inherit;
      font-size: 0.92rem;
      color: var(--ink);
      background: #ffffff;
      resize: vertical;
      line-height: 1.5;
    }
    .btn-row {
      display: flex;
      align-items: center;
      gap: 0.75rem;
      margin-top: 0.25rem;
      flex-wrap: wrap;
    }
    .btn-primary {
      height: 40px;
      padding: 0 1.25rem;
      border: none;
      border-radius: 10px;
      background: var(--teal);
      color: #ffffff;
      font-family: inherit;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      text-decoration: none;
    }
    .btn-primary:hover { background: var(--teal-hover); }
    .btn-outline {
      height: 40px;
      padding: 0 1.15rem;
      border: 1px solid var(--input-border);
      border-radius: 10px;
      background: #ffffff;
      color: var(--ink);
      font-family: inherit;
      font-size: 0.88rem;
      font-weight: 500;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      text-decoration: none;
    }
    .btn-outline:hover { background: #f8faf9; }
    .btn-disabled {
      opacity: 0.65;
      pointer-events: none;
    }
    .sidebar {
      display: flex;
      flex-direction: column;
      gap: 1.1rem;
    }
    .serif-title {
      font-family: var(--serif);
      font-size: 1.18rem;
      font-weight: 500;
      margin: 0 0 0.2rem;
      color: var(--ink);
    }
    .statute-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      margin-top: 0.85rem;
    }
    .statute-pill {
      background: var(--mint);
      color: var(--mint-text);
      border-radius: 8px;
      padding: 0.28rem 0.65rem;
      font-size: 0.78rem;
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
      padding: 1.1rem 1.25rem;
      color: var(--amber-ink);
    }
    .callout-amber h3 {
      margin: 0 0 0.35rem;
      font-size: 0.92rem;
      font-weight: 700;
    }
    .callout-amber p {
      margin: 0;
      font-size: 0.84rem;
      line-height: 1.45;
    }
    .results-heading {
      font-family: var(--serif);
      font-size: 1.55rem;
      font-weight: 500;
      margin: 0 0 0.2rem;
      color: var(--ink);
    }
    .results-sub {
      margin: 0 0 1rem;
      color: var(--muted);
      font-size: 0.9rem;
    }
    .badge-soft {
      display: inline-block;
      background: var(--mint);
      color: var(--mint-text);
      border-radius: 8px;
      padding: 0.22rem 0.65rem;
      font-size: 0.76rem;
      font-weight: 600;
      margin: 0.35rem 0 1rem;
    }
    .subhead {
      margin: 0 0 0.25rem;
      font-size: 0.95rem;
      font-weight: 700;
      color: var(--ink);
    }
    .muted-copy {
      margin: 0;
      color: var(--muted);
      font-size: 0.9rem;
    }
    .divider {
      border: none;
      border-top: 1px solid #e9efeb;
      margin: 1.1rem 0;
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

    {% if error %}
      <div class="error-banner"><strong>Error:</strong> {{ error }}</div>
    {% endif %}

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

        <form method="post" enctype="multipart/form-data">
          <div class="two-col">
            <label class="field">
              <span class="field-label">Case ID</span>
              <input type="text" name="case_id" value="{{ case_id }}" />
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
            <input type="text" name="custom_act" value="{{ custom_act }}" placeholder="e.g. SYNTHETIC" />
          </label>

          <label class="check-row">
            <input type="checkbox" name="include_illustrations" {% if include_illustrations %}checked{% endif %} />
            <span>Include statutory illustrations</span>
          </label>

          <div class="field">
            <span class="field-label">Upload case file</span>
            <div class="file-row">
              <input type="file" name="case_file" accept=".txt,.pdf" />
              <span class="file-hint">TXT or PDF</span>
            </div>
          </div>

          <label class="field">
            <span class="field-label">Case facts</span>
            <textarea id="case_text" name="case_text" placeholder="Paste the relevant facts of the case here...">{{ case_text }}</textarea>
          </label>

          <div class="btn-row">
            <button type="submit" class="btn-primary">Analyse case &rarr;</button>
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

    <div class="btn-row" style="margin-bottom: 1.25rem;">
      {% if pdf_filename %}
        <a class="btn-primary" href="/download/{{ pdf_filename }}">&darr; Download PDF case note</a>
      {% else %}
        <span class="btn-primary btn-disabled">&darr; Download PDF case note</span>
      {% endif %}
      {% if debug_filename %}
        <a class="btn-outline" href="/download/{{ debug_filename }}">&darr; Download debug log (JSON)</a>
      {% else %}
        <span class="btn-outline btn-disabled">&darr; Download debug log (JSON)</span>
      {% endif %}
    </div>

    <div class="layout-row" style="margin-bottom: 0;">
      <section class="card">
        <h3 class="card-title">Case note</h3>
        <span class="badge-soft">Professional review</span>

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
</body>
</html>
"""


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
    filename = (file_storage.filename or "").lower()
    raw = file_storage.read()
    if not raw:
        return ""
    if filename.endswith(".pdf"):
        import io
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    return raw.decode("utf-8", errors="replace").strip()


def create_app() -> Flask:
    app = Flask(__name__)
    settings = Settings()
    outputs_dir = settings.project_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    @app.route("/", methods=["GET", "POST"])
    def index():
        samples = _discover_samples(settings.data_dir)
        sample_options = [(k, v[0]) for k, v in samples.items()]
        selected_sample = request.args.get("sample", "")

        case_id = request.form.get("case_id", "web_case_01")
        custom_act = request.form.get("custom_act", request.args.get("custom_act", "")).strip()
        provider = request.form.get("provider", request.args.get("provider", settings.llm_provider))
        include_illustrations = bool(request.form.get("include_illustrations"))
        case_text = request.form.get("case_text", "")

        if request.method == "GET" and selected_sample in samples:
            _, case_id, case_text = samples[selected_sample]

        markdown_output = ""
        pdf_filename = ""
        debug_filename = ""
        error = ""

        bm25_paths = sorted(settings.processed_dir.glob("bm25_*.pkl"))
        loaded_acts = [p.stem.replace("bm25_", "").upper() for p in bm25_paths]
        vectors_ready = (settings.chroma_dir / "chroma.sqlite3").exists()

        if request.method == "POST":
            uploaded = request.files.get("case_file")
            if uploaded and uploaded.filename:
                uploaded_text = _read_uploaded_file(uploaded)
                if uploaded_text:
                    case_text = uploaded_text
                    if case_id == "web_case_01":
                        case_id = Path(uploaded.filename).stem

            if case_text.strip():
                try:
                    run_settings = Settings(llm_provider=provider)
                    store = SQLiteLawStore(run_settings.sqlite_path)
                    bm25_indexes = {
                        p.stem.replace("bm25_", "").upper(): BM25Index.load(p)
                        for p in bm25_paths
                    }

                    vector_store = None
                    if vectors_ready:
                        from src.storage.vector_store import ChromaVectorStore

                        vector_store = ChromaVectorStore(
                            run_settings.chroma_dir, run_settings.embedding_model
                        )

                    pipeline = CasePingPipeline(
                        settings=run_settings,
                        store=store,
                        bm25_indexes=bm25_indexes,
                        llm=GeminiAndGroqClient(run_settings),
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
                    safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in case_id)
                    pdf_filename = f"{safe_id}.pdf"
                    debug_filename = f"{safe_id}_debug.json"
                    export_case_note_pdf(
                        note,
                        outputs_dir / pdf_filename,
                        include_illustrations=include_illustrations,
                    )
                    save_debug_log(note, outputs_dir / debug_filename)
                except Exception as exc:
                    error = str(exc)

        return render_template_string(
            HTML_TEMPLATE,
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
        return send_file(outputs_dir / safe_name, as_attachment=True)

    return app


if __name__ == "__main__":
    create_app().run(debug=True, port=5000)
