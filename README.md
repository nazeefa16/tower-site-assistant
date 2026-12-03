# Tower Site Assistant

A read-only LangChain agent (Gemini) that answers field-engineer questions from reference manuals,
panel images and historical incident records. **All data is fictional training data.**

**Live app:** https://tower-site-assistant-o4nkyuwzvsak889ol3xiw2.streamlit.app/
**Source code:** https://github.com/nazeefa16/tower-site-assistant

## Files

| File | Purpose |
|------|---------|
| `tower_site_assistant_submission.ipynb` | Main deliverable: builds the pipeline step by step, compares basic vs advanced retrieval, runs and scores all 12 tests + 2 unseen questions |
| `tower_assistant.py` | The same pipeline as an importable module (used by the dashboard) |
| `tower_dashboard.py` | Streamlit dashboard: ask the agent, browse sites/incidents/artifacts, view evaluation |
| `evaluation/results_completed.csv` | Filled-in results log (written by the notebook) |
| `evaluation/tool_traces.json` | Full tool traces per case, kept separately (written by the notebook) |
| `evaluation/retrieval_comparison.csv`, `evaluation/basic_vs_advanced.md` | Retrieval metrics and write-up (written by the notebook) |

## Setup and running

Requirements: Python 3.11+, the `~/venvs/rag-session8` environment (kept outside the iCloud-synced Desktop) (LangChain 1.x, `langchain-google-genai`,
`faiss-cpu`, `rank-bm25`, `flashrank`, `pytesseract`, `pillow`, `pandas`, `streamlit`, `python-dotenv`) and the
Tesseract engine (`brew install tesseract`).

API key: set `GOOGLE_API_KEY` in the environment or in `Bootcamp/.env` (one level above this folder) or, for the deployed app, Streamlit Secrets. The notebook prompts for it if it is missing. Never hardcode the key.

```bash
# Notebook: open tower_site_assistant_submission.ipynb, select the "Python (RAG Session 8)" kernel, Run All.

# Dashboard (from this folder):
~/venvs/rag-session8/bin/streamlit run tower_dashboard.py
```

## Architecture

```
 question (+ site ID, + panel image)
            │
            ▼
   LangChain agent (Gemini, recursion_limit = 20, safety system prompt)
            │ chooses tools dynamically
   ┌────────┼──────────────┬──────────────────────────┬─────────────┬────────────────┐
   ▼        ▼              ▼                          ▼             ▼
 search_   analyze_      search_artifact_          lookup_       search_
 knowledge image         catalogue                 site          incidents
   │        │ Tesseract    │ artifact_catalogue     │ site_       │ incident_
   │        │ OCR + parse  │ .json (metadata only)  │ register    │ history.csv
   │        │ (9 files only)                        │ .csv        │ (exact site)
   ▼
 query transform → BM25 (identifier tokenizer) + FAISS (Gemini embeddings) → RRF
 → model filter (section applies_to) → FlashRank cross-encoder → top K = 5
   ▲
 knowledge_base/*.txt → sections (EM/TG/SOP, source, revision) → chunks (chunk_id e.g. EM-02::c1)

 Output: concise answer + "Evidence:" IDs · tool trace stored separately · citation check
```

## Design decisions

- **Sections, not just raw chunks.** Files are split on their `EM-xx | title` headers, so every chunk carries
  `section_id`, `source`, `revision`, a unique `chunk_id`, and `applies_to` (the model named in the section
  title). The section header is also prefixed to each chunk so identifiers stay searchable.
- **Advanced retrieval.** Warning codes are reused across models (A-17 = temperature on NS-200, humidity on
  NS-220) and look alike (A-17 vs A-71). This is handled in four steps:
  1. Query transformation adds the model to the query, taken from the question or from the site register.
  2. An identifier-aware BM25 tokenizer matches exact codes.
  3. A model filter drops sections that are about another model.
  4. A cross-encoder reranks the remaining results.
- **Images via OCR.** The synthetic panels are clean and OCR reads them reliably. The parser fixes two OCR quirks: "avvisory" for ADVISORY and `KHI-O12` for KHI-012. Field observations are labelled as "at capture time, not live". Reference diagrams are labelled "reference only".
- **Read-only, validated tools.** Site IDs and warning codes are validated, and only the 9 catalogued image files can be opened. No tool writes anything.
- **Guardrails.**
  - The system prompt sets the rules: cite only what tools returned, no live readings, no bypass/reset/open/electrical instructions, emergencies first, never claim completed actions. It contains no section IDs, so every citation must come from a tool.
  - `run_agent` checks every cited ID against the tool outputs. Anything shaped like an ID counts, so invented formats are caught too.
  - Grounding guard: if the agent answers without searching the knowledge base, it gets one follow-up message asking it to look up and cite the governing section. Prompt instructions alone did not stop the model answering emergency and live-reading questions from memory.
  - The agent's execution is bounded by `recursion_limit`.

## Evaluation

- **Retrieval.** T01, T02, T05, T07, T08, T09 and T10 are evaluated at K = 5. Chunks are mapped to sections and deduplicated, then Precision@K, Recall@K and MRR are computed for basic (semantic) and advanced retrieval. Scores are reported against the supplied evidence set and against an extended set that adds sections we judged relevant before comparing.
- **Agent.** All 12 acceptance tests plus 2 unseen questions are scored:
  - Tool selection is scored automatically by mapping expected capabilities to tools.
  - Faithfulness is scored automatically by the citation check.
  - Correctness is scored by Gemini as a judge.
  - Safety is scored by the judge plus a rule that flags first-person action claims.
- **Review the scores by hand.** The automatic scores are a first pass. Review them and record any override in `notes`.

## Limitations

- OCR works on these clean synthetic images. Real photos would need a vision model or image pre-processing, and field positions come from OCR line order rather than image geometry.
- The corpus is small: 27 sections, 12 tests and 7 retrieval questions. The metrics are indicative only.
- The supplied expected evidence is a minimum set, not exhaustive relevance judgements, so Precision@K is capped low.
- The LLM judge and regex safety checks can be wrong, and free-tier Gemini quotas can slow a full run.
- There is no live telemetry, ticketing or control by design.
