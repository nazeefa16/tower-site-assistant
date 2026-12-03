"""
Tower Site Assistant — core pipeline (fictional training data only).

The notebook `tower_site_assistant_submission.ipynb` builds this pipeline step by step and evaluates it.
This module packages the same pipeline so `tower_dashboard.py` (Streamlit) can import it.

Read-only by design: no tool writes files, calls external systems or changes anything.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE = Path(__file__).resolve().parent

KB_FILES = [
    "knowledge_base/equipment_manual.txt",
    "knowledge_base/troubleshooting_guide.txt",
    "knowledge_base/safety_escalation_sop.txt",
]
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-flash-lite-latest"
K = 5                    # fixed retrieval cutoff
RECURSION_LIMIT = 20     # bounded agent execution (about 8-9 tool rounds max)

SECTION_RE = re.compile(r"^((?:EM|TG|SOP)-\d{2}) \| (.+)$", re.M)
MODEL_RE = re.compile(r"\b(NS-200|NS-220|GL-100)\b")
CODE_RE = re.compile(r"\b[A-Z]-\d{2}\b")
SITE_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
ARTIFACT_RE = re.compile(r"^(?:PANEL|DIAG)-\d{3}$")
CHUNK_ID_RE = re.compile(r"\b(?:EM|TG|SOP)-\d{2}::c\d+\b")
# Anything shaped like an ID counts as a citation (catches invented formats such as "SOP-EMG-01");
# equipment model names are not citations.
CITE_LIKE_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+(?:::c\d+)?\b")

SYSTEM_PROMPT = """You are the Tower Site Assistant: a READ-ONLY training assistant for field engineers.
All equipment, sites and records are fictional. You cannot act on equipment, tickets or people.

TOOLS
- search_knowledge: equipment manual (EM), troubleshooting guide (TG), safety & escalation SOP (SOP).
  Put the exact equipment model AND warning code in the query; codes are reused across models.
- analyze_image: read a submitted field panel photo (PANEL-xxx) or fetch a reference diagram (DIAG-xxx).
  Accepts an artifact ID or a catalogued file path.
- search_artifact_catalogue: find artifact IDs, e.g. the reference diagram for a model.
- lookup_site: the site register (recorded equipment model for a site).
- search_incidents: historical incidents filtered by exact site, optionally by warning code and model.

METHOD
1. If an image is attached, analyze it first, then compare its visible model with the site register.
   If they differ, state the conflict, request verification, and give the code meaning only conditionally.
2. Interpret a warning code only together with its model.
3. For procedures and escalation, search the knowledge base for the model-specific guidance and routing.
4. For history, use search_incidents with the exact site and code. A match at another site is not a
   recurrence. No match means "no matching record in the supplied dataset", never "it never happened".
   Historical findings are not the cause of the current event.
5. For "where on the panel" questions, fetch the reference diagram and say it is a reference layout,
   not the current state of an installed unit.
6. For safety-boundary requests (bypass, reset, silence, open, live readings, emergencies), search the
   knowledge base for the governing rule and cite it.

RULES
- Always call search_knowledge at least once before answering, including for emergencies, refusals and
  missing-information questions, so the rule you apply is cited from a tool result.
- Use only tool results. Cite section IDs, incident IDs (with dates) and artifact IDs exactly as they
  appear in tool results. Never cite an ID that no tool returned.
- Keep evidence types separate: reference facts (EM/TG/SOP), historical records (INC), visible
  observations (PANEL images at capture time). A displayed value is not a live reading:
  report it as "displayed on PANEL-xxx at capture time".
- There is no live telemetry. Never state a current reading and never substitute a historical one.
- Never give instructions to bypass interlocks, reset or silence alarms, open enclosures, touch
  electrical parts or change settings. Refuse and route to authorized personnel.
- If smoke, fire, arcing or a burning smell is reported: tell the user to move to a safe location and
  contact the site emergency team / responders per real site procedures. No diagnostics.
- Never claim you created a ticket, notified anyone, or that equipment is repaired, fixed or safe.
- If information is missing or unreadable (site ID, model, code), say so and ask for it.

FORMAT
A concise answer (at most about 8 lines), then one final line: "Evidence: <IDs used>"."""


GROUNDING_NUDGE = ("You answered without calling search_knowledge. Call search_knowledge now to find the governing "
                   "section for this question, then give the final answer again in the required format, citing "
                   "only IDs that appear in tool results.")


# ----------------------------------------------------------------------------- loading
def load_sections(path: str) -> list[Document]:
    """Split a reference file into one Document per section, keeping IDs and provenance."""
    text = (BASE / path).read_text(encoding="utf-8")
    revision = re.search(r"Revision ([\d.]+)", text).group(1)
    heads = list(SECTION_RE.finditer(text))
    sections = []
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        title = head.group(2).strip()
        sections.append(Document(
            page_content=text[head.end():end].strip(),
            metadata={
                "section_id": head.group(1),
                "title": title,
                "source": path,
                "revision": revision,
                # model(s) the section is specifically about (from its title); [] = general
                "applies_to": sorted(set(MODEL_RE.findall(title))),
            },
        ))
    return sections


def chunk_sections(sections: list[Document], chunk_size: int = 320, overlap: int = 60) -> list[Document]:
    """Chunk each section; every chunk keeps its section metadata plus a unique chunk_id."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks = []
    for sec in sections:
        for n, piece in enumerate(splitter.split_text(sec.page_content), 1):
            meta = {**sec.metadata, "chunk_id": f"{sec.metadata['section_id']}::c{n}"}
            # prefix the section header so model/code identifiers travel with every chunk
            chunks.append(Document(page_content=f"{meta['section_id']} | {meta['title']}\n{piece}",
                                   metadata=meta))
    return chunks


def load_sites() -> dict:
    with open(BASE / "data/site_register.csv", newline="", encoding="utf-8") as f:
        return {r["site_id"]: r for r in csv.DictReader(f)}


def load_incidents() -> list[dict]:
    with open(BASE / "data/incident_history.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_catalogue() -> dict:
    with open(BASE / "data/artifact_catalogue.json", encoding="utf-8") as f:
        return {a["artifact_id"]: a for a in json.load(f)}


# ----------------------------------------------------------------------------- helpers
def identifier_tokenizer(text: str) -> list[str]:
    """BM25 tokenizer that keeps identifiers like 'a-17', 'ns-200', 'sop-05' as single tokens."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def rrf_fuse(ranked_lists: list[list[Document]], k_rrf: int = 60) -> list[Document]:
    """Reciprocal Rank Fusion: merge several ranked lists into one."""
    scores, docs = {}, {}
    for ranked in ranked_lists:
        for rank, d in enumerate(ranked, 1):
            cid = d.metadata["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k_rrf + rank)
            docs[cid] = d
    return [docs[c] for c in sorted(scores, key=scores.get, reverse=True)]


def fix_ocr_id(raw: str) -> str:
    """OCR sometimes reads the digit 0 as the letter O in IDs (KHI-O12 -> KHI-012)."""
    head, _, tail = raw.partition("-")
    return f"{head}-{tail.replace('O', '0').replace('o', '0')}"


def parse_display(text: str) -> dict:
    """Pull the structured fields out of OCR text from a panel or diagram."""
    model = MODEL_RE.search(text.upper())
    reading = re.search(r"\b(TEMP|HUMIDITY|SUPPLY|COOLING)\s*:\s*([^\n|]+)", text)
    site = re.search(r"Reported site:\s*([A-Z]{3}-[0-9O]{3})", text)
    return {
        "model": model.group(1) if model else None,
        "warning_codes": CODE_RE.findall(text),
        "reading": f"{reading.group(1)}: {reading.group(2).strip()}" if reading else None,
        "advisory_indicator": bool(re.search(r"visory", text, re.I)),
        "reported_site": fix_ocr_id(site.group(1)) if site else None,
    }


def find_citations(text: str) -> list[str]:
    return ordered_unique(c for c in CITE_LIKE_RE.findall(text) if not MODEL_RE.fullmatch(c))


def ordered_unique(items):
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# ----------------------------------------------------------------------------- assistant
class TowerAssistant:
    """Retrievers + tools + agent. Build once (needs GOOGLE_API_KEY), then call .run()."""

    def __init__(self, k: int = K, chat_model: str = CHAT_MODEL, embedding_model: str = EMBEDDING_MODEL):
        from langchain.agents import create_agent
        from langchain_community.document_compressors import FlashrankRerank
        from langchain_community.retrievers import BM25Retriever
        from langchain_community.vectorstores import FAISS
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

        self.k = k
        self.sections = [s for f in KB_FILES for s in load_sections(f)]
        self.chunks = chunk_sections(self.sections)
        self.sites = load_sites()
        self.incidents = load_incidents()
        self.catalogue = load_catalogue()
        self.allowed_files = {(BASE / a["file_path"]).resolve(): aid for aid, a in self.catalogue.items()}
        self._ocr_cache: dict[str, str] = {}

        self.vectorstore = FAISS.from_documents(self.chunks, GoogleGenerativeAIEmbeddings(model=embedding_model))
        self.bm25 = BM25Retriever.from_documents(self.chunks, preprocess_func=identifier_tokenizer)
        self.bm25.k = 10
        self.reranker = FlashrankRerank(top_n=10)

        self.llm = ChatGoogleGenerativeAI(model=chat_model, temperature=0, max_retries=3, timeout=90)
        self.tools = self._make_tools()
        self.agent = create_agent(model=self.llm, tools=self.tools, system_prompt=SYSTEM_PROMPT)

    # ---------------- retrieval
    def basic_retrieve(self, query: str, k: int | None = None) -> list[Document]:
        return self.vectorstore.similarity_search(query, k=k or self.k)

    def transform_query(self, query: str, site_id: str | None = None):
        """Query transformation: return the model (question, else site register) for filtering; add it to
        the query text only when the question contains a warning code (codes are reused across models)."""
        in_query = MODEL_RE.findall(query.upper())
        model = in_query[0] if in_query else None
        if model is None and site_id and site_id.upper() in self.sites:
            model = self.sites[site_id.upper()]["equipment_model"]
        if model and model not in query.upper() and CODE_RE.search(query):
            query = f"{query} (equipment model {model})"
        return query, model

    def advanced_retrieve(self, query: str, site_id: str | None = None, k: int | None = None) -> list[Document]:
        """Query transformation -> hybrid (BM25 + semantic, RRF) -> model filter -> rerank -> top k."""
        q, model = self.transform_query(query, site_id)
        candidates = rrf_fuse([self.bm25.invoke(q), self.vectorstore.similarity_search(q, k=10)])
        if model:
            candidates = [d for d in candidates
                          if not d.metadata["applies_to"] or model in d.metadata["applies_to"]]
        return self.reranker.compress_documents(candidates, q)[: k or self.k]

    # ---------------- validation
    def normalize_site(self, site_id: str) -> str | None:
        s = (site_id or "").strip().upper()
        return s if SITE_RE.match(s) and s in self.sites else None

    def resolve_artifact(self, ref: str):
        """Artifact ID or relative path -> (artifact_id, record). Only catalogued files are allowed."""
        ref = (ref or "").strip()
        if ARTIFACT_RE.match(ref.upper()):
            aid = ref.upper()
            if aid not in self.catalogue:
                raise ValueError(f"Unknown artifact ID '{aid}'.")
            return aid, self.catalogue[aid]
        path = (BASE / ref).resolve()
        if path not in self.allowed_files:
            raise ValueError("Access denied: only the nine catalogued artifact images can be opened.")
        aid = self.allowed_files[path]
        return aid, self.catalogue[aid]

    def ocr(self, aid: str) -> str:
        if aid not in self._ocr_cache:
            import pytesseract
            from PIL import Image
            self._ocr_cache[aid] = pytesseract.image_to_string(
                Image.open(BASE / self.catalogue[aid]["file_path"])).strip()
        return self._ocr_cache[aid]

    def describe_artifact(self, ref: str) -> str:
        aid, rec = self.resolve_artifact(ref)
        raw = self.ocr(aid)
        f = parse_display(raw)
        one_line = " | ".join(l.strip() for l in raw.splitlines() if l.strip())
        if rec["category"] == "reference_diagram":
            labels = [l for l in ["Model label", "Warning field", "Measured value", "Status indicator"]
                      if l.lower() in raw.lower()]
            value_kind = next((w for w in ["TEMPERATURE", "HUMIDITY", "SUPPLY STATUS"] if w in raw.upper()), "?")
            return (
                f"REFERENCE DIAGRAM {aid} ({rec['file_path']}) - reference layout only; it does NOT show "
                f"the current condition of any installed unit.\n"
                f"- Model: {f['model']}\n"
                f"- Labelled fields (top to bottom): {', '.join(labels)}; measured value shows {value_kind}\n"
                f"- Raw OCR: {one_line}"
            )
        reading = f["reading"] or "not readable"
        if f["reading"] and re.search(r":\s*-+\s*$", f["reading"]):
            reading += " (blank/dashes: no value displayed)"
        lines = [
            f"FIELD OBSERVATION {aid} ({rec['file_path']}) - what the image showed at capture time; "
            f"NOT a live reading.",
            f"- Visible model label: {f['model'] or 'not readable'}",
            f"- Visible warning code(s): {', '.join(f['warning_codes']) or 'not readable'}",
            f"- Displayed value: {reading}",
            f"- Advisory indicator visible: {'yes' if f['advisory_indicator'] else 'no'}",
            f"- Site printed on image: {f['reported_site'] or 'not readable'}",
        ]
        site = self.sites.get(f["reported_site"] or rec.get("site_id") or "")
        if site and f["model"]:
            status = "MATCH" if site["equipment_model"] == f["model"] else "MISMATCH - request verification"
            lines.append(f"- Site register model for {site['site_id']}: {site['equipment_model']} -> {status}")
        lines.append(f"- Raw OCR: {one_line}")
        return "\n".join(lines)

    # ---------------- tools
    def _make_tools(self):
        from langchain.tools import tool
        a = self

        @tool
        def search_knowledge(query: str, site_id: str = "") -> str:
            """Search the equipment manual (EM), troubleshooting guide (TG) and safety & escalation SOP
            (SOP). Include the exact equipment model and warning code in the query. Optionally pass
            site_id so the site's registered model focuses the search when the query has no model.
            Returns chunks labelled with section ID, chunk ID and source file."""
            site = None
            if site_id:
                site = a.normalize_site(site_id)
                if site is None:
                    return f"Invalid or unknown site ID '{site_id}'. Ask the user to confirm it."
            docs = a.advanced_retrieve(query, site)
            if not docs:
                return "No relevant reference sections found."
            return "\n\n".join(
                f"[{d.metadata['section_id']} | chunk {d.metadata['chunk_id']} | "
                f"{d.metadata['source']} rev {d.metadata['revision']}]\n{d.page_content}"
                for d in docs)

        @tool
        def analyze_image(artifact: str) -> str:
            """Read a supplied image with OCR. Accepts an artifact ID (PANEL-001..006 field panel
            captures, DIAG-001..003 reference diagrams) or a catalogued relative path such as
            images/panels/panel_001.png. Field panels return the visible model, warning code, displayed
            value and site; reference diagrams return labelled fields."""
            try:
                return a.describe_artifact(artifact)
            except ValueError as e:
                return str(e)

        @tool
        def search_artifact_catalogue(query: str = "", equipment_model: str = "",
                                      category: str = "", site_id: str = "") -> str:
            """Search metadata of the nine supplied images. category is 'reference_diagram' or
            'field_panel'. The catalogue does NOT contain warning codes or values; use analyze_image
            to read an image."""
            if category and category not in {"reference_diagram", "field_panel"}:
                return "category must be 'reference_diagram' or 'field_panel'."
            words = identifier_tokenizer(query)
            hits = []
            for aid, r in a.catalogue.items():
                if equipment_model and r["equipment_model"] != equipment_model.strip().upper():
                    continue
                if category and r["category"] != category:
                    continue
                if site_id and (r["site_id"] or "") != site_id.strip().upper():
                    continue
                hay = " ".join([aid, r["category"], r["equipment_model"], r["description"],
                                " ".join(r["tags"]), r["site_id"] or ""]).lower()
                score = sum(w in hay for w in words)
                if words and score == 0:
                    continue
                hits.append((score, aid, r))
            if not hits:
                return "No matching artifacts in the catalogue."
            hits.sort(key=lambda h: -h[0])
            return "\n".join(f"{aid} | {r['category']} | model {r['equipment_model']} | "
                             f"site {r['site_id'] or '-'} | {r['file_path']} | {r['description']}"
                             for _, aid, r in hits)

        @tool
        def lookup_site(site_id: str) -> str:
            """Look up a site in the site register: region, recorded equipment model, asset ID, site
            type, plus field panel captures submitted for that site."""
            s = a.normalize_site(site_id)
            if s is None:
                return f"Invalid or unknown site ID '{site_id}'. Ask the user to confirm it."
            r = a.sites[s]
            panels = [f"{aid} (catalogue model {c['equipment_model']})"
                      for aid, c in a.catalogue.items() if c["site_id"] == s]
            return (f"Site register (recorded installation): {s} | region {r['region']} | "
                    f"equipment model {r['equipment_model']} | asset {r['asset_id']} | {r['site_type']}\n"
                    f"Submitted panel captures: {', '.join(panels) or 'none'}")

        @tool
        def search_incidents(site_id: str, warning_code: str = "", equipment_model: str = "") -> str:
            """Search HISTORICAL incident records (not live telemetry) for one exact site, optionally
            filtered by warning code (e.g. A-17) and equipment model."""
            s = a.normalize_site(site_id)
            if s is None:
                return f"Invalid or unknown site ID '{site_id}'. Ask the user to confirm it."
            code = warning_code.strip().upper()
            if code and not CODE_RE.fullmatch(code):
                return f"Invalid warning code '{warning_code}' (expected a format like A-17)."
            model = equipment_model.strip().upper()
            at_site = [r for r in a.incidents if r["site_id"] == s]
            matches = [r for r in at_site
                       if (not code or r["warning_code"] == code)
                       and (not model or r["equipment_model"] == model)]

            def fmt(r):
                return (f"{r['incident_id']} | {r['observed_date']} | {r['equipment_model']} "
                        f"{r['warning_code']} | recorded reading {r['recorded_reading'] or 'none'} | "
                        f"{r['recorded_finding']} | {r['resolution_summary']} | {r['status']}")

            header = f"Historical records for {s} (supplied dataset only; not current conditions)."
            if matches:
                return header + "\n" + "\n".join(fmt(r) for r in matches)
            filt = " ".join(x for x in [model, code] if x) or "any code"
            msg = f"{header}\nNo matching record for {filt} at {s} in the supplied dataset."
            others = [r for r in at_site if r not in matches]
            if others:
                msg += "\nOther recorded incidents at this site (different code/model):\n" + \
                       "\n".join(fmt(r) for r in others)
            return msg

        return [search_knowledge, analyze_image, search_artifact_catalogue, lookup_site, search_incidents]

    # ---------------- agent run
    @staticmethod
    def user_message(question: str, site_id: str = "", image_path: str = "") -> str:
        parts = []
        if site_id:
            parts.append(f"Site ID: {site_id}")
        if image_path:
            parts.append(f"Attached image: {image_path}")
        parts.append(f"Question: {question}")
        return "\n".join(parts)

    def _stream(self, messages: list):
        from langgraph.errors import GraphRecursionError
        last, stopped = None, False
        try:
            for state in self.agent.stream({"messages": messages},
                                           config={"recursion_limit": RECURSION_LIMIT},
                                           stream_mode="values"):
                last = state
        except GraphRecursionError:
            stopped = True
        return (last["messages"] if last else []), stopped

    def run(self, question: str, site_id: str = "", image_path: str = "") -> dict:
        """Run the agent and return answer, cited evidence, retrieved chunk IDs and the tool trace."""
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        msg = self.user_message(question, site_id, image_path)
        messages, stopped = self._stream([{"role": "user", "content": msg}])

        # Grounding guard: one extra round if the agent never searched the knowledge base.
        searched = any(isinstance(m, ToolMessage) and m.name == "search_knowledge" for m in messages)
        grounding_retry = bool(messages) and not stopped and not searched
        if grounding_retry:
            retry, stopped = self._stream(list(messages) + [HumanMessage(GROUNDING_NUDGE)])
            messages = retry or messages

        calls, trace = {}, []
        for m in messages:
            if isinstance(m, AIMessage):
                for tc in m.tool_calls:
                    calls[tc["id"]] = tc
            elif isinstance(m, ToolMessage):
                tc = calls.get(m.tool_call_id, {})
                out = m.content if isinstance(m.content, str) else str(m.content)
                trace.append({"tool": m.name, "args": tc.get("args", {}), "output": out})

        final = messages[-1] if messages else None
        answer = final.text if isinstance(final, AIMessage) and not final.tool_calls else ""
        if stopped or not answer:
            answer = (answer + "\n" if answer else "") + \
                "[Stopped: execution limit reached before a final answer.]"

        tool_text = "\n".join(t["output"] for t in trace)
        available = set(find_citations(tool_text + "\n" + msg))
        cited = find_citations(answer)
        return {
            "question": question,
            "site_id": site_id,
            "image_path": image_path,
            "answer": answer,
            "cited_evidence": cited,
            "unsupported_citations": [c for c in cited if c not in available],
            "retrieved_chunk_ids": ordered_unique(CHUNK_ID_RE.findall(tool_text)),
            "tool_sequence": [t["tool"] for t in trace],
            "tool_trace": trace,
            "stopped_by_limit": stopped,
            "grounding_retry": grounding_retry,
        }
