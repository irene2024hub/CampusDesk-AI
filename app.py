import os
import re
import json
import time
import warnings
from pathlib import Path

import spaces  # Must be imported before torch and ML libraries for ZeroGPU.

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import torch
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("CAMPUSDESK_DATA_DIR", ROOT / "data"))
NOTICES_DIR = DATA_DIR / "notices"
ARTIFACT_DIR = Path(os.getenv("CAMPUSDESK_ARTIFACT_DIR", ROOT / "artifacts"))
CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"
INDEX_DIR = ARTIFACT_DIR / "index"

EMBEDDING_MODEL_ID = os.getenv(
    "CAMPUSDESK_EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
GENERATOR_MODEL_ID = os.getenv(
    "CAMPUSDESK_GENERATOR_MODEL",
    "Qwen/Qwen2.5-1.5B-Instruct",
)
ASR_MODEL_ID = os.getenv("CAMPUSDESK_ASR_MODEL", "openai/whisper-small")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

# The generator always answers in English. Pidgin is produced afterwards by a
# controlled conversion step (see pidginize), so the small model never has to
# write free Pidgin.
SYSTEM_INSTRUCTIONS = (
    "You are CampusDesk AI, an assistant for a fictional university bursary office. "
    "Answer using ONLY the supplied evidence passages. Do not use outside knowledge. "
    "Cite every material factual claim with the exact passage ID in square brackets. "
    "A later notice replaces only the specific rule it explicitly changes; keep all "
    "unamended rules from earlier notices. Evidence whose ID starts with AMEND- is the "
    "authoritative rule-level amendment register: when it relates to the question, state "
    "the replacement rule and effective date, cite the AMEND- ID, and never present the "
    "old rule as current. If evidence does not answer a question, "
    "say clearly that the notices do not provide that information. Never guess. "
    "Preserve dates, amounts, names, conditions and negations exactly. "
    "Always write the answer in clear Standard English. "
    "For eligibility questions, answer the exact eligibility question first with an unambiguous "
    "Yes or No, then explain the rule. Never turn a requirement into permission: if the evidence "
    "says applicants must be full-time, do not say part-time students may apply. "
    "Do not repeat or restate the student's question. "
    "Keep the answer concise and organised by question part."
)

# --------------------------------------------------------------------------
# Language detection (question side)
# --------------------------------------------------------------------------
# Only words that are NOT ordinary English words.
PIDGIN_QUESTION_MARKERS = {
    "abeg", "wetin", "dey", "dem", "una", "sef", "sha", "abi", "wahala",
    "wey", "di", "dis", "dese", "dat", "sabi", "oga", "na",
}

def detect_reply_language(question, requested_language="Auto-detect"):
    """Use the user's explicit choice, or infer Nigerian Pidgin from strong markers."""
    requested = (requested_language or "Auto-detect").strip().lower()
    if requested == "english":
        return "English"
    if requested == "nigerian pidgin":
        return "Nigerian Pidgin"

    text = re.sub(r"[^a-z0-9' ]+", " ", (question or "").lower())
    words = set(text.split())
    marker_hits = PIDGIN_QUESTION_MARKERS.intersection(words)
    pidgin_construction = bool(
        re.search(r"\b(e|dem|una)\s+(go|don|dey|fit)\b", text)
        or re.search(r"\b(wetin|abeg)\b", text)
        or "no be" in text
        or "how far" in text
    )
    return "Nigerian Pidgin" if marker_hits or pidgin_construction else "English"

# --------------------------------------------------------------------------
# Pidgin conversion (answer side)
# --------------------------------------------------------------------------
PIDGIN_OUTPUT_MARKERS = {
    "di", "na", "dem", "dey", "wey", "dis", "dese", "dat", "don", "abeg",
    "sef", "sabi", "fit", "wetin", "pikin", "oga", "no", "go",
}

MONTHS = (
    "January|February|March|April|May|June|July|August|"
    "September|October|November|December"
)
DATE_RE = re.compile(rf"\b\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}}\b")

# Order matters: longer phrases first.
PIDGIN_PHRASES = [
    (r"\b(?:has|have) been (?:extended|changed|amended|moved) to\b", "don change go"),
    (r"\b(?:has|have) been changed from\b", "don change from"),
    (r"\b(?:is|are) not eligible(?: to apply)?\b", "no fit apply"),
    (r"\b(?:is|are) eligible(?: to apply)?\b", "fit apply"),
    (r"\bdoes not specify\b|\bdo not specify\b", "no talk about"),
    (r"\bdoes not provide\b|\bdo not provide\b", "no give"),
    (r"\bdoes not\b|\bdo not\b|\bis not\b|\bare not\b", "no"),
    (r"\bcannot\b", "no fit"),
    (r"\bwill\b", "go"),
    (r"\bis (?=\d{1,2}\s)", "na "),
    (r"\bthese\b", "dese"),
    (r"\bthis\b", "dis"),
    (r"\bthe\b", "di"),
    (r"\bwhich\b|\bwho\b", "wey"),
    (r"\bthey\b", "dem"),
]

def _replace_keep_case(match, replacement):
    text = match.group(0)
    if text[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement

def phrase_convert(text):
    """Convert English to light Pidgin while leaving [IDs] untouched."""
    parts = re.split(r"(\[[^\]]+\])", text)
    out = []
    for part in parts:
        if part.startswith("["):
            out.append(part)
            continue
        for pattern, repl in PIDGIN_PHRASES:
            part = re.sub(
                pattern,
                lambda m, r=repl: _replace_keep_case(m, r),
                part,
                flags=re.IGNORECASE,
            )
        out.append(part)
    return "".join(out)

def pidgin_score(text):
    """Return (marker_hits, ratio) after removing [citation IDs]."""
    cleaned = re.sub(r"\[[^\]]+\]", " ", (text or "").lower())
    words = re.findall(r"[a-z']+", cleaned)
    if not words:
        return 0, 0.0
    hits = sum(1 for word in words if word in PIDGIN_OUTPUT_MARKERS)
    return hits, hits / len(words)

def looks_like_pidgin(text):
    hits, ratio = pidgin_score(text)
    return hits >= 2 and ratio >= 0.08

def echoes_question(answer, question, threshold=0.75):
    a = set(re.findall(r"[a-z']+", re.sub(r"\[[^\]]+\]", " ", answer.lower())))
    q = set(re.findall(r"[a-z']+", (question or "").lower()))
    return bool(q) and len(a & q) / len(q) >= threshold

def restore_citations(rewritten, original):
    """Make sure every [ID] in the original answer still appears after conversion."""
    original_ids = re.findall(r"\[([A-Za-z0-9_-]+)\]", original)
    present = set(re.findall(r"\[([A-Za-z0-9_-]+)\]", rewritten))
    missing = [pid for pid in dict.fromkeys(original_ids) if pid not in present]
    if missing:
        rewritten = rewritten.rstrip() + " " + " ".join(f"[{pid}]" for pid in missing)
    return rewritten

def pidginize(english_answer, intent, amendment_ids, question):
    """Return (answer, method). The 1.5B model never writes free Pidgin."""
    cites = list(dict.fromkeys(amendment_ids))
    for cid in re.findall(r"\[([A-Za-z0-9_-]+)\]", english_answer):
        if cid not in cites:
            cites.append(cid)
    cite_text = " ".join(f"[{c}]" for c in cites)
    dates = list(dict.fromkeys(DATE_RE.findall(english_answer)))
    lowered = english_answer.lower()

    # 1) Template for deadline answers that contain exactly one date.
    if intent == "deadline" and len(dates) == 1 and "open" not in lowered:
        if amendment_ids:
            text = (
                "Dem don change di application deadline. "
                f"Di new deadline na {dates[0]}. {cite_text}"
            )
        else:
            text = f"Di application deadline na {dates[0]}. {cite_text}"
        return text, "template"

    # 2) Phrase converter for everything else.
    converted = phrase_convert(english_answer)
    converted = restore_citations(converted, english_answer)
    if looks_like_pidgin(converted) and not echoes_question(converted, question):
        return converted, "phrase_converter"

    # 3) Safe fallback: clear English is better than garbled Pidgin.
    fallback = (
        "Sorry, I no fit write dis one well for Pidgin. "
        "Here be di English answer:\n\n" + english_answer
    )
    return fallback, "english_fallback"

def require_file(path: Path, description: str):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {description}: {path}. Follow the README deployment checklist "
            "and upload the trained model artefacts and data files."
        )

def load_manifest_and_passages():
    manifest_path = DATA_DIR / "source_manifest.csv"
    amendment_path = DATA_DIR / "amendment_register.csv"
    require_file(manifest_path, "source_manifest.csv")
    require_file(amendment_path, "amendment_register.csv")

    manifest = pd.read_csv(manifest_path).fillna("")
    required = {"doc_id", "title", "format", "date", "version", "amends", "permission", "file"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"source_manifest.csv missing columns: {sorted(missing)}")
    if len(manifest) < 8 or manifest["format"].nunique() < 2:
        raise ValueError("The project corpus must contain at least 8 notices in 2 formats.")
    if manifest["doc_id"].astype(str).duplicated().any():
        raise ValueError("Document IDs in source_manifest.csv must be unique.")
    if manifest["permission"].astype(str).str.strip().eq("").any():
        raise ValueError("Every source notice must have a permission record.")

    manifest["date"] = pd.to_datetime(manifest["date"], errors="coerce")
    if manifest["date"].isna().any():
        raise ValueError("Invalid source date. Use YYYY-MM-DD in source_manifest.csv.")

    amended = manifest[manifest["amends"].astype(str).str.strip().ne("")]
    known_ids = set(manifest["doc_id"].astype(str))
    if amended.empty or not set(amended["amends"].astype(str)).issubset(known_ids):
        raise ValueError("The manifest must link the dated amendment to a known earlier document.")

    amendment = pd.read_csv(amendment_path).fillna("")
    amendment_required = {
        "rule_id", "topic", "old_doc_id", "new_doc_id",
        "old_rule", "replacement_rule", "effective_date", "keywords",
    }
    missing = amendment_required - set(amendment.columns)
    if missing:
        raise ValueError(f"amendment_register.csv missing columns: {sorted(missing)}")
    amendment["effective_date"] = pd.to_datetime(amendment["effective_date"], errors="coerce")
    if amendment["effective_date"].isna().any():
        raise ValueError("Invalid amendment effective_date. Use YYYY-MM-DD.")
    if amendment["rule_id"].astype(str).duplicated().any():
        raise ValueError("Amendment rule_id values must be unique.")

    passages = []
    for row in manifest.to_dict(orient="records"):
        doc_id = str(row["doc_id"])
        source_path = (NOTICES_DIR / str(row["file"])).resolve()
        if not source_path.is_relative_to(NOTICES_DIR.resolve()):
            raise ValueError(f"Unsafe notice path in manifest: {row['file']}")
        require_file(source_path, f"notice file for {doc_id}")
        common = {
            "doc_id": doc_id,
            "title": str(row["title"]),
            "date": row["date"].strftime("%Y-%m-%d"),
            "version": str(row["version"]),
            "amends": str(row["amends"]),
        }
        fmt = str(row["format"]).lower().strip()
        if fmt == "pdf":
            reader = PdfReader(str(source_path))
            for page_num, page in enumerate(reader.pages, start=1):
                content = (page.extract_text() or "").strip()
                # Keep each PDF page as a separate traceable passage.
                if content:
                    passages.append({
                        **common,
                        "passage_id": f"{doc_id}-P{page_num:03d}",
                        "text": content,
                        "source_location": f"PDF page {page_num}",
                    })
        elif fmt == "csv":
            frame = pd.read_csv(source_path).fillna("")
            for index, record in frame.iterrows():
                row_text = "; ".join(
                    f"{key}: {value}" for key, value in record.to_dict().items()
                    if str(value).strip()
                )
                if row_text:
                    passages.append({
                        **common,
                        "passage_id": f"{doc_id}-R{index + 1:03d}",
                        "text": row_text,
                        "source_location": f"CSV row {index + 1}",
                    })
        else:
            raise ValueError(f"Unsupported format {fmt!r} for {doc_id}; use pdf or csv.")

    if not passages:
        raise ValueError("No source passages were extracted from the notice files.")

    topics_path = DATA_DIR / "passage_topics.csv"
    if topics_path.exists():
        topics = pd.read_csv(topics_path).fillna("")
        if not {"passage_id", "intents"}.issubset(topics.columns):
            raise ValueError("passage_topics.csv needs passage_id,intents columns.")
        topic_map = dict(zip(topics["passage_id"].astype(str), topics["intents"].astype(str)))
    else:
        topic_map = {}
    for passage in passages:
        passage["intents"] = topic_map.get(passage["passage_id"], "")

    return passages, amendment

def split_question_needs(question):
    cleaned = re.sub(r"\s+", " ", (question or "").strip())
    parts = re.split(
        r"\s+(?:and|also|plus)\s+(?=(?:what|which|when|where|who|how|am\s+i|can\s+i|do\s+i|is\s+there|are\s+there)\b)",
        cleaned,
        flags=re.IGNORECASE,
    )
    return [part.strip(" ?.,") for part in parts if part.strip(" ?.,")] or [cleaned]

def citation_audit(answer_text, evidence_items):
    cited = set(re.findall(r"\[([A-Za-z0-9_-]+)\]", answer_text))
    allowed = {item["passage_id"] for item in evidence_items}
    amendment_ids = sorted(pid for pid in allowed if pid.startswith("AMEND-"))
    amendments_not_cited = [pid for pid in amendment_ids if pid not in cited]

    warning = (
        "This checks citation IDs only. It does not establish that every factual claim "
        "is supported by its cited passage; human review is required."
    )
    if amendments_not_cited:
        warning += (
            " An amendment matched this question but was not cited: the answer may "
            "contain superseded information."
        )
    return {
        "cited_ids": sorted(cited),
        "unknown_citation_ids": sorted(cited - allowed),
        "has_at_least_one_citation": bool(cited),
        "amendments_matched": amendment_ids,
        "amendments_not_cited": amendments_not_cited,
        "warning": warning,
    }

class CampusDeskService:
    def __init__(self):
        # Load the exact passage order used to create the saved embedding matrix.
        passages_path = INDEX_DIR / "passages.json"
        embeddings_path = INDEX_DIR / "passage_embeddings.npy"
        amendment_path = DATA_DIR / "amendment_register.csv"
        baseline_path = CHECKPOINT_DIR / "baseline.joblib"
        metadata_path = ARTIFACT_DIR / "run_metadata.json"

        for path, description in [
            (passages_path, "saved passages.json"),
            (embeddings_path, "saved passage_embeddings.npy"),
            (amendment_path, "amendment_register.csv"),
            (baseline_path, "TF-IDF + Logistic Regression classifier"),
        ]:
            require_file(path, description)

        with open(passages_path, encoding="utf-8") as handle:
            self.passages = json.load(handle)
        if not isinstance(self.passages, list) or not self.passages:
            raise ValueError("artifacts/index/passages.json must contain a non-empty list.")

        self.passage_embeddings = np.load(embeddings_path).astype(np.float32)
        if self.passage_embeddings.ndim != 2:
            raise ValueError("Saved passage embeddings must be a 2D matrix.")
        if self.passage_embeddings.shape[0] != len(self.passages):
            raise ValueError(
                "Passage/embedding mismatch: "
                f"{len(self.passages)} passages but "
                f"{self.passage_embeddings.shape[0]} embedding rows."
            )
        if not np.isfinite(self.passage_embeddings).all():
            raise ValueError("Saved passage embeddings contain NaN or infinite values.")

        self.amendment_register = pd.read_csv(amendment_path).fillna("")
        required_amendment_columns = {
            "rule_id", "topic", "old_doc_id", "new_doc_id",
            "old_rule", "replacement_rule", "effective_date", "keywords",
        }
        missing = required_amendment_columns - set(self.amendment_register.columns)
        if missing:
            raise ValueError(
                f"amendment_register.csv is missing columns: {sorted(missing)}"
            )
        self.amendment_register["effective_date"] = pd.to_datetime(
            self.amendment_register["effective_date"], errors="coerce"
        )
        if self.amendment_register["effective_date"].isna().any():
            raise ValueError("Invalid effective_date in amendment_register.csv.")

        self.selected_classifier = os.getenv(
            "CAMPUSDESK_CLASSIFIER", "baseline"
        ).lower().strip()
        if self.selected_classifier != "baseline":
            raise ValueError(
                "This deployment is configured for TF-IDF + Logistic Regression. "
                "Set CAMPUSDESK_CLASSIFIER=baseline."
            )

        self.baseline = joblib.load(baseline_path)
        if not hasattr(self.baseline, "predict"):
            raise TypeError("Loaded classifier does not provide a predict() method.")
        self.encoder_classifier = None

        # Load the query embedder only; passage embeddings are already packaged.
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_ID, device=DEVICE)
        embedding_dimension = int(self.passage_embeddings.shape[1])
        probe = self.embedder.encode(
            ["CampusDesk embedding dimension check"],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if probe.shape[1] != embedding_dimension:
            raise ValueError(
                "Embedding model dimension mismatch: saved index has "
                f"{embedding_dimension}, model produces {probe.shape[1]}."
            )

        self.generator = pipeline(
            "text-generation",
            model=GENERATOR_MODEL_ID,
            device=DEVICE,
            torch_dtype=TORCH_DTYPE,
        )

        # Load Whisper at startup as well, rather than loading it during a GPU request.
        self.asr = pipeline(
            "automatic-speech-recognition",
            model=ASR_MODEL_ID,
            chunk_length_s=30,
            device=DEVICE,
        )

    def predict_intent(self, question):
        if self.selected_classifier == "baseline":
            return str(self.baseline.predict([question])[0])
        result = self.encoder_classifier(question, truncation=True)
        return str(result[0]["label"])

    def retrieve_passages(self, question, intent=None, k=3):
        query_embedding = self.embedder.encode(
            [question], convert_to_numpy=True, normalize_embeddings=True
        )[0]
        scores = self.passage_embeddings @ query_embedding
        if intent:
            for index, item in enumerate(self.passages):
                tags = [tag.strip() for tag in str(item.get("intents", "")).split(";")]
                if intent in tags:
                    scores[index] += 0.05

        # Separate opening-date questions from deadline questions. Both contain
        # bursary/date language, so semantic similarity alone can select the wrong date.
        q = (question or "").lower()
        opening_query = bool(re.search(
            r"\b(open|opens|opening|start|starts|begin|begins|commence|commencement)\b", q
        )) or bool(re.search(r"\b(when|date)\b.*\b(go|dem go)\b", q))
        deadline_query = bool(re.search(
            r"\b(deadline|close|closes|closing|last date|due date)\b", q
        )) or ("deadline" in q or "closing date" in q)
        for index, item in enumerate(self.passages):
            passage_text = str(item.get("text", "")).lower()
            if opening_query and re.search(
                r"\b(open|opens|opening|start date|commence|commencement)\b",
                passage_text
            ):
                scores[index] += 0.30
            if deadline_query and re.search(
                r"\b(deadline|closing date|closes|close date|last date)\b",
                passage_text
            ):
                scores[index] += 0.30

        indices = np.argsort(-scores)[:k]
        results = []
        for index in indices:
            hit = dict(self.passages[index])
            hit["score"] = float(scores[index])
            results.append(hit)
        return results

    def find_rule_amendments(self, question):
        query = question.lower()
        matched = []
        for _, rule in self.amendment_register.iterrows():
            keywords = [word.strip().lower() for word in str(rule["keywords"]).split(";") if word.strip()]
            topic = str(rule["topic"]).strip().lower()
            if (topic and topic in query) or any(word in query for word in keywords):
                effective = rule["effective_date"].strftime("%Y-%m-%d")
                matched.append({
                    "passage_id": f"AMEND-{rule['rule_id']}",
                    "title": "Rule-level amendment register",
                    "date": effective,
                    "version": "",
                    "source_location": "amendment_register.csv",
                    "text": (
                        f"Rule {rule['rule_id']} ({rule['topic']}): the earlier rule was "
                        f"'{rule['old_rule']}'. The replacement rule is "
                        f"'{rule['replacement_rule']}', effective {effective}."
                    ),
                })
        return matched

    def retrieve_evidence(self, question, intent=None, k=3):
        subquestions = split_question_needs(question)
        per_part = []
        combined = []
        for subquestion in subquestions:
            hits = self.retrieve_passages(
                subquestion, intent=intent if len(subquestions) == 1 else None, k=k
            )
            per_part.append({"question_part": subquestion, "passages": hits})
            combined.extend(hits)

        # Keep the best passages for EACH part of a multi-part question.
        unique = {}
        for hit in combined:
            pid = hit["passage_id"]
            if pid not in unique or hit["score"] > unique[pid]["score"]:
                unique[pid] = hit
        ranked = sorted(unique.values(), key=lambda item: item["score"], reverse=True)
        amendments = self.find_rule_amendments(question)

        # Amendments go FIRST so the model reads the authoritative rule before the
        # older passages that it replaces.
        evidence_map = {item["passage_id"]: item for item in amendments + ranked}
        return ranked, list(evidence_map.values()), per_part

    @staticmethod
    def _extract_text(output):
        """Normalize plain-text and chat-message output from the pipeline."""
        generated = output[0].get("generated_text", "") if output else ""
        if isinstance(generated, list):
            assistant_messages = [
                item for item in generated
                if isinstance(item, dict) and item.get("role") == "assistant"
            ]
            text = assistant_messages[-1].get("content", "") if assistant_messages else ""
        elif isinstance(generated, dict):
            text = generated.get("content", generated.get("text", ""))
        else:
            text = str(generated)
        return text.strip()

    def generate_answer(self, question, evidence_items, per_part, reply_language):
        """Return (answer_text, info). The model path ALWAYS writes English."""
        evidence_text = "\n\n".join(
            f"[{item['passage_id']}] Date: {item.get('date','')}; "
            f"Version: {item.get('version','')}; Location: {item.get('source_location','')}\n"
            f"{item['text']}"
            for item in evidence_items
        )
        part_text = "\n".join(
            f"- {part['question_part']}: " +
            ", ".join(item["passage_id"] for item in part["passages"])
            for part in per_part
        )

        # Deterministic guard for one specific eligibility question only.
        # It must not affect deadline, date, document or payment questions.
        q = (question or "").lower()
        asks_if_part_time_can_apply = (
            bool(re.search(r"part[- ]?time", q))
            and bool(re.search(r"\b(can|could|may|fit|eligible|apply)\b", q))
            and not bool(re.search(r"\b(cannot|can't|can not|not eligible|ineligible)\b", q))
        )
        full_time_evidence = next(
            (
                item for item in evidence_items
                if re.search(r"full[- ]time", str(item.get("text", "")).lower())
                and re.search(r"undergraduate|student|applicant", str(item.get("text", "")).lower())
            ),
            None,
        )
        if asks_if_part_time_can_apply and full_time_evidence:
            citation = f"[{full_time_evidence['passage_id']}]"
            if reply_language == "Nigerian Pidgin":
                text = (
                    "No. Part-time students no fit apply for the Greenfield University bursary. "
                    "Na full-time undergraduate students fit apply, provided say dem meet the "
                    f"other eligibility requirements. {citation}"
                )
            else:
                text = (
                    "No. Part-time students are not eligible to apply for the Greenfield University "
                    "bursary. Applicants must be full-time undergraduates and meet the other "
                    f"eligibility requirements. {citation}"
                )
            return text, {"deterministic": True}

        polarity_rule = (
            "For every yes/no question, identify exactly what the student is asking and decide "
            "whether the supplied evidence supports Yes or No. Put that direct answer first. "
            "Do not answer a different question, introduce an eligibility issue that was not asked, "
            "or reuse an answer from a previous request. Check negation and conditions carefully."
        )
        date_rule = (
            "Keep application opening date and application deadline separate. If asked when "
            "applications OPEN, give only the opening date supported by evidence. If asked for "
            "the DEADLINE or closing date, give the applicable deadline, respecting any dated "
            "amendment. An amendment changes only the rule it explicitly replaces. If an evidence "
            "passage ID starts with AMEND-, it overrides the older passages for that rule: state "
            "the replacement rule and its effective date, and cite that AMEND- ID."
        )

        # The student's question may be in Pidgin, but the answer is always written in
        # English here. Pidgin output is produced afterwards by pidginize().
        user_prompt = (
            "REPLY LANGUAGE: Standard English.\n"
            f"{polarity_rule}\n{date_rule}\n"
            f"Original student question (it may be in Nigerian Pidgin): {question}\n"
            f"Question parts and their retrieved passage IDs:\n{part_text}\n\n"
            f"Evidence passages (the only source of facts):\n{evidence_text}\n\n"
            "Answer only what the evidence supports. Do not invent or infer eligibility rules, "
            "dates, amounts, documents or procedures. If the evidence does not answer a part, "
            "say the notices do not specify it. Cite each material factual statement with the "
            "exact passage ID in square brackets. Do not repeat the question. "
            "Do not add a heading unless useful. "
            "Do not turn a condition into an exception or permission. If evidence states "
            "that a category is not eligible, begin with No and state that exclusion plainly. "
            "Keep the response concise.\n\n"
            "MANDATORY REPLY LANGUAGE: Standard English. Write the entire answer in clear "
            "Standard English."
        )
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": user_prompt},
        ]
        output = self.generator(
            messages,
            max_new_tokens=260,
            do_sample=False,
            return_full_text=False,
        )
        answer = self._extract_text(output)
        if not answer:
            raise RuntimeError(
                "The language model returned an empty answer. Please try again; "
                "if the problem continues, check the model logs and available memory."
            )
        return answer, {"deterministic": False}

    def answer(self, question, reply_language="Auto-detect"):
        question = (question or "").strip()
        if not question:
            raise ValueError("Enter or transcribe a question first.")
        started = time.time()
        resolved_language = detect_reply_language(question, reply_language)

        # A classifier failure should not take down the entire helpdesk.
        classifier_error = None
        try:
            intent = self.predict_intent(question)
        except Exception as exc:
            intent = None
            classifier_error = f"{type(exc).__name__}: {exc}"

        top_hits, evidence, per_part = self.retrieve_evidence(
            question, intent=intent, k=3
        )
        amendment_ids = [
            item["passage_id"] for item in evidence
            if item["passage_id"].startswith("AMEND-")
        ]

        answer_text, gen_info = self.generate_answer(
            question, evidence, per_part, resolved_language
        )
        raw_model_output = answer_text

        # ---- Convert the English answer to Pidgin in a controlled way ----
        conversion_method = None
        if resolved_language == "Nigerian Pidgin" and not gen_info["deterministic"]:
            answer_text, conversion_method = pidginize(
                answer_text, intent, amendment_ids, question
            )

        # ---- Make sure a matched amendment is cited ----
        cited_now = set(re.findall(r"\[([A-Za-z0-9_-]+)\]", answer_text))
        missing_amendments = [a for a in amendment_ids if a not in cited_now]
        amendment_citation_appended = False
        if missing_amendments:
            dates = {
                item["passage_id"]: item.get("date", "")
                for item in evidence if item["passage_id"] in missing_amendments
            }
            refs = " ".join(f"[{a}]" for a in missing_amendments)
            effective = next(iter(dates.values()), "")
            if resolved_language == "Nigerian Pidgin":
                note = f"Note: dem don amend dis rule (effective {effective}). Check {refs}."
            else:
                note = f"Note: this rule has been amended (effective {effective}). See {refs}."
            answer_text = f"{answer_text.rstrip()}\n\n{note}"
            amendment_citation_appended = True

        audit = citation_audit(answer_text, evidence)
        trace = {
            "requested_reply_language": reply_language,
            "resolved_reply_language": resolved_language,
            "selected_classifier": self.selected_classifier,
            "predicted_primary_intent": intent,
            "classifier_error": classifier_error,
            "question_parts": [part["question_part"] for part in per_part],
            "retrieval_by_question_part": {
                part["question_part"]: [item["passage_id"] for item in part["passages"]]
                for part in per_part
            },
            "retrieved_passage_ids": [item["passage_id"] for item in top_hits],
            "expanded_evidence_ids": [item["passage_id"] for item in evidence],
            "amendment_register_matches": amendment_ids,
            "raw_model_output": raw_model_output,
            "pidgin_conversion_method": conversion_method,
            "amendment_citation_appended": amendment_citation_appended,
            "output_language_ok": (
                conversion_method in ("template", "phrase_converter")
                if resolved_language == "Nigerian Pidgin" and not gen_info["deterministic"]
                else None
            ),
            "citation_audit": audit,
            "latency_seconds": round(time.time() - started, 2),
        }
        return answer_text, evidence, trace

    def transcribe(self, audio_path):
        if not audio_path:
            return ""
        result = self.asr(audio_path)
        return str(result.get("text", "")).strip()

def language_regression_tests():
    """Fast language-routing checks; these do not load any ML models."""
    cases = [
        ("When dem go open the 2027 bursary application?", "Nigerian Pidgin"),
        ("Which date dem don change the bursary deadline to?", "Nigerian Pidgin"),
        ("Abeg, wetin be the documents wey I need?", "Nigerian Pidgin"),
        ("Abeg tell me di current application deadline", "Nigerian Pidgin"),
        ("Dem don change di application deadline", "Nigerian Pidgin"),
        ("Di deadline don change?", "Nigerian Pidgin"),
        ("When will the 2027 bursary application open?", "English"),
        ("What is the application deadline?", "English"),
        ("How do I make an application?", "English"),
        ("Does the bursary fit my course?", "English"),
    ]
    return [
        {
            "question": question,
            "expected": expected,
            "detected": detect_reply_language(question, "Auto-detect"),
            "passed": detect_reply_language(question, "Auto-detect") == expected,
        }
        for question, expected in cases
    ]


service = None

def initialise():
    global service
    if service is None:
        service = CampusDeskService()
    return service


# ZeroGPU requires models to be placed on its managed CUDA device at startup.
# This also avoids loading large models inside a user's time-limited GPU request.
service = CampusDeskService()

def format_evidence(items):
    if not items:
        return "No evidence passages were retrieved."
    return "\n\n".join(
        f"**[{item['passage_id']}]** | {item.get('date','')} | "
        f"{item.get('title','')}\n\n{item['text']}"
        for item in items
    )

@spaces.GPU(duration=60)
def ui_ask(question, reply_language):
    try:
        answer, evidence, trace = initialise().answer(question, reply_language)
        return answer, format_evidence(evidence), json.dumps(trace, indent=2, ensure_ascii=False)
    except Exception as exc:
        return f"Unable to answer: {exc}", "", "{}"

@spaces.GPU(duration=60)
def ui_transcribe(audio_path):
    if not audio_path:
        return "", "No audio was received. Check microphone permission or upload an audio file."
    try:
        text = initialise().transcribe(audio_path)
        if not text:
            return "", "No speech was detected. Try recording again in a quiet environment."
        return text, "Transcription completed. Review the transcript before submitting."
    except Exception as exc:
        return "", f"Transcription error ({type(exc).__name__}): {exc}"

with gr.Blocks(title="CampusDesk AI") as demo:
    gr.Markdown(
        "# CampusDesk AI\n"
        "A bilingual student bursary helpdesk for a **fictional university**. "
        "Answers are generated from the project's supplied notices, with passage citations. "
        "This is a capstone demonstration, not an official university service. "
        "For voice input, allow microphone access in your browser or upload an audio file."
    )
    with gr.Tab("Ask by text"):
        question = gr.Textbox(
            label="Student question",
            placeholder="Example: When is the deadline, and which documents do I need?",
            lines=3,
        )
        language = gr.Radio(
            ["Auto-detect", "English", "Nigerian Pidgin"],
            value="Auto-detect",
            label="Preferred answer language",
            info="Auto-detect follows the language of the student's question.",
        )
        ask = gr.Button("Ask CampusDesk AI", variant="primary")
        answer_out = gr.Markdown(label="Answer")
        evidence_out = gr.Markdown(label="Retrieved evidence")
        trace_out = gr.Code(label="Diagnostic trace", language="json")
        ask.click(ui_ask, inputs=[question, language], outputs=[answer_out, evidence_out, trace_out])

    with gr.Tab("Ask by voice"):
        audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Record or upload audio")
        transcribe = gr.Button("Transcribe audio")
        transcription_status = gr.Markdown()
        transcript = gr.Textbox(
            label="Editable transcript",
            placeholder="Transcript appears here. Correct it before submitting.",
            lines=3,
        )
        voice_language = gr.Radio(
            ["Auto-detect", "English", "Nigerian Pidgin"],
            value="Auto-detect",
            label="Preferred answer language",
            info="Auto-detect follows the language of the edited transcript.",
        )
        submit_transcript = gr.Button("Submit edited transcript", variant="primary")
        voice_answer = gr.Markdown(label="Answer")
        voice_evidence = gr.Markdown(label="Retrieved evidence")
        voice_trace = gr.Code(label="Diagnostic trace", language="json")
        transcribe.click(
            ui_transcribe,
            inputs=[audio],
            outputs=[transcript, transcription_status],
        )
        submit_transcript.click(
            ui_ask,
            inputs=[transcript, voice_language],
            outputs=[voice_answer, voice_evidence, voice_trace],
        )

    gr.Markdown(
        "### Privacy and limitations\n"
        "Use only fictional project data and consented test recordings. Audio is transcribed by "
        "the configured Whisper model; verify hosting, temporary-file handling and provider "
        "processing before using real student information. Nigerian Pidgin speech accuracy "
        "must be measured. The citation audit checks citation IDs, not factual entailment."
    )

if __name__ == "__main__":
    # On Hugging Face Spaces, the platform provides the port and expects the app to bind to 0.0.0.0.
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
    )
