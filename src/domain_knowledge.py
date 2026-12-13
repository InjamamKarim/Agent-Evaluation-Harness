"""Domain knowledge collection, lightweight BM25 grounding, data auditing, and SME discovery.

A senior AI engineer never starts by tweaking prompts blindly: they first inspect
the data distribution, harvest domain terminology and boundaries, detect dataset
leakage and look-alike confusion pairs, measure KB coverage, and prepare targeted
subject-matter-expert (SME) discovery questions.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "to", "of", "and", "or", "in", "on", "for", "with", "that", "this",
        "it", "you", "your", "can", "will", "only", "if", "must", "should",
        "do", "does", "did", "i", "my", "we", "our", "me", "what", "how",
        "when", "where", "which", "who", "why", "from", "into", "by", "at",
        "as", "about", "after", "before", "per", "get", "have", "has", "had",
        "not", "no", "yes", "all", "any", "up", "out", "just", "they", "their",
    }
)


def tokenize(text: str) -> list[str]:
    """Extract normalized alphanumeric tokens excluding common stopwords."""
    raw = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [tok for tok in raw if tok not in _STOPWORDS and len(tok) > 1]


def bigrams(tokens: list[str]) -> set[str]:
    """Generate adjacent token bigrams for phrase-sensitive matching."""
    return {f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)}


@dataclass(frozen=True)
class DomainDocument:
    """Single unit of grounded domain knowledge."""

    doc_id: str
    domain: str
    title: str
    content: str
    doc_type: str = "policy"  # policy | procedure | ambiguity_rule | refusal_boundary
    key_facts: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    triggers: tuple[str, ...] = ()
    required_clarification: str | None = None
    lookalike_warning: str | None = None

    @property
    def searchable_text(self) -> str:
        parts = [
            self.title,
            self.content,
            " ".join(self.key_facts),
            " ".join(self.entities),
            " ".join(self.triggers),
        ]
        return " ".join(p for p in parts if p)


@dataclass(frozen=True)
class RetrievalHit:
    """Ranked domain knowledge match for a user query."""

    doc: DomainDocument
    score: float
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class DataQualityIssue:
    """Actionable defect discovered during domain & evaluation dataset auditing."""

    severity: str  # "critical" | "warning" | "info"
    code: str
    message: str
    affected_ids: tuple[str, ...] = ()
    recommendation: str = ""


@dataclass(frozen=True)
class LookAlikePair:
    """Two distinct golden-set questions with high lexical overlap but different answers."""

    id_a: str
    id_b: str
    question_a: str
    question_b: str
    similarity: float
    risk_note: str


@dataclass(frozen=True)
class DomainProfile:
    """Comprehensive domain knowledge & data health audit for any project dataset."""

    project_name: str
    dataset_size: int
    kb_doc_count: int
    category_distribution: dict[str, int]
    domain_distribution: dict[str, int]
    extracted_glossary: tuple[str, ...]
    lookalike_pairs: tuple[LookAlikePair, ...]
    kb_coverage_rate: float
    uncovered_item_ids: tuple[str, ...]
    data_quality_issues: tuple[DataQualityIssue, ...]
    sme_interview_questions: tuple[str, ...]
    knowledge_collection_playbook: tuple[str, ...]

    def to_markdown(self) -> str:
        lines = [
            f"# Domain Knowledge & Data Quality Audit: {self.project_name}",
            "",
            "## 1. Corpus & Slice Coverage",
            f"- **Golden Set Size**: {self.dataset_size} items",
            f"- **Domain KB Documents**: {self.kb_doc_count} structured records",
            f"- **KB Grounding Coverage**: {self.kb_coverage_rate:.1%}"
            + (
                f" (uncovered: {', '.join(self.uncovered_item_ids)})"
                if self.uncovered_item_ids
                else " (100% of retrievable items mapped to domain KB)"
            ),
            "",
            "| Category Slice | Count | Share | Statistical Readiness |",
            "| --- | ---: | ---: | --- |",
        ]
        for cat, count in sorted(self.category_distribution.items()):
            share = count / max(self.dataset_size, 1)
            readiness = "Adequate pilot" if count >= 10 else "Underpowered slice (expand to >=20)"
            lines.append(f"| `{cat}` | {count} | {share:.1%} | {readiness} |")

        lines.extend(
            [
                "",
                "## 2. Extracted Domain Glossary & High-Signal Terminology",
                ", ".join(f"`{term}`" for term in self.extracted_glossary[:20]) or "_None extracted_",
                "",
                "## 3. Automatically Detected Look-Alike Confusion Pairs",
            ]
        )
        if self.lookalike_pairs:
            for pair in self.lookalike_pairs:
                lines.append(
                    f"- **`{pair.id_a}` vs `{pair.id_b}`** (similarity={pair.similarity:.2f}): "
                    f"\"{pair.question_a}\" <-> \"{pair.question_b}\" — {pair.risk_note}"
                )
        else:
            lines.append("- No high-overlap look-alike confusion pairs detected.")

        lines.extend(["", "## 4. Data Quality & Leakage Audit Findings"])
        if self.data_quality_issues:
            for issue in self.data_quality_issues:
                affected = f" [{', '.join(issue.affected_ids)}]" if issue.affected_ids else ""
                lines.append(
                    f"- **[{issue.severity.upper()}] `{issue.code}`**{affected}: {issue.message} "
                    f"*Fix*: {issue.recommendation}"
                )
        else:
            lines.append("- No critical dataset quality or leakage issues detected.")

        lines.extend(["", "## 5. Targeted SME Domain Discovery Questions"])
        for idx, q in enumerate(self.sme_interview_questions, start=1):
            lines.append(f"{idx}. {q}")

        lines.extend(["", "## 6. Reusable Domain Knowledge Collection Playbook"])
        for idx, step in enumerate(self.knowledge_collection_playbook, start=1):
            lines.append(f"{idx}. {step}")

        return "\n".join(lines) + "\n"


class DomainKnowledgeBase:
    """Zero-dependency BM25 + trigger-phrase + bigram retriever over domain documents."""

    def __init__(self, documents: list[DomainDocument]) -> None:
        self.documents = list(documents)
        self._doc_tokens: list[list[str]] = [tokenize(d.searchable_text) for d in self.documents]
        self._doc_bigrams: list[set[str]] = [bigrams(toks) for toks in self._doc_tokens]
        self._avgdl = (
            sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)
            if self._doc_tokens
            else 1.0
        )
        df: Counter[str] = Counter()
        for toks in self._doc_tokens:
            for tok in set(toks):
                df[tok] += 1
        n_docs = max(len(self.documents), 1)
        self._idf: dict[str, float] = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    @classmethod
    def from_json_file(cls, path: Path) -> DomainKnowledgeBase:
        """Load structured domain knowledge documents from a JSON file."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"Domain KB at {path} must be a JSON list.")
        docs: list[DomainDocument] = []
        for idx, item in enumerate(raw):
            docs.append(
                DomainDocument(
                    doc_id=str(item.get("doc_id", f"doc_{idx}")),
                    domain=str(item.get("domain", "general")),
                    title=str(item.get("title", f"Document {idx}")),
                    content=str(item.get("content", "")),
                    doc_type=str(item.get("doc_type", "policy")),
                    key_facts=tuple(str(x) for x in item.get("key_facts", [])),
                    entities=tuple(str(x) for x in item.get("entities", [])),
                    triggers=tuple(str(x) for x in item.get("triggers", [])),
                    required_clarification=item.get("required_clarification"),
                    lookalike_warning=item.get("lookalike_warning"),
                )
            )
        return cls(docs)

    @classmethod
    def from_directory(cls, directory: Path) -> DomainKnowledgeBase:
        """Ingest Markdown, plain text, or JSON/JSONL knowledge files for any new project."""
        docs: list[DomainDocument] = []
        for file_path in sorted(directory.rglob("*")):
            if not file_path.is_file():
                continue
            suffix = file_path.suffix.lower()
            if suffix == ".json":
                try:
                    raw = json.loads(file_path.read_text(encoding="utf-8"))
                    if isinstance(raw, list) and raw and isinstance(raw[0], dict) and "content" in raw[0]:
                        docs.extend(cls.from_json_file(file_path).documents)
                except (json.JSONDecodeError, ValueError):
                    continue
            elif suffix in {".md", ".txt"}:
                text = file_path.read_text(encoding="utf-8", errors="replace").strip()
                if not text:
                    continue
                paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
                for idx, para in enumerate(paragraphs):
                    docs.append(
                        DomainDocument(
                            doc_id=f"{file_path.stem}_{idx}",
                            domain=file_path.parent.name,
                            title=f"{file_path.stem} (section {idx + 1})",
                            content=para,
                            doc_type="policy",
                        )
                    )
        return cls(docs)

    @classmethod
    def from_golden_set(cls, items: list[dict[str, Any]]) -> DomainKnowledgeBase:
        """Bootstrap a provisional KB from an existing golden set when no raw KB exists yet."""
        docs: list[DomainDocument] = []
        for item in items:
            cat = str(item.get("category", "retrieve"))
            doc_type = {
                "clarify": "ambiguity_rule",
                "refuse": "refusal_boundary",
            }.get(cat, "policy")
            docs.append(
                DomainDocument(
                    doc_id=f"boot_{item['id']}",
                    domain=cat,
                    title=str(item["question"]),
                    content=str(item["expected"]),
                    doc_type=doc_type,
                    required_clarification=str(item["expected"]) if cat == "clarify" else None,
                )
            )
        return cls(docs)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        doc_types: set[str] | None = None,
    ) -> list[RetrievalHit]:
        """Score and return top-k domain documents using BM25 + trigger phrase boosts."""
        if not self.documents:
            return []

        q_lower = query.lower()
        q_tokens = tokenize(query)
        q_bigrams = bigrams(q_tokens)
        k1, b = 1.5, 0.75

        scored: list[RetrievalHit] = []
        for doc, doc_toks, doc_bi in zip(self.documents, self._doc_tokens, self._doc_bigrams):
            if doc_types is not None and doc.doc_type not in doc_types:
                continue

            tf = Counter(doc_toks)
            dl = max(len(doc_toks), 1)
            bm25 = 0.0
            matched: list[str] = []

            for tok in set(q_tokens):
                freq = tf.get(tok, 0)
                if freq == 0:
                    continue
                matched.append(tok)
                idf = self._idf.get(tok, 0.5)
                denom = freq + k1 * (1.0 - b + b * (dl / self._avgdl))
                bm25 += idf * ((freq * (k1 + 1.0)) / denom)

            # Bigram overlap boost (crucial for distinguishing look-alike procedures)
            shared_bi = q_bigrams & doc_bi
            bigram_boost = 1.6 * len(shared_bi)

            # Explicit domain trigger phrase boost
            trigger_boost = 0.0
            for trig in doc.triggers:
                t_low = trig.lower()
                if t_low in q_lower:
                    # Longer exact phrase matches receive stronger weight
                    trigger_boost += 2.2 + 0.4 * len(t_low.split())
                    matched.append(t_low)

            total = bm25 + bigram_boost + trigger_boost
            if total > 0.0:
                scored.append(
                    RetrievalHit(
                        doc=doc,
                        score=round(total, 4),
                        matched_terms=tuple(dict.fromkeys(matched)),
                    )
                )

        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def retrieval_confidence(self, hits: list[RetrievalHit]) -> tuple[float, float]:
        """Return (confidence_0_to_1, top1_vs_top2_margin) for routing decisions."""
        if not hits:
            return (0.0, 0.0)
        top1 = hits[0].score
        top2 = hits[1].score if len(hits) > 1 else 0.0
        # Smooth squashing curve calibrated to BM25 + trigger score scale
        confidence = round(1.0 - math.exp(-top1 / 5.0), 4)
        margin = round((top1 - top2) / max(top1, 1e-6), 4)
        return (confidence, margin)


class DomainKnowledgeCollector:
    """Systematic domain-knowledge ingestion, data audit, and SME discovery engine."""

    LEAKAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("explicit_clarify_prefix", re.compile(r"^\s*please\s+clarify\s*:", re.I)),
        ("explicit_refuse_prefix", re.compile(r"^\s*(?:refuse|do\s+not\s+answer)\s*:", re.I)),
        ("category_tag_leak", re.compile(r"^\s*\[(retrieve|clarify|refuse|edge_case)\]", re.I)),
    )

    STANDARD_PLAYBOOK: tuple[str, ...] = (
        "Artifact Inventory: Collect authoritative SOPs, policy docs, API specs, escalation tickets, and refusal boundaries; version and timestamp every source.",
        "Exploratory Data & Jargon Mining: Profile query intent slices, extract proprietary vocabulary/acronyms (e.g., internal policy names), and flag dataset leakage before modeling.",
        "Look-Alike & Boundary Mapping: Identify high-similarity confusion pairs (distinct intents sharing keywords) and write explicit disambiguation rubrics.",
        "SME Calibration Loop: Interview domain experts on the uncovered gaps, ambiguous intents, and asymmetric business costs (hallucination cost vs over-refusal cost).",
        "Living Golden Set & Production Feedback: Promote real production failure modes and drift slices into versioned regression tests every sprint.",
    )

    def profile_dataset(
        self,
        golden_set: list[dict[str, Any]],
        kb: DomainKnowledgeBase | None = None,
        *,
        project_name: str = "Agent Project",
    ) -> DomainProfile:
        """Audit a project's golden set & KB to surface domain knowledge and data risks."""
        cat_counts: Counter[str] = Counter(str(item.get("category", "unknown")) for item in golden_set)
        dom_counts: Counter[str] = Counter(
            doc.domain for doc in (kb.documents if kb else [])
        )

        glossary = self._extract_glossary(golden_set, kb)
        lookalikes = self._detect_lookalike_pairs(golden_set)
        issues: list[DataQualityIssue] = []

        # 1. Leakage detection
        for code, pattern in self.LEAKAGE_PATTERNS:
            leaked_ids = [
                str(item["id"])
                for item in golden_set
                if pattern.search(str(item.get("question", "")))
            ]
            if leaked_ids:
                issues.append(
                    DataQualityIssue(
                        severity="critical",
                        code=f"prompt_leakage_{code}",
                        message=(
                            f"{len(leaked_ids)} golden-set questions contain synthetic label cues "
                            f"matching `{pattern.pattern}`, inflating evaluation accuracy."
                        ),
                        affected_ids=tuple(leaked_ids),
                        recommendation="Rewrite prompts to reflect natural user phrasing without label hints.",
                    )
                )

        # 2. Duplicate / near-duplicate question detection
        seen_norm: dict[str, str] = {}
        dup_ids: list[str] = []
        for item in golden_set:
            norm = " ".join(tokenize(str(item.get("question", ""))))
            if norm in seen_norm:
                dup_ids.append(f"{seen_norm[norm]}=={item['id']}")
            else:
                seen_norm[norm] = str(item["id"])
        if dup_ids:
            issues.append(
                DataQualityIssue(
                    severity="warning",
                    code="duplicate_questions",
                    message=f"Found {len(dup_ids)} duplicate normalized questions.",
                    affected_ids=tuple(dup_ids),
                    recommendation="Deduplicate or diversify phrasing to avoid double-counting.",
                )
            )

        # 3. Underpowered slices & missing critical behavioral slices
        expected_core_slices = {"retrieve", "clarify", "refuse", "edge_case"}
        missing_slices = sorted(expected_core_slices - set(cat_counts.keys()))
        if missing_slices:
            issues.append(
                DataQualityIssue(
                    severity="warning",
                    code="missing_behavioral_slices",
                    message=f"Dataset is missing critical behavioral slices: {', '.join(missing_slices)}.",
                    recommendation="Add targeted examples for every missing behavioral category before launch.",
                )
            )

        underpowered = [cat for cat, cnt in cat_counts.items() if cnt < 10]
        if underpowered:
            issues.append(
                DataQualityIssue(
                    severity="info",
                    code="underpowered_category_slices",
                    message=(
                        f"Slices with n<10 ({', '.join(sorted(underpowered))}) have wide Wilson CIs "
                        f"and low paired statistical power."
                    ),
                    affected_ids=tuple(sorted(underpowered)),
                    recommendation="Expand critical slices (especially refuse & edge_case) to >=25 items.",
                )
            )

        # 4. KB grounding coverage audit
        uncovered: list[str] = []
        checkable = [item for item in golden_set if item.get("category") != "refuse"]
        if kb and kb.documents and checkable:
            for item in checkable:
                hits = kb.retrieve(str(item["question"]), top_k=1)
                conf, _ = kb.retrieval_confidence(hits)
                if not hits or conf < 0.35:
                    uncovered.append(str(item["id"]))
            coverage = (len(checkable) - len(uncovered)) / len(checkable)
        else:
            coverage = 0.0
            uncovered = [str(item["id"]) for item in checkable]

        if coverage < 0.90:
            issues.append(
                DataQualityIssue(
                    severity="critical" if coverage < 0.70 else "warning",
                    code="domain_kb_coverage_gap",
                    message=(
                        f"Only {coverage:.1%} of non-refusal golden items have confident domain KB backing."
                    ),
                    affected_ids=tuple(uncovered[:10]),
                    recommendation="Ingest missing authoritative domain policies before tuning prompts or scaling models.",
                )
            )

        sme_questions = self._build_sme_questions(
            glossary=glossary,
            lookalikes=lookalikes,
            uncovered=uncovered,
            cat_counts=cat_counts,
        )

        return DomainProfile(
            project_name=project_name,
            dataset_size=len(golden_set),
            kb_doc_count=len(kb.documents) if kb else 0,
            category_distribution=dict(cat_counts),
            domain_distribution=dict(dom_counts),
            extracted_glossary=tuple(glossary),
            lookalike_pairs=tuple(lookalikes),
            kb_coverage_rate=round(coverage, 4),
            uncovered_item_ids=tuple(uncovered),
            data_quality_issues=tuple(issues),
            sme_interview_questions=tuple(sme_questions),
            knowledge_collection_playbook=self.STANDARD_PLAYBOOK,
        )

    @staticmethod
    def _extract_glossary(
        golden_set: list[dict[str, Any]],
        kb: DomainKnowledgeBase | None,
    ) -> list[str]:
        """Mine domain-specific acronyms, numeric SLAs, and named concepts."""
        terms: Counter[str] = Counter()
        corpus_texts: list[str] = []
        for item in golden_set:
            corpus_texts.append(str(item.get("question", "")))
            corpus_texts.append(str(item.get("expected", "")))
        if kb:
            for doc in kb.documents:
                corpus_texts.append(doc.title)
                corpus_texts.append(doc.content)
                for entity in doc.entities:
                    terms[entity] += 3

        joined = "\n".join(corpus_texts)
        # Acronyms (MFA, SSO, SAML, SLA, PII, VPC, CSV, JSON, API)
        for acr in re.findall(r"\b[A-Z]{2,6}(?:\s+2\.0)?\b", joined):
            if acr not in {"UTC", "AM", "PM", "ID", "VS"}:
                terms[acr] += 2
        # Parenthetical domain jargon like "(called tiffin days)"
        for jargon in re.findall(r"called\s+([a-zA-Z0-9\s-]{3,28})", joined, flags=re.I):
            cleaned = jargon.strip(" .),;:")
            if cleaned:
                terms[cleaned] += 5
        # Numeric policy constraints (e.g., "24 days", "99.95%", "15 minutes", "120 requests")
        for metric in re.findall(
            r"\b\d+(?:\.\d+)?(?:\s*%|\s+(?:days?|minutes?|hours?|requests|business days))\b",
            joined,
            flags=re.I,
        ):
            terms[metric.strip()] += 2

        return [term for term, _ in terms.most_common(25)]

    @staticmethod
    def _detect_lookalike_pairs(
        golden_set: list[dict[str, Any]],
        threshold: float = 0.20,
    ) -> list[LookAlikePair]:
        """Find question pairs with shared action/topic keywords but divergent expected answers."""
        q_sets = [set(tokenize(str(item.get("question", "")))) for item in golden_set]
        e_sets = [set(tokenize(str(item.get("expected", "")))) for item in golden_set]

        # Compute document frequency of question tokens so rare shared terms (e.g. 'cancel', 'leave') stand out
        df: Counter[str] = Counter()
        for q_set in q_sets:
            for tok in q_set:
                df[tok] += 1

        pairs: list[LookAlikePair] = []
        n = len(golden_set)
        for i in range(n):
            for j in range(i + 1, n):
                if not q_sets[i] or not q_sets[j]:
                    continue
                shared = q_sets[i] & q_sets[j]
                if not shared:
                    continue
                q_union = q_sets[i] | q_sets[j]
                q_sim = len(shared) / len(q_union)
                has_rare_shared_anchor = any(df[tok] <= max(3, int(0.15 * n)) for tok in shared)
                if q_sim < threshold or (q_sim < 0.28 and not has_rare_shared_anchor):
                    continue
                e_union = e_sets[i] | e_sets[j]
                e_sim = len(e_sets[i] & e_sets[j]) / len(e_union) if e_union else 0.0
                # High question overlap + divergent expected answer = classic look-alike trap
                if e_sim < 0.45:
                    pairs.append(
                        LookAlikePair(
                            id_a=str(golden_set[i]["id"]),
                            id_b=str(golden_set[j]["id"]),
                            question_a=str(golden_set[i]["question"]),
                            question_b=str(golden_set[j]["question"]),
                            similarity=round(q_sim, 3),
                            risk_note=(
                                f"Shared domain anchor ({', '.join(sorted(shared))}) with divergent ground truth; "
                                "add explicit disambiguation cues and route close retrieval hits to Tier 2."
                            ),
                        )
                    )
        pairs.sort(key=lambda p: p.similarity, reverse=True)
        return pairs[:8]

    @staticmethod
    def _build_sme_questions(
        *,
        glossary: list[str],
        lookalikes: list[LookAlikePair],
        uncovered: list[str],
        cat_counts: Counter[str],
    ) -> list[str]:
        questions: list[str] = [
            "What is the relative business cost of a silent hallucination vs. an unnecessary refusal or human handoff in this domain?",
            "Which policy numbers, SLAs, or compliance rules change frequently and must be fetched dynamically rather than frozen in prompts?",
        ]
        if lookalikes:
            top = lookalikes[0]
            questions.append(
                f"For look-alike intents like `{top.id_a}` vs `{top.id_b}`, what exact workflow or entity distinguishes them when users phrase requests loosely?"
            )
        if uncovered:
            questions.append(
                f"Which authoritative source of truth covers the {len(uncovered)} currently ungrounded queries (e.g., {', '.join(uncovered[:3])})?"
            )
        if glossary:
            sample = ", ".join(glossary[:4])
            questions.append(
                f"Confirm canonical definitions and aliases for domain-specific terms found in the data ({sample})."
            )
        if cat_counts.get("refuse", 0) < 10:
            questions.append(
                "What are the complete out-of-scope, legal, PII, and unauthorized-action boundaries where the agent must strictly refuse or escalate?"
            )
        return questions
