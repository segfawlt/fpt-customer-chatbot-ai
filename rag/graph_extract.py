"""Phase 2 Local GraphRAG: two-tier entity and relationship extraction.

Tier 1 runs deterministically without LLM calls (PolicyClause, Stakeholder,
Reference, Constraint, Entity). Tier 2 adds optional section-level LLM
enrichment cached by SHA-256 content hash with graceful warning fallback.
"""

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Callable, Literal, Optional

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from config import GRAPH_CACHE_DIR, get_llm

logger = logging.getLogger(__name__)

NodeType = Literal["PolicyClause", "Stakeholder", "Reference", "Constraint", "Entity"]


class GraphNode(BaseModel):
    """Typed knowledge-graph node aligned with roadmap policy-graph schema."""

    id: str
    label: str
    node_type: NodeType
    properties: dict = Field(default_factory=dict)


class GraphEdge(BaseModel):
    """Directed relationship connecting two GraphNode IDs within a chunk."""

    source: str
    target: str
    relation: str
    chunk_id: str
    properties: dict = Field(default_factory=dict)


class ChunkExtraction(BaseModel):
    """Extracted nodes and edges produced from one document chunk or section."""

    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


_PREFIX_RE = re.compile(r"^\[[^\]\n]+ > [^\]\n]+\]\s*")
_CODE_REF_RE = re.compile(r"\b([A-Z]{2,5}(?:-[A-Z0-9]{2,6}){1,2})\b")
_URL_REF_RE = re.compile(r"(https?://[^\s)\]>]+)")
_NUMERIC_CONSTRAINT_RE = re.compile(
    r"\b(\d[\d,]*(?:\.\d+)?\s*(?:calendar days?|working days?|days?|hours?|minutes?|months?|years?|characters?|VND|USD|%))",
    re.IGNORECASE,
)
_LEVEL_CONSTRAINT_RE = re.compile(r"\b(Level\s+\d+|Tier-\d+)\b", re.IGNORECASE)

_STAKEHOLDER_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Full-time Employee", (r"\bfull[- ]time employees?\b",)),
    ("Intern", (r"\binterns?\b",)),
    ("Probationary Staff", (r"\bprobationary staff\b", r"\bprobation(?:ary)? (?:period|employees?)\b")),
    ("Delivery Manager", (r"\bdelivery managers?\b",)),
    ("IT Helpdesk", (r"\bit helpdesk\b", r"\bsupport staff\b")),
    ("Finance", (r"\bfinance approval\b", r"\bfinance\b")),
    ("Customer", (r"\bcustomers?\b",)),
    ("Partner", (r"\bpartners?\b",)),
)

_ENTITY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("FPT Software", (r"\bfpt software\b",)),
    ("FPT Japan", (r"\bfpt japan\b",)),
    ("FPT Corporation", (r"\bfpt corporation\b",)),
    ("GlobalProtect VPN", (r"\bglobalprotect(?:\s+vpn)?\b",)),
    ("FHR Portal", (r"\bfhr portal\b",)),
    ("Finance Portal", (r"\bfinance portal\b",)),
    ("Offshore Development Center (ODC)", (r"\boffshore development center\b", r"\bodc\b")),
    ("MFA", (r"\bmfa\b", r"\bmulti-factor authentication\b")),
    ("SSO", (r"\bsso\b",)),
)


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "item"


def make_node_id(node_type: NodeType, label: str) -> str:
    """Build a canonical deterministic node ID for deduplicated merging."""
    prefix_map = {
        "PolicyClause": "clause",
        "Stakeholder": "stakeholder",
        "Reference": "ref",
        "Constraint": "constraint",
        "Entity": "entity",
    }
    return f"{prefix_map[node_type]}::{_slugify(label)}"


def _strip_scope_prefix(text: str) -> str:
    return _PREFIX_RE.sub("", text.strip(), count=1)


def _match_canonical(text: str, specs: tuple[tuple[str, tuple[str, ...]], ...]) -> list[str]:
    found: list[str] = []
    for label, patterns in specs:
        if any(re.search(pat, text, flags=re.IGNORECASE) for pat in patterns):
            found.append(label)
    return found


def extract_chunk_deterministic(chunk: Document) -> ChunkExtraction:
    """Tier 1 zero-LLM extractor mapping chunks into typed policy graph elements."""
    meta = chunk.metadata or {}
    source = str(meta.get("source", "unknown"))
    section = str(meta.get("section", "General"))
    chunk_id = str(meta.get("chunk_id") or f"{source}:0")
    body = _strip_scope_prefix(chunk.page_content)

    nodes: dict[str, GraphNode] = {}
    edges: list[GraphEdge] = []

    def add_node(node: GraphNode) -> GraphNode:
        nodes.setdefault(node.id, node)
        return nodes[node.id]

    def add_edge(src: GraphNode, rel: str, dst: GraphNode) -> None:
        edges.append(GraphEdge(source=src.id, target=dst.id, relation=rel, chunk_id=chunk_id))

    clause_id = make_node_id("PolicyClause", f"{source} {section}")
    clause_node = add_node(
        GraphNode(
            id=clause_id,
            label=f"{source} > {section}",
            node_type="PolicyClause",
            properties={"source": source, "section": section},
        )
    )

    ref_labels: list[str] = []
    for code in _CODE_REF_RE.findall(body):
        if code not in ref_labels:
            ref_labels.append(code)
    for url in _URL_REF_RE.findall(body):
        cleaned = url.rstrip(".,;:")
        if cleaned not in ref_labels:
            ref_labels.append(cleaned)

    ref_nodes = [
        add_node(GraphNode(id=make_node_id("Reference", label), label=label, node_type="Reference"))
        for label in ref_labels
    ]
    for rnode in ref_nodes:
        add_edge(clause_node, "REFERENCES", rnode)

    stakeholder_nodes = [
        add_node(
            GraphNode(id=make_node_id("Stakeholder", label), label=label, node_type="Stakeholder")
        )
        for label in _match_canonical(body, _STAKEHOLDER_PATTERNS)
    ]
    for snode in stakeholder_nodes:
        add_edge(clause_node, "AFFECTS", snode)

    entity_nodes = [
        add_node(GraphNode(id=make_node_id("Entity", label), label=label, node_type="Entity"))
        for label in _match_canonical(body, _ENTITY_PATTERNS)
    ]
    for enode in entity_nodes:
        add_edge(clause_node, "MENTIONS", enode)

    raw_constraints: list[str] = []
    for val in _NUMERIC_CONSTRAINT_RE.findall(body):
        norm = " ".join(val.split())
        if norm not in raw_constraints:
            raw_constraints.append(norm)
    for val in _LEVEL_CONSTRAINT_RE.findall(body):
        norm = " ".join(val.split())
        if norm not in raw_constraints:
            raw_constraints.append(norm)

    constraint_nodes = [
        add_node(
            GraphNode(id=make_node_id("Constraint", label), label=label, node_type="Constraint")
        )
        for label in raw_constraints
    ]
    for cnode in constraint_nodes:
        add_edge(clause_node, "HAS_CONSTRAINT", cnode)

    # Link co-occurring stakeholders/entities with references and constraints for 1-2 hop traversal.
    for snode in stakeholder_nodes:
        for rnode in ref_nodes:
            add_edge(snode, "USES_OR_SUBJECT_TO", rnode)
        for cnode in constraint_nodes:
            add_edge(snode, "BOUND_BY", cnode)
    for enode in entity_nodes:
        for rnode in ref_nodes:
            add_edge(enode, "RELATED_TO", rnode)

    return ChunkExtraction(nodes=list(nodes.values()), edges=edges)


_LLM_SECTION_PROMPT = """Extract concise factual knowledge-graph triples from this enterprise document section.
Return ONLY valid JSON of the form:
{{"triples": [{{"subject": "...", "subject_type": "Stakeholder|Entity|Reference|Constraint", "relation": "UPPER_SNAKE_CASE", "object": "...", "object_type": "Stakeholder|Entity|Reference|Constraint"}}]}}

Rules:
- Extract at most 6 high-signal triples.
- Never invent names, numbers, or rules absent from the text.
- If nothing useful can be extracted, return {{"triples": []}}.

Section: {source} > {section}
Text:
{text}"""

_VALID_NODE_TYPES: set[str] = {"PolicyClause", "Stakeholder", "Reference", "Constraint", "Entity"}


def _parse_llm_triples(raw: str) -> list[dict]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    payload = json.loads(cleaned)
    triples = payload.get("triples", []) if isinstance(payload, dict) else []
    return [t for t in triples if isinstance(t, dict)]


def _triples_to_extraction(triples: list[dict], chunk_id: str) -> ChunkExtraction:
    nodes: dict[str, GraphNode] = {}
    edges: list[GraphEdge] = []
    for item in triples:
        subj = str(item.get("subject", "")).strip()
        obj = str(item.get("object", "")).strip()
        rel = re.sub(r"[^A-Z0-9_]+", "_", str(item.get("relation", "RELATED_TO")).upper()).strip("_")
        stype = str(item.get("subject_type", "Entity")).strip()
        otype = str(item.get("object_type", "Entity")).strip()
        if not subj or not obj or not rel:
            continue
        src_type: NodeType = stype if stype in _VALID_NODE_TYPES else "Entity"  # type: ignore[assignment]
        dst_type: NodeType = otype if otype in _VALID_NODE_TYPES else "Entity"  # type: ignore[assignment]
        src_node = GraphNode(id=make_node_id(src_type, subj), label=subj, node_type=src_type)
        dst_node = GraphNode(id=make_node_id(dst_type, obj), label=obj, node_type=dst_type)
        nodes.setdefault(src_node.id, src_node)
        nodes.setdefault(dst_node.id, dst_node)
        edges.append(
            GraphEdge(source=src_node.id, target=dst_node.id, relation=rel, chunk_id=chunk_id)
        )
    return ChunkExtraction(nodes=list(nodes.values()), edges=edges)


def extract_section_llm_enrichment(
    source: str,
    section: str,
    text: str,
    chunk_id: str,
    cache_dir: Path = GRAPH_CACHE_DIR,
    llm_fn: Optional[Callable[[str], str]] = None,
) -> ChunkExtraction:
    """Tier 2 optional section-level LLM relationship extractor with SHA-256 disk cache."""
    if not text or not text.strip():
        return ChunkExtraction()

    digest = hashlib.sha256(f"{source}::{section}::{text}".encode("utf-8")).hexdigest()
    cache_path = Path(cache_dir) / f"{digest}.json"

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            triples = cached.get("triples", []) if isinstance(cached, dict) else []
            return _triples_to_extraction(triples, chunk_id=chunk_id)
        except Exception as exc:  # noqa: BLE001 - fall through to recompute cleanly
            logger.warning("Corrupt graph cache %s (%s); recomputing", cache_path.name, exc)

    prompt = _LLM_SECTION_PROMPT.format(source=source, section=section, text=text[:2500])
    try:
        if llm_fn is not None:
            raw = llm_fn(prompt)
        else:
            # Omit max_tokens so mandatory reasoning models do not truncate JSON output.
            reply = get_llm(temperature=0.1).invoke(prompt)
            raw = str(getattr(reply, "content", reply) or "")
        triples = _parse_llm_triples(raw)
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"source": source, "section": section, "triples": triples}, indent=2),
            encoding="utf-8",
        )
        return _triples_to_extraction(triples, chunk_id=chunk_id)
    except Exception as exc:  # noqa: BLE001 - deterministic Tier 1 still covers the graph
        logger.warning(
            "Graph LLM enrichment failed for %s > %s (%s: %s); keeping deterministic graph only",
            source,
            section,
            type(exc).__name__,
            exc,
        )
        return ChunkExtraction()
