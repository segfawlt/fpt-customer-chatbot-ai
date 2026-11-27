"""Phase 2 Local GraphRAG: NetworkX knowledge graph store and 1-2 hop traversal."""

import json
import re
from pathlib import Path
from typing import Optional

import networkx as nx
from langchain_core.documents import Document
from pydantic import BaseModel, Field

from config import GRAPH_CACHE_DIR, GRAPH_PATH
from rag.graph_extract import (
    ChunkExtraction,
    extract_chunk_deterministic,
    extract_section_llm_enrichment,
)

# Generic words must never match alone as seeds, otherwise OOS queries leak graph hits.
_GENERIC_TERMS = {
    "policy",
    "policies",
    "document",
    "documents",
    "rule",
    "rules",
    "fpt",
    "company",
    "system",
    "systems",
    "employee",
    "employees",
    "staff",
    "general",
    "info",
    "information",
    "work",
    "time",
    "report",
    "case",
    "study",
}

_CLAUSE_STOPWORDS = _GENERIC_TERMS | {
    "what",
    "which",
    "who",
    "when",
    "where",
    "why",
    "how",
    "does",
    "do",
    "did",
    "is",
    "are",
    "was",
    "were",
    "can",
    "could",
    "should",
    "would",
    "will",
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "these",
    "those",
    "into",
    "about",
    "there",
    "their",
    "they",
    "have",
    "has",
    "had",
    "not",
    "all",
    "any",
    "apply",
    "forms",
    "form",
}

_ENTITY_QUERY_ALIASES: dict[str, tuple[str, ...]] = {
    "intern": ("intern", "interns"),
    "probationary staff": ("probationary", "probation"),
    "full-time employee": ("full-time", "full time"),
    "delivery manager": ("delivery manager", "delivery managers"),
    "it helpdesk": ("helpdesk", "it helpdesk"),
    "finance": ("finance",),
    "customer": ("customer", "customers"),
    "partner": ("partner", "partners"),
    "fpt software": ("fpt software",),
    "fpt japan": ("fpt japan",),
    "fpt corporation": ("fpt corporation",),
    "globalprotect vpn": ("globalprotect",),
    "fhr portal": ("fhr portal",),
    "finance portal": ("finance portal",),
    "offshore development center (odc)": ("offshore development center", "odc"),
    "mfa": ("mfa", "multi-factor authentication", "two-factor"),
    "sso": ("sso", "single sign-on"),
}

_WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_HUB_DEGREE_CAP = 25


def _query_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for tok in _WORD_RE.findall(text.lower()):
        tokens.add(tok)
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tokens.add(tok[:-1])
        if "-" in tok:
            for part in tok.split("-"):
                if part:
                    tokens.add(part)
    return tokens


def _phrase_in_query(query_lower: str, phrase: str) -> bool:
    return bool(re.search(rf"\b{re.escape(phrase.lower())}\b", query_lower))


class GraphQueryResult(BaseModel):
    """Result returned by KnowledgeGraphStore.query_graph()."""

    chunk_ids: list[str] = Field(default_factory=list)
    matched_entities: list[str] = Field(default_factory=list)
    triples: list[str] = Field(default_factory=list)


class KnowledgeGraphStore:
    """In-memory NetworkX MultiDiGraph persisted locally to storage/graph.json."""

    def __init__(self, graph: Optional[nx.MultiDiGraph] = None) -> None:
        self.graph: nx.MultiDiGraph = graph if graph is not None else nx.MultiDiGraph()

    def add_extraction(
        self,
        chunk_id: str,
        source: str,
        section: str,
        extraction: ChunkExtraction,
    ) -> None:
        for node in extraction.nodes:
            if self.graph.has_node(node.id):
                existing_chunks = set(self.graph.nodes[node.id].get("chunk_ids", set()))
                existing_chunks.add(chunk_id)
                self.graph.nodes[node.id]["chunk_ids"] = existing_chunks
            else:
                self.graph.add_node(
                    node.id,
                    label=node.label,
                    node_type=node.node_type,
                    source=source,
                    section=section,
                    chunk_ids={chunk_id},
                    properties=dict(node.properties),
                )

        for edge in extraction.edges:
            if not (self.graph.has_node(edge.source) and self.graph.has_node(edge.target)):
                continue
            existing_key = None
            for key, data in (self.graph.get_edge_data(edge.source, edge.target) or {}).items():
                if data.get("relation") == edge.relation:
                    existing_key = key
                    break
            if existing_key is not None:
                cids = set(self.graph[edge.source][edge.target][existing_key].get("chunk_ids", set()))
                cids.add(edge.chunk_id or chunk_id)
                self.graph[edge.source][edge.target][existing_key]["chunk_ids"] = cids
            else:
                self.graph.add_edge(
                    edge.source,
                    edge.target,
                    relation=edge.relation,
                    chunk_ids={edge.chunk_id or chunk_id},
                    properties=dict(edge.properties),
                )

    @classmethod
    def build_from_chunks(
        cls,
        chunks: list[Document],
        use_llm: bool = False,
        cache_dir: Path = GRAPH_CACHE_DIR,
        llm_fn=None,
    ) -> "KnowledgeGraphStore":
        """Build a KnowledgeGraphStore across all ingested chunks."""
        store = cls()
        seen_sections: set[tuple[str, str]] = set()
        for idx, chunk in enumerate(chunks):
            meta = chunk.metadata or {}
            source = str(meta.get("source", "unknown"))
            section = str(meta.get("section", "General"))
            chunk_id = str(meta.get("chunk_id") or f"{source}:{idx}")
            store.add_extraction(
                chunk_id=chunk_id,
                source=source,
                section=section,
                extraction=extract_chunk_deterministic(chunk),
            )
            if use_llm and (source, section) not in seen_sections:
                seen_sections.add((source, section))
                extra = extract_section_llm_enrichment(
                    source=source,
                    section=section,
                    text=chunk.page_content,
                    chunk_id=chunk_id,
                    cache_dir=cache_dir,
                    llm_fn=llm_fn,
                )
                if extra.nodes or extra.edges:
                    store.add_extraction(
                        chunk_id=chunk_id,
                        source=source,
                        section=section,
                        extraction=extra,
                    )
        return store

    def save(self, path: Path = GRAPH_PATH) -> None:
        """Persist the knowledge graph deterministically to JSON."""
        nodes = []
        for nid, data in sorted(self.graph.nodes(data=True), key=lambda item: item[0]):
            nodes.append(
                {
                    "id": nid,
                    "label": data.get("label", nid),
                    "node_type": data.get("node_type", "Entity"),
                    "source": data.get("source", ""),
                    "section": data.get("section", ""),
                    "chunk_ids": sorted(data.get("chunk_ids", ())),
                    "properties": data.get("properties", {}),
                }
            )
        edges = []
        for u, v, data in sorted(
            self.graph.edges(data=True),
            key=lambda item: (item[0], item[1], item[2].get("relation", "")),
        ):
            edges.append(
                {
                    "source": u,
                    "target": v,
                    "relation": data.get("relation", "RELATED_TO"),
                    "chunk_ids": sorted(data.get("chunk_ids", ())),
                    "properties": data.get("properties", {}),
                }
            )
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"version": 1, "nodes": nodes, "edges": edges}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path = GRAPH_PATH) -> "KnowledgeGraphStore":
        """Load a persisted JSON knowledge graph from disk."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls()
        for node in payload.get("nodes", []):
            store.graph.add_node(
                node["id"],
                label=node.get("label", node["id"]),
                node_type=node.get("node_type", "Entity"),
                source=node.get("source", ""),
                section=node.get("section", ""),
                chunk_ids=set(node.get("chunk_ids", ())),
                properties=dict(node.get("properties", {})),
            )
        for edge in payload.get("edges", []):
            if store.graph.has_node(edge["source"]) and store.graph.has_node(edge["target"]):
                store.graph.add_edge(
                    edge["source"],
                    edge["target"],
                    relation=edge.get("relation", "RELATED_TO"),
                    chunk_ids=set(edge.get("chunk_ids", ())),
                    properties=dict(edge.get("properties", {})),
                )
        return store

    def stats(self) -> dict:
        """Return node, edge, and per-type node counts."""
        type_counts: dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            ntype = str(data.get("node_type", "Entity"))
            type_counts[ntype] = type_counts.get(ntype, 0) + 1
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "node_types": dict(sorted(type_counts.items())),
        }

    def _match_seed_nodes(self, query: str) -> list[tuple[str, float]]:
        q_lower = query.lower()
        q_tokens = _query_tokens(query) - _CLAUSE_STOPWORDS
        if not q_tokens:
            return []

        seeds: list[tuple[str, float]] = []
        for nid, data in self.graph.nodes(data=True):
            label = str(data.get("label", ""))
            ntype = str(data.get("node_type", "Entity"))
            label_lower = label.lower()

            if ntype == "Reference":
                if _phrase_in_query(q_lower, label_lower) or label_lower in q_tokens:
                    seeds.append((nid, 3.0))
                continue

            if ntype in ("Stakeholder", "Entity"):
                if label_lower in _GENERIC_TERMS:
                    continue
                aliases = _ENTITY_QUERY_ALIASES.get(label_lower, (label_lower,))
                if any(
                    alias not in _GENERIC_TERMS and _phrase_in_query(q_lower, alias)
                    for alias in aliases
                ):
                    seeds.append((nid, 2.0))
                continue

            if ntype == "PolicyClause":
                sec_text = str(data.get("properties", {}).get("section") or label)
                sec_tokens = _query_tokens(sec_text) - _CLAUSE_STOPWORDS
                sec_tokens = {t for t in sec_tokens if len(t) >= 3}
                overlap = sec_tokens & q_tokens
                if overlap:
                    seeds.append((nid, float(len(overlap))))

        seeds.sort(key=lambda pair: (-pair[1], pair[0]))
        return seeds[:6]

    def _edge_label(self, u: str, v: str, rel: str) -> str:
        src_label = self.graph.nodes[u].get("label", u)
        dst_label = self.graph.nodes[v].get("label", v)
        return f"{src_label} --[{rel}]--> {dst_label}"

    def query_graph(
        self,
        query: str,
        source: Optional[str] = None,
        max_hops: int = 2,
        max_chunks: int = 8,
    ) -> GraphQueryResult:
        """Traverse 1-2 hops from matched query seeds to collect relevant chunk_ids and triples."""
        if not query or not query.strip() or self.graph.number_of_nodes() == 0:
            return GraphQueryResult()

        seeds = self._match_seed_nodes(query)
        if not seeds:
            return GraphQueryResult()

        chunk_scores: dict[str, float] = {}
        triples: list[str] = []
        seen_triples: set[str] = set()
        matched_entities: list[str] = []

        def bump_chunks(cids: set[str], weight: float) -> None:
            for cid in cids:
                if source is not None and not cid.startswith(f"{source}:"):
                    continue
                chunk_scores[cid] = chunk_scores.get(cid, 0.0) + weight

        def add_triple(line: str) -> None:
            if line not in seen_triples and len(triples) < 12:
                seen_triples.add(line)
                triples.append(line)

        for seed_id, seed_weight in seeds:
            matched_entities.append(str(self.graph.nodes[seed_id].get("label", seed_id)))
            bump_chunks(set(self.graph.nodes[seed_id].get("chunk_ids", ())), seed_weight * 0.8)

            hop1_neighbors: list[str] = []
            for u, v, data in self.graph.out_edges(seed_id, data=True):
                bump_chunks(set(data.get("chunk_ids", ())), seed_weight)
                add_triple(self._edge_label(u, v, str(data.get("relation", "RELATED_TO"))))
                hop1_neighbors.append(v)
            for u, v, data in self.graph.in_edges(seed_id, data=True):
                bump_chunks(set(data.get("chunk_ids", ())), seed_weight)
                add_triple(self._edge_label(u, v, str(data.get("relation", "RELATED_TO"))))
                hop1_neighbors.append(u)

            if max_hops >= 2:
                for mid in hop1_neighbors:
                    if self.graph.degree(mid) > _HUB_DEGREE_CAP:
                        continue
                    for u, v, data in self.graph.out_edges(mid, data=True):
                        bump_chunks(set(data.get("chunk_ids", ())), seed_weight * 0.5)
                        add_triple(self._edge_label(u, v, str(data.get("relation", "RELATED_TO"))))
                    for u, v, data in self.graph.in_edges(mid, data=True):
                        bump_chunks(set(data.get("chunk_ids", ())), seed_weight * 0.5)
                        add_triple(self._edge_label(u, v, str(data.get("relation", "RELATED_TO"))))

        ranked_cids = [
            cid
            for cid, _ in sorted(chunk_scores.items(), key=lambda pair: (-pair[1], pair[0]))[:max_chunks]
        ]
        return GraphQueryResult(
            chunk_ids=ranked_cids,
            matched_entities=matched_entities,
            triples=triples,
        )

    def relations_for_chunks(self, chunk_ids: list[str], limit: int = 6) -> list[str]:
        """Return deduplicated knowledge-graph triple lines grounded in the given chunk IDs."""
        target = set(chunk_ids)
        if not target or self.graph.number_of_edges() == 0:
            return []
        lines: list[str] = []
        seen: set[str] = set()
        for u, v, data in sorted(
            self.graph.edges(data=True),
            key=lambda item: (item[0], item[1], item[2].get("relation", "")),
        ):
            edge_cids = set(data.get("chunk_ids", ()))
            if not (edge_cids & target):
                continue
            line = self._edge_label(u, v, str(data.get("relation", "RELATED_TO")))
            if line not in seen:
                seen.add(line)
                lines.append(line)
                if len(lines) >= limit:
                    break
        return lines
