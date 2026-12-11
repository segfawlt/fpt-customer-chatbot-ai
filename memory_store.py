"""Cross-thread user memory store backed by PostgreSQL (SQLAlchemy 2).

Improvements over the basic roadmap pattern:
  - Strict `user_id` isolation across every query, recall, and delete.
  - Namespaced entries (`profile`, `preference`, `episode`).
  - Update-or-replace conflict resolution (cosine >= 0.85 or shared slot prefix)
    instead of blind duplicate appends.
  - Exponential freshness decay + TTL expiration pruning.
  - Input + secret/PII/prompt-leak scrubbing before persistence (extracts ONLY from
    user messages, never from untrusted web-search or tool outputs).
"""

import hashlib
import json
import logging
import math
import re
import threading
import time
import uuid
from typing import Any, Optional

import numpy as np
from sqlalchemy import delete, select

import config
from db import UserMemoryRow, get_session
from rag.guardrails import check_input_guardrail, check_output_guardrail

logger = logging.getLogger(__name__)

VALID_NAMESPACES: tuple[str, ...] = ("profile", "preference", "episode")

_SLOT_PREFIXES = (
    "user prefers ",
    "user's role is ",
    "user works in ",
    "user's name is ",
    "user requests replies in ",
)

_REMEMBER_RE = re.compile(r"\b(?:please\s+)?remember(?:\s+that)?\s+([^.!?\n]{4,180})", re.I)
_PREFER_RE = re.compile(r"\b(?:i\s+prefer|please\s+always\s+use|always\s+reply\s+in|keep\s+answers)\s+([^.!?\n]{3,140})", re.I)
_NAME_RE = re.compile(r"\bmy\s+name\s+is\s+([A-Za-z][A-Za-z\s'-]{1,50})", re.I)
_ROLE_RE = re.compile(r"\bi(?:'m|\s+am)\s+(?:a|an)\s+([A-Za-z0-9][A-Za-z0-9\s/-]{2,60})", re.I)
_WORK_RE = re.compile(r"\bi\s+work\s+(?:in|at|on)\s+([A-Za-z0-9][A-Za-z0-9\s&.'-]{2,80})", re.I)


def _hash_embed(text: str, dim: int = 64) -> list[float]:
    """Deterministic unit-norm bag-of-tokens embedding for offline/keyless runs."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9_]+", (text or "").lower())
    for tok in tokens:
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16) % dim
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec.tolist()


def _slot_key(content: str) -> str:
    low = " ".join((content or "").lower().split())
    for prefix in _SLOT_PREFIXES:
        if low.startswith(prefix):
            return prefix
    return ""


class CrossThreadMemoryStore:
    """Persistent, user-isolated semantic + episodic memory manager."""

    def __init__(
        self,
        embeddings=None,
        dedupe_threshold: Optional[float] = None,
        ttl_days: Optional[int] = None,
        decay_half_life_days: Optional[float] = None,
    ) -> None:
        self._embeddings = embeddings
        self._cached_embedder = None
        self.dedupe_threshold = float(
            config.MEMORY_DEDUPE_THRESHOLD if dedupe_threshold is None else dedupe_threshold
        )
        self.ttl_days = int(config.MEMORY_TTL_DAYS if ttl_days is None else ttl_days)
        self.decay_half_life_days = float(
            config.MEMORY_DECAY_HALF_LIFE_DAYS
            if decay_half_life_days is None
            else decay_half_life_days
        )

    def _embed(self, text: str) -> list[float]:
        emb = self._embeddings
        if emb is None and not config.FAKE_LLM and config.has_api_key():
            if self._cached_embedder is None:
                self._cached_embedder = config.get_embeddings()
            emb = self._cached_embedder
        if emb is not None:
            try:
                vec = np.asarray(emb.embed_query(text), dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 0.0:
                    return (vec / norm).tolist()
            except Exception as exc:  # noqa: BLE001 - degrade gracefully to hash embedding
                logger.warning("Memory embedding failed (%s); falling back to hash vector", exc)
        return _hash_embed(text)

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        va = np.asarray(a, dtype=np.float32)
        vb = np.asarray(b, dtype=np.float32)
        if va.shape != vb.shape or va.size == 0:
            return 0.0
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na <= 0.0 or nb <= 0.0:
            return 0.0
        return float(np.dot(va / na, vb / nb))

    def save_memory(
        self,
        user_id: str,
        content: str,
        namespace: str = "preference",
        ttl_days: Optional[int] = None,
        now: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Validate, deduplicate/replace conflicts, and persist a user memory."""
        uid = (user_id or "").strip()
        ns = (namespace or "preference").strip().lower()
        cleaned = " ".join((content or "").split())
        if not uid or not cleaned or ns not in VALID_NAMESPACES:
            return None

        in_guard = check_input_guardrail(cleaned, max_chars=500)
        if not in_guard.allowed:
            logger.warning("Rejected unsafe memory write (%s) for user=%s", in_guard.reason, uid)
            return None

        out_guard = check_output_guardrail(cleaned)
        if out_guard.modified:
            logger.warning("Rejected memory containing secret/PII/leak (%s) for user=%s", out_guard.flags, uid)
            return None

        ts = time.time() if now is None else float(now)
        ttl_s = max(1, int(self.ttl_days if ttl_days is None else ttl_days)) * 86400.0
        expires_at = ts + ttl_s
        vec = self._embed(cleaned)
        vec_json = json.dumps(vec)
        new_slot = _slot_key(cleaned)

        with get_session() as db:
            db.execute(
                delete(UserMemoryRow).where(
                    UserMemoryRow.user_id == uid,
                    UserMemoryRow.expires_at < ts,
                )
            )
            existing_rows = db.scalars(
                select(UserMemoryRow).where(
                    UserMemoryRow.user_id == uid,
                    UserMemoryRow.namespace == ns,
                )
            ).all()

            match_row: Optional[UserMemoryRow] = None
            best_sim = -1.0
            norm_new = cleaned.lower()
            for row in existing_rows:
                if row.content.strip().lower() == norm_new:
                    match_row = row
                    break
                if new_slot and _slot_key(row.content) == new_slot:
                    match_row = row
                    break
                if row.embedding_json:
                    try:
                        sim = self._cosine(vec, json.loads(row.embedding_json))
                        if sim >= self.dedupe_threshold and sim > best_sim:
                            best_sim = sim
                            match_row = row
                    except (ValueError, TypeError):
                        continue

            if match_row is not None:
                match_row.content = cleaned
                match_row.embedding_json = vec_json
                match_row.last_accessed_at = ts
                match_row.expires_at = expires_at
                db.commit()
                return match_row.to_dict()

            row = UserMemoryRow(
                id=uuid.uuid4().hex[:12],
                user_id=uid,
                namespace=ns,
                content=cleaned,
                embedding_json=vec_json,
                created_at=ts,
                last_accessed_at=ts,
                expires_at=expires_at,
            )
            db.add(row)
            db.commit()
            return row.to_dict()

    def recall_memories(
        self,
        user_id: str,
        query: str,
        top_k: int = 3,
        now: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k active memories for user_id ranked by similarity * recency decay."""
        uid = (user_id or "").strip()
        if not uid or top_k <= 0 or not config.MEMORY_ENABLED:
            return []

        ts = time.time() if now is None else float(now)
        q_vec = self._embed(query or "user context")

        with get_session() as db:
            db.execute(
                delete(UserMemoryRow).where(
                    UserMemoryRow.user_id == uid,
                    UserMemoryRow.expires_at < ts,
                )
            )
            rows = db.scalars(
                select(UserMemoryRow).where(
                    UserMemoryRow.user_id == uid,
                    UserMemoryRow.expires_at >= ts,
                )
            ).all()
            if not rows:
                db.commit()
                return []

            scored: list[tuple[float, UserMemoryRow]] = []
            for row in rows:
                sim = 0.25
                if row.embedding_json:
                    try:
                        sim = max(0.0, self._cosine(q_vec, json.loads(row.embedding_json)))
                    except (ValueError, TypeError):
                        sim = 0.0
                # Baseline floor ensures high-priority preferences still surface with fresh decay.
                relevance = 0.15 + 0.85 * sim
                age_days = max(0.0, (ts - row.last_accessed_at) / 86400.0)
                decay = math.exp(-age_days / max(1.0, self.decay_half_life_days))
                scored.append((round(relevance * decay, 4), row))

            scored.sort(key=lambda pair: (pair[0], pair[1].last_accessed_at), reverse=True)
            top = scored[:top_k]
            out: list[dict[str, Any]] = []
            for score, row in top:
                row.last_accessed_at = ts
                item = row.to_dict()
                item["score"] = score
                out.append(item)
            db.commit()
            return out

    def list_memories(self, user_id: str, now: Optional[float] = None) -> list[dict[str, Any]]:
        """List all non-expired memories for one user ordered by recency."""
        uid = (user_id or "").strip()
        if not uid:
            return []
        ts = time.time() if now is None else float(now)
        with get_session() as db:
            db.execute(
                delete(UserMemoryRow).where(
                    UserMemoryRow.user_id == uid,
                    UserMemoryRow.expires_at < ts,
                )
            )
            rows = db.scalars(
                select(UserMemoryRow)
                .where(UserMemoryRow.user_id == uid, UserMemoryRow.expires_at >= ts)
                .order_by(UserMemoryRow.last_accessed_at.desc())
            ).all()
            db.commit()
            return [r.to_dict() for r in rows]

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        """Delete a single memory row only if it belongs to user_id."""
        uid = (user_id or "").strip()
        mid = (memory_id or "").strip()
        if not uid or not mid:
            return False
        with get_session() as db:
            res = db.execute(
                delete(UserMemoryRow).where(
                    UserMemoryRow.user_id == uid,
                    UserMemoryRow.id == mid,
                )
            )
            db.commit()
            return bool(res.rowcount and res.rowcount > 0)

    def forget_user_memories(self, user_id: str) -> int:
        """GDPR wipe: delete all cross-thread memories belonging to user_id."""
        uid = (user_id or "").strip()
        if not uid:
            return 0
        with get_session() as db:
            res = db.execute(delete(UserMemoryRow).where(UserMemoryRow.user_id == uid))
            db.commit()
            return int(res.rowcount or 0)

    def extract_and_save_from_turn(self, user_id: str, user_message: str) -> list[dict[str, Any]]:
        """Extract durable profile/preference facts strictly from user_message."""
        if not config.MEMORY_ENABLED or not (user_id or "").strip():
            return []
        text = (user_message or "").strip()
        if not text:
            return []

        candidates: list[tuple[str, str]] = []
        for m in _REMEMBER_RE.finditer(text):
            candidates.append(("preference", m.group(1).strip()))
        for m in _PREFER_RE.finditer(text):
            raw = m.group(0).lower()
            prefix = "User requests replies in " if "reply in" in raw else "User prefers "
            candidates.append(("preference", f"{prefix}{m.group(1).strip()}"))
        for m in _NAME_RE.finditer(text):
            candidates.append(("profile", f"User's name is {m.group(1).strip()}"))
        for m in _ROLE_RE.finditer(text):
            candidates.append(("profile", f"User's role is {m.group(1).strip()}"))
        for m in _WORK_RE.finditer(text):
            candidates.append(("profile", f"User works in {m.group(1).strip()}"))

        saved: list[dict[str, Any]] = []
        for ns, fact in candidates:
            item = self.save_memory(user_id, fact, namespace=ns)
            if item is not None:
                saved.append(item)
        return saved


def format_memories_for_prompt(memories: list[dict[str, Any]]) -> str:
    """Format recalled memories as a compact system prompt addendum."""
    if not memories:
        return ""
    lines = ["[Remembered user context]"]
    for item in memories:
        lines.append(f"- [{item.get('namespace', 'preference')}] {item.get('content', '')}")
    return "\n".join(lines)


_STORE_SINGLETON: Optional[CrossThreadMemoryStore] = None
_STORE_LOCK = threading.Lock()


def get_memory_store() -> CrossThreadMemoryStore:
    """Return the process-wide CrossThreadMemoryStore singleton."""
    global _STORE_SINGLETON
    with _STORE_LOCK:
        if _STORE_SINGLETON is None:
            _STORE_SINGLETON = CrossThreadMemoryStore()
        return _STORE_SINGLETON


def set_memory_store(store: Optional[CrossThreadMemoryStore]) -> None:
    global _STORE_SINGLETON
    with _STORE_LOCK:
        _STORE_SINGLETON = store


def reset_memory_store() -> None:
    set_memory_store(None)
