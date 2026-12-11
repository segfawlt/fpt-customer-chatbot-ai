"""Lane-scoped semantic response cache for FAQ Policy and IT Support replies.

Stores normalized embedding vectors alongside answers, timestamps, and an optional
corpus fingerprint in a single atomic JSON file (`storage/response_cache.json`).
Cosine similarity runs via NumPy dot products with zero extra PyTorch overhead.
"""

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

import config

logger = logging.getLogger(__name__)

_MIN_QUERY_CHARS = 6
_NON_CACHEABLE_MARKERS = (
    "tool error",
    "could not generate an answer",
    "live web search is unavailable",
    "no relevant fpt policy",
    "not covered in the available fpt policy",
    "not mentioned in the available",
    "don't have information",
    "do not have information",
    "no relevant web troubleshooting",
    "cannot verify",
    "blocked by guardrail",
    "need_user_info",
    "queued_for_approval",
    "queued for human approval",
    "worker tool budget reached",
    "worker finished without producing a final summary",
    "completed with no details",
)


def compute_corpus_fingerprint(data_dir: Path = config.DATA_DIR) -> str:
    """Deterministic SHA-256 over sorted (rel_path, size, mtime_ns) in data_dir."""
    root = Path(data_dir)
    if not root.exists() or not root.is_dir():
        return ""
    h = hashlib.sha256()
    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and not p.name.startswith(".")),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    if not files:
        return ""
    for path in files:
        stat = path.stat()
        rel = path.relative_to(root).as_posix()
        h.update(f"{rel}:{stat.st_size}:{stat.st_mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()


def _is_cacheable_answer(answer: str) -> bool:
    cleaned = (answer or "").strip()
    if len(cleaned) < 10:
        return False
    lowered = cleaned.lower()
    return not any(marker in lowered for marker in _NON_CACHEABLE_MARKERS)


class SemanticResponseCache:
    """Thread-safe cosine-similarity response cache backed by atomic JSON persistence."""

    def __init__(
        self,
        cache_path: Optional[Path] = None,
        threshold: Optional[float] = None,
        ttl_seconds: Optional[int] = None,
        embeddings=None,
        enabled: Optional[bool] = None,
    ) -> None:
        self.cache_path = Path(cache_path) if cache_path is not None else Path(config.RESPONSE_CACHE_PATH)
        self.threshold = float(config.RESPONSE_CACHE_THRESHOLD if threshold is None else threshold)
        self.ttl_seconds = int(config.RESPONSE_CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds)
        self._embeddings = embeddings
        self._cached_embedder = None
        self._enabled_override = enabled
        self._lock = threading.RLock()
        self._entries: list[dict[str, Any]] = []
        self._disk_sig: Optional[tuple[int, int]] = None
        self._hits = 0
        self._misses = 0
        self._load_from_disk()

    @property
    def enabled(self) -> bool:
        if self._enabled_override is not None:
            return bool(self._enabled_override)
        return bool(config.RESPONSE_CACHE_ENABLED)

    def _get_embeddings(self):
        if self._embeddings is not None:
            return self._embeddings
        if config.FAKE_LLM or not config.has_api_key():
            return None
        if self._cached_embedder is None:
            self._cached_embedder = config.get_embeddings()
        return self._cached_embedder

    def _embed_query(self, query: str) -> Optional[list[float]]:
        emb = self._get_embeddings()
        if emb is None:
            return None
        try:
            vec = emb.embed_query(query)
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm <= 0.0:
                return None
            return (arr / norm).tolist()
        except Exception as exc:  # noqa: BLE001 - fail-open on transient embedding errors
            logger.warning("Response cache embedding failed (fail-open): %s: %s", type(exc).__name__, exc)
            return None

    def _load_from_disk(self) -> None:
        if not self.cache_path.exists():
            self._entries = []
            self._disk_sig = None
            return
        try:
            stat = self.cache_path.stat()
            sig = (stat.st_mtime_ns, stat.st_size)
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._entries = [e for e in raw if isinstance(e, dict) and "vector" in e and "answer" in e]
            self._disk_sig = sig
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load response cache %s: %s", self.cache_path, exc)
            self._entries = []
            self._disk_sig = None

    def _reload_if_changed_locked(self) -> None:
        if not self.cache_path.exists():
            if self._disk_sig is not None:
                self._entries = []
                self._disk_sig = None
            return
        try:
            stat = self.cache_path.stat()
            sig = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            return
        if sig != self._disk_sig:
            self._load_from_disk()

    def _save_to_disk(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.cache_path.parent),
            prefix=f".{self.cache_path.stem}_",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._entries, fh, ensure_ascii=False)
            os.replace(tmp_path, self.cache_path)
            stat = self.cache_path.stat()
            self._disk_sig = (stat.st_mtime_ns, stat.st_size)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _prune_expired_locked(self, now: Optional[float] = None) -> bool:
        if self.ttl_seconds <= 0:
            changed = bool(self._entries)
            self._entries = []
            return changed
        cutoff = (time.time() if now is None else now) - self.ttl_seconds
        kept = [e for e in self._entries if float(e.get("ts", 0.0)) >= cutoff]
        changed = len(kept) != len(self._entries)
        self._entries = kept
        return changed

    def lookup(
        self,
        query: str,
        lane: str,
        corpus_fingerprint: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Look up a semantically similar cached response for the given lane."""
        cleaned = (query or "").strip()
        if not self.enabled or len(cleaned) < _MIN_QUERY_CHARS:
            return None

        with self._lock:
            self._reload_if_changed_locked()
            if self._prune_expired_locked(now=now):
                self._save_to_disk()
            candidates = [
                e for e in self._entries
                if e.get("lane") == lane
                and (
                    lane != "faq"
                    or corpus_fingerprint is None
                    or e.get("corpus_fingerprint") == corpus_fingerprint
                )
            ]
            if not candidates:
                self._misses += 1
                return None

        q_vec = self._embed_query(cleaned)
        if q_vec is None:
            with self._lock:
                self._misses += 1
            return None

        q_arr = np.asarray(q_vec, dtype=np.float32)

        with self._lock:
            self._reload_if_changed_locked()
            best_score = -1.0
            best_entry: Optional[dict[str, Any]] = None
            for entry in self._entries:
                if entry.get("lane") != lane:
                    continue
                if lane == "faq" and corpus_fingerprint is not None and entry.get("corpus_fingerprint") != corpus_fingerprint:
                    continue
                e_vec = np.asarray(entry["vector"], dtype=np.float32)
                if e_vec.shape != q_arr.shape:
                    continue
                score = float(np.dot(q_arr, e_vec))
                if score > best_score:
                    best_score = score
                    best_entry = entry

            if best_entry is not None and best_score >= self.threshold:
                self._hits += 1
                logger.info(
                    "Response cache HIT lane=%s score=%.3f matched=%r",
                    lane,
                    best_score,
                    best_entry.get("query", "")[:60],
                )
                return {
                    "answer": best_entry["answer"],
                    "score": best_score,
                    "matched_query": best_entry.get("query", ""),
                    "lane": lane,
                    "ts": best_entry.get("ts"),
                }

            self._misses += 1
            return None

    def store(
        self,
        query: str,
        answer: str,
        lane: str,
        corpus_fingerprint: Optional[str] = None,
        now: Optional[float] = None,
    ) -> bool:
        """Embed and persist a validated answer for future similarity hits."""
        cleaned = (query or "").strip()
        if not self.enabled or len(cleaned) < _MIN_QUERY_CHARS or not _is_cacheable_answer(answer):
            return False

        vec = self._embed_query(cleaned)
        if vec is None:
            return False

        ts = time.time() if now is None else float(now)
        with self._lock:
            self._reload_if_changed_locked()
            self._prune_expired_locked(now=ts)
            self._entries = [
                e for e in self._entries
                if not (
                    e.get("lane") == lane
                    and str(e.get("query", "")).strip().lower() == cleaned.lower()
                )
            ]
            self._entries.append(
                {
                    "query": cleaned,
                    "answer": answer.strip(),
                    "lane": lane,
                    "vector": vec,
                    "ts": ts,
                    "corpus_fingerprint": corpus_fingerprint or "",
                }
            )
            self._save_to_disk()
        return True

    def invalidate_lane(self, lane: str) -> int:
        """Remove all cached entries for a specific lane (e.g. 'faq' on re-ingest)."""
        with self._lock:
            self._reload_if_changed_locked()
            before = len(self._entries)
            self._entries = [e for e in self._entries if e.get("lane") != lane]
            removed = before - len(self._entries)
            if removed > 0 or self.cache_path.exists():
                self._save_to_disk()
            return removed

    def clear(self) -> int:
        """Clear all entries and reset hit/miss counters."""
        with self._lock:
            removed = len(self._entries)
            self._entries = []
            self._hits = 0
            self._misses = 0
            if self.cache_path.exists():
                self._save_to_disk()
            return removed

    def stats(self) -> dict[str, Any]:
        """Return cache size, hit/miss counts, hit rate, threshold, and TTL."""
        with self._lock:
            self._reload_if_changed_locked()
            total = self._hits + self._misses
            return {
                "enabled": self.enabled,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
                "entries": len(self._entries),
                "threshold": self.threshold,
                "ttl_seconds": self.ttl_seconds,
            }


_CACHE_SINGLETON: Optional[SemanticResponseCache] = None
_CACHE_LOCK = threading.Lock()


def get_response_cache() -> SemanticResponseCache:
    """Return the process-wide response cache singleton."""
    global _CACHE_SINGLETON
    with _CACHE_LOCK:
        if _CACHE_SINGLETON is None:
            _CACHE_SINGLETON = SemanticResponseCache()
        return _CACHE_SINGLETON


def set_response_cache(cache: Optional[SemanticResponseCache]) -> None:
    """Override the process-wide response cache singleton (used by tests)."""
    global _CACHE_SINGLETON
    with _CACHE_LOCK:
        _CACHE_SINGLETON = cache


def reset_response_cache() -> None:
    """Reset the cached singleton so the next call builds fresh from config."""
    set_response_cache(None)
