"""
Per-turn memory recall (memory design, phase 1).

Before each user turn, the user's words are embedded and scored against
every recallable memory: active facts, session summaries, and memories
archived only for being over a category limit (still true, just pushed out
of the memory bank). The best few are attached to the user message as a
short [RECALL] note, after the user's words, so the cached system prompt
never changes.

Scoring in this phase is similarity plus recency:

    score = similarity_weight * cos(query, memory)
          + recency_weight * exp(-age_days / recency_days)

Memories already in the system prompt's memory bank, and memories already
recalled earlier in the session, are left out. No LLM call is made: the
only work is one local embedding and a matrix-vector product.

Whether a recalled memory was actually used is judged later, during sleep,
by the memory extraction call (see MemoryManager), because Kazka answers in
character and her reply often shares no words with the memory behind it.
"""

import hashlib
import math
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Set

import numpy as np

from core.memory_manager import Memory, relative_time

RECALL_TAG = "[RECALL]"
RECALL_HEADER = (f"{RECALL_TAG} Memories that may bear on this "
                 "(ignore any that don't apply):")

CATEGORY_LABELS = {
    'user_fact': "about the user",
    'preference': "preference",
    'event': "event",
    'project': "project",
    'self_fact': "about you",
    'conversation': "past conversation",
}

# Facts come before episodes in a note: they're the more direct answer.
EPISODE_CATEGORIES = ('conversation',)

# A rough characters-per-token figure for budgeting the note
CHARS_PER_TOKEN = 4

# Longest a single recalled line may be, so one summary can't fill the note
MAX_LINE_CHARS = 240


def format_recall_note(items: Sequence[Dict]) -> str:
    """The [RECALL] note for recalled items ({"id", "line"} dicts)."""
    lines = [RECALL_HEADER]
    lines.extend(f"- {item['line']}" for item in items)
    return "\n".join(lines)


def _one_line(text: str) -> str:
    """Collapse a memory (summaries are bullet lists) onto one line."""
    parts = [p.strip().lstrip("-•*").strip() for p in text.splitlines()]
    line = "; ".join(p for p in parts if p)
    if len(line) > MAX_LINE_CHARS:
        line = line[:MAX_LINE_CHARS - 1].rstrip() + "…"
    return line


def recall_line(memory: Memory, now: Optional[datetime] = None) -> str:
    """How a memory reads in a note: "(about the user, 3 weeks ago) …"."""
    label = CATEGORY_LABELS.get(memory.category, memory.category)
    when = relative_time(memory.timestamp, now) or "today"
    return f"({label}, {when}) {_one_line(memory.content)}"


def _content_hash(memory: Memory) -> str:
    return hashlib.sha1(memory.content.encode('utf-8')).hexdigest()


def is_recallable(memory: Memory, archived: bool) -> bool:
    """
    Active memories are recallable; of archived ones, only those culled for
    being over a category limit. Updated, merged and retired memories are
    no longer true, so they never come back on their own.
    """
    if not archived:
        return True
    reason = memory.archived_reason or ""
    return reason.startswith("over the ") and memory.superseded_by is None


class MemoryVectorIndex:
    """
    Embeddings of recallable memories, kept in an .npz file beside the
    conversation search index.

    Each vector is stored with its memory id, a hash of the content it was
    made from, and the embedding model's name, so a changed memory or a
    new model is re-embedded instead of silently mismatching.
    """

    def __init__(self, path: Optional[str], model_name: str):
        self.path = path
        self.model_name = model_name
        self.ids: List[str] = []
        self.hashes: List[str] = []
        self.vectors = np.zeros((0, 384), dtype=np.float32)

    def load(self) -> bool:
        if not self.path or not os.path.exists(self.path):
            return False
        try:
            data = np.load(self.path, allow_pickle=False)
            if str(data['model']) != self.model_name:
                print(f"🔍 Memory index was built with {data['model']}; re-embedding with {self.model_name}")
                return False
            self.ids = data['ids'].tolist()
            self.hashes = data['hashes'].tolist()
            self.vectors = data['vectors'].astype(np.float32)
            return True
        except Exception as e:
            print(f"⚠️ Failed to load memory index {self.path}: {e}")
            return False

    def save(self):
        if not self.path:
            return
        try:
            directory = os.path.dirname(self.path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            temp_path = f"{self.path}.tmp.npz"
            np.savez(temp_path, ids=np.array(self.ids, dtype=str),
                     hashes=np.array(self.hashes, dtype=str),
                     vectors=self.vectors, model=np.array(self.model_name))
            os.replace(temp_path, self.path)
        except Exception as e:
            print(f"⚠️ Failed to save memory index: {e}")

    def sync(self, memories: Iterable[Memory], embed) -> int:
        """
        Make the index hold exactly these memories, embedding only new or
        changed ones.

        Returns:
            How many memories were embedded
        """
        existing = {mid: (h, i) for i, (mid, h) in enumerate(zip(self.ids, self.hashes))}
        ids, hashes, rows, to_embed = [], [], [], []
        for memory in memories:
            digest = _content_hash(memory)
            known = existing.get(memory.id)
            ids.append(memory.id)
            hashes.append(digest)
            if known and known[0] == digest:
                rows.append(self.vectors[known[1]])
            else:
                rows.append(None)
                to_embed.append((len(rows) - 1, memory.content))
        if to_embed:
            fresh = embed([text for _, text in to_embed])
            for (row, _), vector in zip(to_embed, fresh):
                rows[row] = vector
        self.ids = ids
        self.hashes = hashes
        self.vectors = (np.vstack(rows).astype(np.float32) if rows
                        else np.zeros((0, 384), dtype=np.float32))
        return len(to_embed)


@dataclass
class _Snapshot:
    """What recall reads, swapped in whole so a turn never sees half a refresh."""
    memories: List[Memory]
    vectors: np.ndarray
    bank_ids: Set[str]


class RecallService:
    """
    Picks the memories to attach to a user turn.

    refresh() (startup and after each sleep) embeds the current memories;
    recall() (each user turn, on the turn worker) scores and packs them.
    """

    def __init__(self, embedder, index_path: Optional[str] = None, settings=None):
        if settings is None:
            from core.config import config
            settings = config.recall
        self.settings = settings
        self.embedder = embedder
        self.index = MemoryVectorIndex(index_path, getattr(embedder, 'model_name', 'unknown'))
        self._snapshot = _Snapshot([], np.zeros((0, 384), dtype=np.float32), set())
        self._lock = threading.Lock()
        self._index_loaded = False
        self.last_latency_ms: Optional[float] = None

    # ------------------------------------------------------------------
    # Index
    # ------------------------------------------------------------------

    def refresh(self, memories: Sequence[Memory], bank_ids: Iterable[str] = ()):
        """
        Embed the recallable memories and make them the set recall reads.

        Args:
            memories: Recallable memories (MemoryManager.recallable_memories())
            bank_ids: Ids of the memories already in the system prompt's memory bank
        """
        with self._lock:
            if not self._index_loaded:
                self.index.load()
                self._index_loaded = True
            memories = list(memories)
            embedded = self.index.sync(memories, self.embedder.embed)
            if embedded:
                self.index.save()
                print(f"🔍 Embedded {embedded} memories for recall ({len(memories)} recallable)")
            self._snapshot = _Snapshot(memories, self.index.vectors, set(bank_ids))

    @property
    def size(self) -> int:
        return len(self._snapshot.memories)

    # ------------------------------------------------------------------
    # Recall
    # ------------------------------------------------------------------

    def should_recall(self, text: str) -> bool:
        return bool(text) and len(text.split()) >= self.settings.min_words

    def score(self, text: str, now: Optional[datetime] = None,
              exclude: Iterable[str] = ()) -> List[tuple]:
        """
        Score every candidate for this text, best first.

        Returns:
            (score, similarity, memory) tuples, unfiltered by min_score
        """
        snapshot = self._snapshot
        if not snapshot.memories:
            return []
        s = self.settings
        query = self.embedder.embed_one(text)
        similarities = snapshot.vectors @ query
        now = now or datetime.now()
        excluded = set(exclude)
        if not s.include_memory_bank:
            excluded |= snapshot.bank_ids

        scored = []
        for memory, sim in zip(snapshot.memories, similarities):
            if memory.id in excluded:
                continue
            scored.append((s.similarity_weight * float(sim)
                           + s.recency_weight * self._recency(memory, now),
                           float(sim), memory))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def recall(self, text: str, shown_ids: Iterable[str] = (),
               now: Optional[datetime] = None) -> List[Dict]:
        """
        The memories to attach to a user turn, as {"id", "line", "score"} dicts.

        Args:
            text: What the user just said
            shown_ids: Memories already recalled earlier in this session
            now: The current time (for recency and "3 weeks ago" wording)
        """
        if not self.should_recall(text):
            return []
        started = time.perf_counter()
        try:
            scored = self.score(text, now=now, exclude=shown_ids)
        finally:
            self.last_latency_ms = (time.perf_counter() - started) * 1000

        s = self.settings
        chosen = [(score, memory) for score, _, memory in scored if score >= s.min_score]
        # Facts first, then episodes, each best first
        chosen.sort(key=lambda item: (item[1].category in EPISODE_CATEGORIES, -item[0]))

        budget = s.max_tokens * CHARS_PER_TOKEN - len(RECALL_HEADER)
        items = []
        for score, memory in chosen:
            if len(items) >= s.max_items:
                break
            line = recall_line(memory, now)
            if len(line) + 3 > budget:
                continue
            budget -= len(line) + 3
            items.append({"id": memory.id, "line": line, "score": round(score, 3)})
        return items

    def _recency(self, memory: Memory, now: datetime) -> float:
        try:
            when = datetime.fromisoformat(memory.timestamp)
            if when.tzinfo is not None and now.tzinfo is None:
                now = now.astimezone(when.tzinfo)
            elif when.tzinfo is None and now.tzinfo is not None:
                when = when.replace(tzinfo=now.tzinfo)
            age_days = max(0.0, (now - when).total_seconds() / 86400)
        except (TypeError, ValueError):
            return 0.0
        return math.exp(-age_days / max(self.settings.recency_days, 1e-6))


def shown_recall_ids(history) -> Set[str]:
    """Ids of memories already recalled in a conversation history."""
    ids = set()
    for message in history:
        for item in getattr(message, 'recall', None) or ():
            ids.add(item.get('id'))
    return ids
