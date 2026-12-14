"""
Deliberate recall (memory design, phase 2): the recall_memories tool.

Searches the SQLite memory store's facts and episodes together, faded ones
included, so Kazka can dig up what per-turn recall didn't bring to mind.
It can be narrowed to who or what a memory is about and to when it
happened. When conversation search is on, the best matching exchanges
from the raw logs are added; an episode names its log file and lines, so
read_conversation_context can open the conversation around it.

Only registered with [memory] backend = "sqlite".
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

from core.config import config
from core.memory_manager import FACT_CATEGORIES, relative_time
from core.memory_store import match_aliases, normalise_alias
from core.time_cues import in_window, parse_time_window
from core.tool_manager import Tool

CATEGORY_NAMES = {
    'user_fact': "fact about the user", 'preference': "preference", 'event': "event",
    'project': "project", 'self_fact': "fact about you",
}


@dataclass
class MemoryToolResource:
    """What the tool reads: the memory manager, conversation search if on, and the embedder if loaded."""
    manager: Any
    conversation_index: Any = None
    embedder_getter: Optional[Callable[[], Any]] = None

    @property
    def embedder(self):
        return self.embedder_getter() if self.embedder_getter else None


def parse_when(text: Optional[str], now: Optional[datetime] = None):
    """A time window for 'when': the recall time cues first, then dateparser for a date."""
    if not text or not text.strip():
        return None
    now = now or datetime.now()
    window = parse_time_window(text, now)
    if window is not None:
        return window
    lowered = text.lower()
    if not any(cue in lowered for cue in ("ago", "last", "in ", "on ", "this", "since")):
        window = parse_time_window(f"in {text}", now)
        if window is not None:
            return window
    try:
        import dateparser
        when = dateparser.parse(text, settings={'PREFER_DATES_FROM': 'past'})
    except Exception:
        when = None
    if when is None:
        return None
    if when.tzinfo is not None:
        when = when.astimezone().replace(tzinfo=None)
    start = when.replace(hour=0, minute=0, second=0, microsecond=0)
    return start, start + timedelta(days=1) - timedelta(microseconds=1)


class RecallMemoriesTool(Tool):
    """Search long-term memory: facts and episodes, faded ones included."""

    config_schema = {"enabled": True}

    def __init__(self, resource: MemoryToolResource, top_k: int = 6, exchange_top_k: int = 3,
                 min_similarity: float = 0.2):
        self._resource = resource
        self._top_k = top_k
        self._exchange_top_k = exchange_top_k
        self._min_similarity = min_similarity

    @property
    def name(self) -> str:
        return "recall_memories"

    @property
    def description(self) -> str:
        return (
            "Search your long-term memory: facts you've learned and episodes from past "
            "conversations, including ones too old or faint to come to mind by themselves. "
            "Use it when the user asks whether you remember something, or when you need a "
            "detail you can't place. Narrow it with 'about' (a person, pet, place or project) "
            "and 'when' (such as 'last week', 'in March', 'yesterday'). Episodes give their "
            "conversation log file and lines; read_conversation_context opens the exact words."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "What to remember, in natural language"},
                "about": {"type": "string",
                          "description": "Optional: who or what the memory is about (a name or a word for them)"},
                "when": {"type": "string",
                         "description": "Optional: when it happened, in natural language ('last week', 'in March')"},
            },
            "required": ["query"],
            "additionalProperties": False,
        }

    # ------------------------------------------------------------------

    def execute(self, **kwargs) -> Dict[str, Any]:
        query = (kwargs.get('query') or "").strip()
        about = (kwargs.get('about') or "").strip()
        when_text = (kwargs.get('when') or "").strip()
        if not query:
            return {"error": "No query provided"}

        manager = self._resource.manager
        now = datetime.now()
        window = parse_when(when_text, now) if when_text else None
        if when_text and window is None:
            return {"error": f"Couldn't understand the time '{when_text}'. Try 'last week', 'in March' "
                             f"or a date."}

        items = [m for m in manager.memories if m.category in FACT_CATEGORIES]
        items += list(manager._episode_views.values())
        graph = manager.recall_graph()

        entity_ids = set()
        if about:
            entity_ids = set(manager.store.find_entities([about])) or set(match_aliases(about, graph.aliases))
            if entity_ids:
                items = [m for m in items if graph.item_entities.get(m.id, set()) & entity_ids]
        if window is not None:
            items = [m for m in items
                     if any(in_window(t, window) for t in graph.spans.get(m.id, (m.timestamp, m.timestamp)))]

        text = f"{query} {about}" if about and not entity_ids else query
        scored = self._score(items, text)
        floor = self._min_similarity if self._resource.embedder is not None else 1e-9
        # With a filter, the filter already says what's relevant
        if about and entity_ids or window is not None:
            floor = min(floor, 0.0) - 1.0
        results = []
        for score, memory in scored[:self._top_k]:
            if score < floor:
                break
            results.append(self._describe(memory, score, manager, now))

        response: Dict[str, Any] = {"query": query, "memories": results}
        if about:
            response["about"] = about if entity_ids else f"{about} (not a known name; searched as words)"
        if window is not None:
            response["when"] = f"{window[0]:%Y-%m-%d} to {window[1]:%Y-%m-%d}"
        exchanges = self._exchanges(query if not about else f"{query} {about}", window)
        if exchanges:
            response["exchanges"] = exchanges
        if not results and not exchanges:
            response["message"] = "Nothing in memory matches that."
        return response

    def _score(self, items, text: str):
        """(score, memory) pairs, best first: cosine similarity with the model, shared words without."""
        if not items:
            return []
        embedder = self._resource.embedder
        if embedder is not None:
            try:
                import numpy as np
                from core.recall import _content_hash
                stored = self._resource.manager.store.load_vectors(getattr(embedder, 'model_name', 'unknown'))
                vectors, missing = {}, []
                for m in items:
                    known = stored.get(m.id)
                    if known and known[0] == _content_hash(m):
                        vectors[m.id] = known[1]
                    else:
                        missing.append(m)
                if missing:
                    for m, v in zip(missing, embedder.embed([m.content for m in missing])):
                        vectors[m.id] = v
                query = embedder.embed_one(text)
                sims = np.vstack([vectors[m.id] for m in items]) @ query
                pairs = [(float(s), m) for s, m in zip(sims, items)]
                pairs.sort(key=lambda p: p[0], reverse=True)
                return pairs
            except Exception as e:
                print(f"⚠️ recall_memories: embedding failed, matching words instead: {e}")
        words = {w for w in normalise_alias(text).split() if len(w) > 2}
        pairs = []
        for m in items:
            mine = set(normalise_alias(m.content).split())
            pairs.append((len(words & mine) / max(len(words), 1), m))
        pairs.sort(key=lambda p: (p[0], p[1].timestamp), reverse=True)
        return pairs

    def _describe(self, memory, score: float, manager, now: datetime) -> Dict[str, Any]:
        when = relative_time(memory.timestamp, now) or "today"
        item: Dict[str, Any] = {"when": when, "memory": memory.content, "score": round(score, 3)}
        if memory.state == 'faded':
            item["faded"] = True
        if memory.category == 'conversation':
            item["kind"] = "episode"
            episode = next((e for e in manager.episodes if e.id == memory.id), None)
            if episode is not None and episode.log_file:
                item["file"] = episode.log_file
                if episode.first_line is not None:
                    item["lines"] = [episode.first_line, episode.last_line]
        else:
            item["kind"] = CATEGORY_NAMES.get(memory.category, memory.category)
            if memory.valid_to:
                item["no_longer_true_since"] = memory.valid_to[:10]
        return item

    def _exchanges(self, text: str, window) -> List[Dict[str, Any]]:
        """The best matching raw exchanges, when conversation search is on."""
        plugin = self._resource.conversation_index
        index = getattr(plugin, 'index', None) if plugin is not None else None
        if index is None or not index.get_entry_count():
            return []
        try:
            if window is not None:
                results = index.search_in_time_range(text, start_time=window[0].isoformat(),
                                                     end_time=window[1].isoformat(),
                                                     top_k=self._exchange_top_k, context_window=0,
                                                     min_score=config.conversation_search.min_score)
            else:
                results = index.search(text, top_k=self._exchange_top_k, context_window=0,
                                       min_score=config.conversation_search.min_score)
        except Exception as e:
            print(f"⚠️ recall_memories: conversation search failed: {e}")
            return []
        found = []
        for result in results:
            entry = index._read_entry(result.file, result.line) or {}
            found.append({"file": result.file, "line": result.line, "timestamp": result.timestamp,
                          "score": round(result.score, 3),
                          "user": entry.get('user_input', ''),
                          config.assistant.name: entry.get('assistant_response', '')})
        return found
