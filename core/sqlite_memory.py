"""
Memory manager on the SQLite store (memory design, phase 2).

Turned on with [memory] backend = "sqlite". Everything MemoryManager does
for the JSON file still happens, with these changes:

- Memories live in kazka_memory.db (core/memory_store.py). The first start
  imports assistant_memories.json.
- Sleep encodes the session into episodes (prompts/episode_encoding.txt)
  instead of writing a bullet-point summary. Each episode names the people,
  places and things it's about; they become entities with aliases, linked
  to the episode and to each other.
- The sleep update is shown the facts most related to the session (by
  entity, embedding or shared words), at most reconcile_max_facts of them,
  instead of every fact, so it scales. Each new fact records the episode
  and exchange it came from; an update closes the old fact's valid_to.
- Category caps no longer archive anything and there is no ranking call.
  Every fact and episode has a strength that fades with time and is
  restored when a recalled memory is used; a faded one drops out of
  per-turn recall but stays in the store for the recall tool. The memory
  bank keeps its per-category sizes, filled by strength, so the system
  prompt doesn't grow as the store does.
- Per-turn recall gets entities, salience and time spans (recall_graph())
  and keeps its vectors in the database.

All of one sleep's changes are written in one transaction, so a failure
leaves the store as it was.

Phase 3 adds:

- A sleep queue. Each saved session is queued, and marked done in the
  same transaction as its memories. One that fails (the LLM gave no
  answer, the sleep was interrupted) stays pending and is consolidated from
  its log file by the next sleep, oldest first.
- With [self_model] enabled, Kazka's self-model (core/self_model.py): each
  sleep rebuilds it from the memories that shaped her most, and each
  session starts with a standing context built at sleep: the self-model
  after the character prompt ({self_model} in system_prompt.txt), and in
  {memory_bank} the pinned and strongest facts about the user, her open
  threads and a gist of the last session, within fixed token budgets.
"""

import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple

from core.config import config
from core.memory_manager import FACT_CATEGORIES, Memory, MemoryManager
from core.memory_store import (
    ABOUT, CO_OCCURS, ENTITY_TYPES, MENTIONS, Episode, MemoryStore, match_aliases,
    normalise_alias, strength,
)
from core.memory_manager import relative_time
from core.self_model import CHARS_PER_TOKEN, SelfModelBuilder, SelfModelKeeper

# Sessions a single sleep catches up on, besides the current one
MAX_PENDING_PER_SLEEP = 5

# With no conversation log to group by, the last session's gist is the
# scenes of this many hours before the newest one.
GIST_HOURS = 6


def _parse_time(timestamp: Optional[str]) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(timestamp) if timestamp else None
    except (TypeError, ValueError):
        return None


class SleepTaskFailed(Exception):
    """An LLM call during sleep gave no answer, so the session should be tried again later."""


class _StrictLLM:
    """The task LLM, but an empty answer (a failed request) raises SleepTaskFailed."""

    def __init__(self, llm):
        self._llm = llm

    def query_chat_for_task(self, prompt, *args, **kwargs):
        response = self._llm.query_chat_for_task(prompt, *args, **kwargs)
        if not response or not str(response).strip():
            raise SleepTaskFailed("the LLM gave no answer")
        return response

    def __getattr__(self, name):
        return getattr(self._llm, name)

# Words too common to say two texts share a topic
_COMMON = {
    'the', 'a', 'an', 'and', 'or', 'but', 'to', 'of', 'in', 'on', 'at', 'for', 'with', 'is', 'are',
    'was', 'were', 'be', 'been', 'it', 'its', 'this', 'that', 'user', 'users', 'i', 'you', 'my',
    'your', 'me', 'we', 'they', 'he', 'she', 'his', 'her', 'their', 'has', 'have', 'had', 'do',
    'does', 'did', 'not', 'so', 'just', 'about', 'what', 'from', 'as', 'by', 'up', 'out', 'like',
}


def _words(text: str) -> Set[str]:
    return {w for w in normalise_alias(text).split() if len(w) > 2 and w not in _COMMON}


class SqliteMemoryManager(MemoryManager):
    """MemoryManager on the SQLite store. See the module docstring."""

    def __init__(self, db_path: Optional[str] = None, import_from: Optional[str] = None,
                 settings=None, self_settings=None):
        # Read by _load_prompts, which the base class calls
        self.self_settings = self_settings or config.self_model
        # memory_file is the JSON file imported on first start
        super().__init__(import_from or config.memory.file_path)
        self.settings = settings or config.memory
        self.db_path = db_path or self.settings.db_path
        self.store = MemoryStore(self.db_path)
        self.episodes: List[Episode] = []
        self._episode_views: Dict[str, Memory] = {}
        # Set by the engine when recall has loaded the embedding model; used
        # to pick the facts a sleep update is shown
        self.embedder = None
        self._embedder_tried = False
        self._session_entities: Set[str] = set()
        # The self-model ([self_model] enabled)
        self.self_keeper = SelfModelKeeper(self.store, self.self_settings.file_path,
                                           config.assistant.character_prompt_file)
        self.self_builder = SelfModelBuilder(self, self.self_settings, self.self_keeper,
                                             config.assistant._load_character_prompt,
                                             config.assistant.name)

    @property
    def self_model_enabled(self) -> bool:
        return bool(self.self_settings.enabled)

    def _load_prompts(self) -> Dict[str, str]:
        prompts = super()._load_prompts()
        names = ['episode_encoding']
        if self.self_settings.enabled:
            names += ['self_reflection', 'self_judge']
        for name in names:
            path = config.memory.get_prompt_file(name)
            with open(path, 'r', encoding='utf-8') as f:
                prompts[name] = f.read().strip()
            print(f"📝 Loaded prompt: {name}")
        return prompts

    # ------------------------------------------------------------------
    # Loading and saving
    # ------------------------------------------------------------------

    def load_memories(self):
        """Load facts and episodes from the store, importing the JSON file on first start."""
        try:
            if (self.store.is_empty() and self.store.get_meta('imported_from') is None
                    and self.memory_file and os.path.exists(self.memory_file)):
                counts = self.store.import_json(self.memory_file)
                print(f"📥 Imported {self.memory_file} into {self.db_path}: {counts['facts']} facts, "
                      f"{counts['restored']} brought back from over a limit, {counts['archived']} archived, "
                      f"{counts['episodes']} conversation summaries as episodes")
            self.memories, self.archived = self.store.load_facts()
            self.episodes = self.store.load_episodes()
            self._rebuild_views()
            # Strength changes with time alone, so work out what has faded now
            # (saved with the next sleep)
            self._apply_fading()
            faded = sum(1 for m in self.memories if m.state == 'faded')
            print(f"🧠 Loaded {len(self.memories)} facts ({faded} faded, {len(self.archived)} archived) "
                  f"and {len(self.episodes)} episodes from {self.db_path}")
        except Exception as e:
            print(f"❌ Error loading memories from {self.db_path}: {e}")
            self.memories, self.archived, self.episodes = [], [], []
            self._rebuild_views()
        if self.self_model_enabled:
            self._load_self_model()

    def _load_self_model(self):
        """Seed the self-model the first time, and take in hand edits of self_model.md."""
        try:
            if self.store.get_meta('self_model_seeded_at') is None:
                self.store.set_meta('self_model_seeded_at', datetime.now().isoformat())
                if not self.self_keeper.has_versions():
                    version = self.self_keeper.seed([m for m in self.memories if m.category == 'self_fact'])
                    if version:
                        print(f"🪞 Seeded the self-model (version {version}) in {self.self_keeper.file_path}")
            self.self_keeper.sync_file()
        except Exception as e:
            print(f"⚠️ Couldn't load the self-model: {e}")

    def _save_to_file(self):
        """Write facts and episodes to the store (one transaction)."""
        with self.store.transaction():
            self.store.save_facts(self.memories, self.archived)
            self.store.save_episodes(self.episodes)

    def _backup_memories_to_log(self):
        """Before a sleep changes anything, export the store as readable JSON to the backup directory."""
        if self.backup_dir is None or self.store.is_empty():
            return
        try:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = self.store.write_export(os.path.join(self.backup_dir, f"kazka_memory_backup_{stamp}.json"))
            print(f"💾 Backed up memories to {path}")
        except Exception as e:
            print(f"⚠️ Warning: Failed to back up memories: {e}")

    def clear_all_memories(self):
        self.store.clear()
        self.store._execute("DELETE FROM meta WHERE key IN ('standing_context', 'self_model_seeded_at')")
        self.memories, self.archived, self.episodes = [], [], []
        self._rebuild_views()
        print("🗑️ All memories cleared")

    def has_memories(self) -> bool:
        return bool(self.memories or self.episodes)

    def get_memory_count(self) -> int:
        return len(self.memories) + len(self.episodes)

    # ------------------------------------------------------------------
    # Episodes as memories
    # ------------------------------------------------------------------

    def _rebuild_views(self):
        """
        Each live episode as a Memory of category 'conversation', which is
        how recall, the memory bank and the sleep update's recall codes see
        it. Changes to a view are copied back by _sync_episode().
        """
        self._episode_views = {e.id: self._view(e) for e in self.episodes if e.state != 'archived'}

    @staticmethod
    def _view(e: Episode) -> Memory:
        return Memory(id=e.id, content=e.text, category='conversation', timestamp=e.timestamp,
                      access_count=e.recall_count, source=e.log_file, last_recalled=e.last_recalled,
                      salience=e.salience, stability=e.stability, state=e.state)

    def _sync_episode(self, view: Memory):
        episode = next((e for e in self.episodes if e.id == view.id), None)
        if episode is not None:
            episode.recall_count = view.access_count
            episode.last_recalled = view.last_recalled
            episode.stability = view.stability
            episode.state = view.state

    def _find_memory(self, memory_id: str) -> Optional[Memory]:
        return super()._find_memory(memory_id) or self._episode_views.get(memory_id)

    def recallable_memories(self) -> List[Memory]:
        """Live facts and episodes that haven't faded."""
        facts = [m for m in self.memories if m.state == 'active' and m.category in FACT_CATEGORIES]
        return facts + [v for v in self._episode_views.values() if v.state == 'active']

    def get_recent_context(self, limit: Optional[int] = None) -> List[Memory]:
        """
        The memory bank: the same number per category as before, but chosen
        by strength (faded ones only to fill a category that has nothing
        stronger), and the newest episodes in place of summaries.
        """
        if self.self_model_enabled:
            selected = self._standing_memories()
            return selected[:limit] if limit is not None else selected
        now = datetime.now()
        s = config.memory
        caps = (('user_fact', s.max_user_facts), ('self_fact', s.max_self_facts),
                ('preference', s.max_preferences), ('event', s.max_events),
                ('project', s.max_projects))
        selected: List[Memory] = []
        for category, cap in caps:
            items = [m for m in self.memories if m.category == category]
            items.sort(key=lambda m: (m.pinned, m.state == 'active', self.strength_of(m, now)),
                       reverse=True)
            selected.extend(items[:cap])
        views = sorted(self._episode_views.values(), key=lambda v: (v.state == 'active', v.timestamp),
                       reverse=True)
        selected.extend(views[:s.max_conversation])
        return selected[:limit] if limit is not None else selected

    # ------------------------------------------------------------------
    # Strength and fading
    # ------------------------------------------------------------------

    def stability_of(self, memory: Memory) -> float:
        """A memory's stability in days; a default from its importance and recall count if unset."""
        s = self.settings
        if memory.stability is not None:
            return memory.stability
        important = (memory.importance_score or 0) >= 0.8 or memory.salience >= 0.8
        base = s.important_stability_days if important else s.stability_days
        return min(s.max_stability_days, base * s.stability_growth ** min(memory.access_count, 5))

    def strength_of(self, memory: Memory, now: Optional[datetime] = None) -> float:
        return strength(memory.salience, memory.last_recalled or memory.timestamp,
                        self.stability_of(memory), now or datetime.now())

    def _apply_fading(self, now: Optional[datetime] = None) -> Tuple[int, int]:
        """
        Mark each live fact and episode active or faded by its strength.
        Pinned facts never fade.

        Returns:
            (faded, active) counts after the pass
        """
        now = now or datetime.now()
        threshold = self.settings.fade_threshold
        for memory in list(self.memories) + list(self._episode_views.values()):
            if memory.pinned:
                memory.state = 'active'
            else:
                memory.state = 'faded' if self.strength_of(memory, now) < threshold else 'active'
            if memory.id in self._episode_views:
                self._sync_episode(memory)
        items = list(self.memories) + list(self._episode_views.values())
        faded = sum(1 for m in items if m.state == 'faded')
        return faded, len(items) - faded

    def _reinforce(self, verdicts: List[Tuple[Memory, str]]):
        """A recalled memory that was used fades more slowly from now on."""
        s = self.settings
        for memory, use in verdicts:
            if use != 'used':
                continue
            memory.stability = min(s.max_stability_days, self.stability_of(memory) * s.stability_growth)
            memory.state = 'active'
            if memory.id in self._episode_views:
                self._sync_episode(memory)
                # A memory that keeps coming back shapes her a little more
                episode = next((e for e in self.episodes if e.id == memory.id), None)
                if episode is not None and episode.personality_impact > 0:
                    episode.personality_impact = round(min(1.0, episode.personality_impact
                                                           + self.self_settings.impact_boost), 3)

    def _manage_memory_limits(self):
        """No caps with the store: fading decides what stays in front of Kazka."""
        self._apply_fading()

    # ------------------------------------------------------------------
    # Recall support
    # ------------------------------------------------------------------

    def vector_index(self, model_name: str):
        from core.recall import StoreVectorIndex
        return StoreVectorIndex(self.store, model_name)

    def recall_graph(self):
        """Entities, salience and time spans for per-turn recall."""
        from core.recall import RecallGraph
        item_entities: Dict[str, Set[str]] = {}
        neighbours: Dict[str, Set[str]] = {}
        for src, dst, rel, _ in self.store.edges():
            if rel in (MENTIONS, ABOUT):
                item_entities.setdefault(src, set()).add(dst)
            elif rel == CO_OCCURS:
                neighbours.setdefault(src, set()).add(dst)
        salience = {m.id: m.salience for m in self.memories}
        spans = {m.id: (m.valid_from or m.timestamp, m.timestamp) for m in self.memories}
        for e in self.episodes:
            salience[e.id] = e.salience
            spans[e.id] = (e.started_at, e.ended_at)
        return RecallGraph(self.store.alias_map(), item_entities, neighbours, salience, spans)

    # ------------------------------------------------------------------
    # Sleep
    # ------------------------------------------------------------------

    def pending_sleep_sessions(self) -> int:
        """Saved sessions still waiting to be consolidated (a sleep failed or was interrupted)."""
        try:
            return len(self.store.pending_sessions())
        except Exception:
            return 0

    def process_and_save(self, history, log_path: Optional[str] = None):
        """
        One sleep on the store. Sessions an earlier sleep didn't finish are
        consolidated first, oldest first, from their logs; then this one.
        Each is encoded into episodes, linked, reconciled, counted for
        recall use, faded and saved in one transaction. Then, with the
        self-model on, Kazka's self-model is rebuilt and the next session's
        standing context is chosen.
        """
        conversation_log = self.derive_conversation_log(history)
        path = os.path.abspath(log_path) if log_path else None
        if path and conversation_log:
            self.store.queue_session(path)
        pending = [row['log_file'] for row in self.store.pending_sessions() if row['log_file'] != path]
        if not conversation_log and not pending:
            print("🧠 No conversation to process")
            return

        self._backup_memories_to_log()
        consolidated = 0
        if pending:
            print(f"🧠 Catching up on {min(len(pending), MAX_PENDING_PER_SLEEP)} of {len(pending)} "
                  f"earlier sessions that weren't consolidated")
        for older in pending[:MAX_PENDING_PER_SLEEP]:
            older_log = self._read_log(older)
            if older_log is None:
                self.store.finish_session(older, False, "the log file can't be read", give_up=True)
                continue
            consolidated += self._consolidate(older_log, older)
        if conversation_log:
            consolidated += self._consolidate(conversation_log, path)

        if consolidated and self.self_model_enabled:
            try:
                self.self_builder.rebuild()
            except Exception as e:
                print(f"❌ Error rebuilding the self-model (the live version stays): {e}")
                import traceback
                traceback.print_exc()
            try:
                self._choose_standing_context()
            except Exception as e:
                print(f"⚠️ Couldn't choose the standing context: {e}")

    @staticmethod
    def _read_log(path: str) -> Optional[List[Dict]]:
        """A saved conversation log's exchanges, or None if it can't be read."""
        try:
            with open(path, encoding='utf-8') as f:
                entries = [json.loads(line) for line in f if line.strip()]
        except (OSError, ValueError) as e:
            print(f"⚠️ Can't read {path}: {e}")
            return None
        return [e for e in entries if isinstance(e, dict)]

    def _consolidate(self, conversation_log: List[Dict], log_path: Optional[str]) -> bool:
        """
        Form memories from one session, writing everything (and marking the
        session done in the sleep queue) in one transaction.

        Returns:
            Whether the session was consolidated; if not, it stays queued
        """
        log_name = os.path.basename(log_path) if log_path else None
        task_llm = self.llm
        self.llm = _StrictLLM(task_llm)
        try:
            # The LLM calls come first, so nothing is written while they run
            episodes = self._encode_episodes(conversation_log, log_name)
            self._session_entities = self._entities_named(episodes, conversation_log)
            operations, code_to_memory, recall_use, recall_codes = \
                self._extract_from_conversation_log(conversation_log)
        except Exception as e:
            print(f"❌ Error forming memories: {e}")
            if log_path:
                state = self.store.finish_session(log_path, False, str(e)[:500])
                print(f"   This session will be tried again at the next sleep" if state == 'pending'
                      else f"   This session failed too often and won't be tried again ({log_name})")
            return False
        finally:
            self.llm = task_llm

        try:
            with self.store.transaction():
                # New views only: the recall codes point at the existing ones
                self.episodes.extend(episodes)
                for episode in episodes:
                    self._episode_views[episode.id] = self._view(episode)
                self._link_episodes(episodes)

                verdicts = self._apply_recall_use(recall_use, recall_codes, conversation_log)
                self._reinforce(verdicts)
                self._log_recall(conversation_log, verdicts)

                editable = dict(code_to_memory)
                editable.update({code: m for code, m in recall_codes.items()
                                 if code not in editable and m.category in FACT_CATEGORIES})
                applied = self._apply_operations(operations, editable, conversation_log, log_name)
                self._record_changes(applied, episodes)
                self._relink_facts()

                faded, active = self._apply_fading()
                self._save_to_file()
                if log_path:
                    self.store.finish_session(log_path, True)
            print(f"✅ Saved {len(episodes)} episodes; {active} memories active, {faded} faded, "
                  f"{len(self.archived)} archived")
            return True
        except Exception as e:
            print(f"❌ Error saving memories (nothing was written): {e}")
            import traceback
            traceback.print_exc()
            self.load_memories()
            if log_path:
                self.store.finish_session(log_path, False, str(e)[:500])
            return False

    # -- the self-model and standing context ---------------------------

    def self_model_embedder(self):
        """
        The embedding model for the self-model's drift alarm: recall's if
        it's loaded, otherwise [conversation_search]'s model if its files
        are there. None without one.
        """
        if self.embedder is not None or self._embedder_tried:
            return self.embedder
        self._embedder_tried = True
        try:
            search = config.conversation_search
            if os.path.exists(search.model_path) and os.path.exists(search.tokenizer_path):
                from core.embedder import get_embedder
                embedder = get_embedder(search.model_path, search.tokenizer_path)
                embedder.load()
                self.embedder = embedder
        except Exception as e:
            print(f"⚠️ Couldn't load the embedding model: {e}")
        return self.embedder

    def _choose_standing_context(self, now: Optional[datetime] = None) -> Dict:
        """
        Choose what the next session starts with and keep the choice in the
        store: pinned facts, then the strongest facts about the user, within
        [self_model] facts_tokens; and the last session's episodes as its
        gist, within gist_tokens. The self-model and open threads are read
        from the live version when the session starts.
        """
        now = now or datetime.now()
        s = self.self_settings
        facts = [m for m in self.memories if m.category in FACT_CATEGORIES and m.category != 'self_fact'
                 and (m.state == 'active' or m.pinned)]
        facts.sort(key=lambda m: (m.pinned, self.strength_of(m, now)), reverse=True)
        chosen, used = [], 0
        for memory in facts:
            cost = len(memory.content) + 5
            if used + cost > s.facts_tokens * CHARS_PER_TOKEN:
                continue
            chosen.append(memory.id)
            used += cost

        scenes = [e for e in self.episodes if e.state != 'archived' and e.level == 0]
        gist, used = [], 0
        if scenes:
            newest = max(scenes, key=lambda e: e.timestamp or "")
            if newest.log_file:
                session = [e for e in scenes if e.log_file == newest.log_file]
            else:   # no log to group by: the scenes of the few hours before the newest
                since = (_parse_time(newest.timestamp) or now) - timedelta(hours=GIST_HOURS)
                session = [e for e in scenes if not e.log_file
                           and (_parse_time(e.timestamp) or since) >= since]
            for episode in sorted(session, key=lambda e: e.timestamp or ""):
                cost = len(episode.text) + 5
                if used + cost > s.gist_tokens * CHARS_PER_TOKEN:
                    break
                gist.append(episode.id)
                used += cost

        live = self.self_keeper.store.self_version()
        choice = {'built_at': now.isoformat(), 'version': live['version'] if live else None,
                  'facts': chosen, 'gist': gist}
        self.store.set_meta('standing_context', json.dumps(choice))
        return choice

    def _standing_memories(self) -> List[Memory]:
        """The facts and gist episodes the standing context chose (chosen now if it never was)."""
        raw = self.store.get_meta('standing_context')
        choice = json.loads(raw) if raw else None
        known = {m.id: m for m in self.memories}
        if choice is None or any(i not in known for i in choice.get('facts', ())) \
                or any(i not in self._episode_views for i in choice.get('gist', ())):
            choice = self._choose_standing_context()
        return [known[i] for i in choice['facts'] if i in known] + \
            [self._episode_views[i] for i in choice['gist'] if i in self._episode_views]

    def inject_into_prompt(self, system_prompt: str, memories: List[Memory]) -> str:
        """
        With the self-model on, the standing context: the live self-model
        after the character prompt, and the memory bank (facts, open
        threads, the last session's gist). Otherwise as before.
        """
        if not self.self_model_enabled:
            return super().inject_into_prompt(system_prompt, memories)
        now = datetime.now()
        s = self.self_settings
        live = self.self_keeper.live()
        personality = live.to_prompt(now, s.self_tokens) if live else ""
        bank = self._standing_bank(memories, live, now)
        if "{self_model}" in system_prompt:
            system_prompt = system_prompt.replace("{self_model}", personality)
        else:
            bank = personality + bank
        if "{memory_bank}" in system_prompt:
            return system_prompt.replace("{memory_bank}", bank)
        return system_prompt + bank

    def _standing_bank(self, memories: List[Memory], live, now: datetime) -> str:
        s = self.self_settings
        facts = [m for m in memories if m.category != 'conversation']
        scenes = [m for m in memories if m.category == 'conversation']
        threads = []
        if live is not None:
            used = 0
            for item in live.open_threads(now, s.thread_days):
                if item.due:
                    due = datetime.fromisoformat(item.due).date()
                    days = (due - now.date()).days
                    when = ("due today" if days == 0 else "due tomorrow" if days == 1
                            else f"due {due:%a %b} {due.day}" if days > 1 else f"was due {due:%b} {due.day}")
                    line = f"{item.text} ({when})"
                else:
                    line = item.text
                if used + len(line) > s.threads_tokens * CHARS_PER_TOKEN:
                    break
                threads.append(line)
                used += len(line)
        if not (facts or scenes or threads):
            return ""
        out = ["", "=== MEMORY BANK ===",
               "What you know from earlier conversations. More comes to mind as you talk."]
        if facts:
            out.append("")
            out.append("ABOUT THE USER:")
            out += [f"  - {m.content}" for m in facts]
        if threads:
            out.append("")
            out.append("OPEN THREADS (things you meant to follow up):")
            out += [f"  - {line}" for line in threads]
        if scenes:
            when = relative_time(scenes[-1].timestamp, now) or "less than a day ago"
            out.append("")
            out.append(f"LAST TIME ({when}):")
            out += [f"  - {m.content}" for m in scenes]
        out.append("=== END MEMORY BANK ===")
        return "\n".join(out) + "\n"

    # -- encoding ------------------------------------------------------

    def _known_entities_text(self, limit: int = 60) -> str:
        entities = sorted(self.store.entities().values(), key=lambda e: e.last_seen or "", reverse=True)
        lines = []
        for entity in entities[:limit]:
            others = [a for a in entity.aliases if a != normalise_alias(entity.name)]
            line = f"{entity.name} ({entity.type})"
            lines.append(f"{line}: {', '.join(others)}" if others else line)
        return "\n".join(lines) or "(none yet)"

    def _encode_episodes(self, conversation_log: List[Dict], log_name: Optional[str]) -> List[Episode]:
        """
        Ask the LLM to split the session into episodes. If the answer can't
        be used at all, fall back to one episode holding a plain summary,
        so the session still leaves a trace.
        """
        prompt = self.prompts['episode_encoding'] \
            .replace("{assistant_name}", config.assistant.name) \
            .replace("{known_entities}", self._known_entities_text()) \
            .replace("{conversation_text}", self._format_numbered_conversation(conversation_log))
        print(f"🎞️  Encoding {len(conversation_log)} exchanges into episodes...")
        response = self.llm.query_chat_for_task(prompt)
        result = self._parse_json_object(self._remove_thinking_blocks(response or ""))
        episodes = self._parse_episodes(result, conversation_log, log_name)
        if episodes is not None:
            for episode in episodes:
                print(f"🎞️  Episode: {episode.title or '(untitled)'}: {episode.summary}")
            return episodes

        print("⚠️ Episode encoding gave no usable answer; saving a plain summary instead")
        summary = self._create_conversation_summary(conversation_log)
        if not summary:
            return []
        return [Episode(id="", summary=summary, log_file=log_name, first_line=0,
                        last_line=len(conversation_log) - 1,
                        started_at=conversation_log[0].get('timestamp'),
                        ended_at=conversation_log[-1].get('timestamp'))]

    def _parse_episodes(self, result: Optional[Dict], conversation_log: List[Dict],
                        log_name: Optional[str]) -> Optional[List[Episode]]:
        """Valid episodes from the encoder's answer, or None if it has no episode list."""
        if not isinstance(result, dict) or not isinstance(result.get('episodes'), list):
            return None
        count = len(conversation_log)
        now = datetime.now().isoformat()
        episodes = []

        def number(value, low, high, default):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return default
            return max(low, min(high, float(value)))

        for item in result['episodes']:
            if not isinstance(item, dict):
                continue
            span = self._exchange_span(item.get('exchanges'), count)
            summary = item.get('summary')
            if span is None or not isinstance(summary, str) or not summary.strip():
                print(f"⚠️ Skipping episode (needs exchanges and a summary): {item}")
                continue
            first, last = span
            title = item.get('title')
            title = title.strip()[:80] if isinstance(title, str) and title.strip() else None
            importance = number(item.get('importance'), 1, 5, 3)
            impact = number(item.get('personality_impact'), 0, 1, 0.0)
            kind = item.get('impact_kind') if item.get('impact_kind') in ('mood', 'trait') else None
            source = item.get('impact_source') if item.get('impact_source') in ('observed', 'asserted') \
                else 'observed'
            entities = []
            for entity in item.get('entities') or ():
                if not isinstance(entity, dict) or not isinstance(entity.get('name'), str) \
                        or not entity['name'].strip():
                    continue
                aliases = [a for a in entity.get('aliases') or () if isinstance(a, str) and a.strip()]
                entities.append({'name': entity['name'].strip(),
                                 'type': entity.get('type') if entity.get('type') in ENTITY_TYPES else 'thing',
                                 'aliases': aliases})
            episodes.append(Episode(
                id="", summary=summary.strip(), title=title, log_file=log_name,
                first_line=first, last_line=last,
                started_at=conversation_log[first].get('timestamp') or now,
                ended_at=conversation_log[last].get('timestamp') or now,
                valence=number(item.get('valence'), -1, 1, 0.0),
                arousal=number(item.get('arousal'), 0, 1, 0.0),
                salience=round(importance / 5, 2), personality_impact=impact,
                impact_kind=kind if impact > 0 else None,
                impact_source=source if impact > 0 else None,
                stability=(self.settings.important_stability_days if importance >= 4
                           else self.settings.stability_days),
                entities=entities))
        return episodes

    def _exchange_span(self, value, count: int) -> Optional[Tuple[int, int]]:
        """["e2", "e5"], "e2-e5", "e3" or [3] as 0-based (first, last), or None."""
        if isinstance(value, str) and '-' in value:
            value = value.split('-', 1)
        if not isinstance(value, list):
            value = [value]
        if not 1 <= len(value) <= 2:
            return None
        indices = [self._exchange_index(v, count) for v in value]
        if any(i is None for i in indices):
            return None
        first, last = indices[0], indices[-1]
        return (first, last) if first <= last else None

    # -- linking -------------------------------------------------------

    def _entities_named(self, episodes: List[Episode], conversation_log: List[Dict]) -> Set[str]:
        """Known entities this session is about: named by the encoder or by alias in the user's words."""
        found: Set[str] = set()
        for episode in episodes:
            for entity in episode.entities:
                found.update(self.store.find_entities([entity['name'], *entity['aliases']], entity['type']))
        text = " ".join(e.get('user_input', '') for e in conversation_log)
        found.update(match_aliases(text, self.store.alias_map()))
        return found

    def _link_episodes(self, episodes: List[Episode]):
        """Entities and aliases from new episodes, with mentions and co_occurs edges."""
        for episode in episodes:
            ids = []
            for entity in episode.entities:
                entity_id = self.store.upsert_entity(entity['name'], entity['type'], entity['aliases'],
                                                     episode.timestamp or None)
                if entity_id and entity_id not in ids:
                    ids.append(entity_id)
                    self.store.add_edge(episode.id, entity_id, MENTIONS, at=episode.timestamp or None)
            for a in ids:
                for b in ids:
                    if a != b:
                        self.store.add_edge(a, b, CO_OCCURS, increment=True, at=episode.timestamp or None)

    def _relink_facts(self):
        """Point each live fact at the entities its words name ("about" edges)."""
        aliases = self.store.alias_map()
        self.store.delete_edges(ABOUT)
        if not aliases:
            return
        for memory in self.memories:
            for entity_id in match_aliases(memory.content, aliases):
                self.store.add_edge(memory.id, entity_id, ABOUT, at=memory.timestamp)

    # -- reconciling ---------------------------------------------------

    def _facts_for_reconcile(self, conversation_log: List[Dict]) -> List[Memory]:
        """
        The facts the sleep update is shown: all of them while they fit in
        reconcile_max_facts, otherwise the ones most related to this
        session. Recalled facts always come first; then facts about the
        session's entities; then by embedding similarity (or shared words
        without the model), with recency breaking ties. Shown oldest first.
        """
        facts = [m for m in self.memories if m.category in FACT_CATEGORIES]
        cap = self.settings.reconcile_max_facts
        if cap <= 0 or len(facts) <= cap:
            return facts

        recalled = {i for entry in conversation_log for i in entry.get('recalled', ())}
        about: Dict[str, Set[str]] = {}
        for src, dst, rel, _ in self.store.edges(ABOUT):
            about.setdefault(src, set()).add(dst)
        similarity = self._session_similarity(facts, conversation_log)
        session_words = _words(" ".join(f"{e.get('user_input', '')} {e.get('assistant_response', '')}"
                                        for e in conversation_log))
        now = datetime.now()

        def score(m: Memory) -> float:
            value = 10.0 if m.id in recalled else 0.0
            if about.get(m.id, set()) & self._session_entities:
                value += 2.0
            if similarity is not None:
                value += similarity.get(m.id, 0.0)
            else:
                words = _words(m.content)
                value += len(words & session_words) / max(len(words), 1)
            return value + 0.1 * self.strength_of(m, now) / max(m.salience, 0.01)

        chosen = {m.id for m in sorted(facts, key=score, reverse=True)[:cap]}
        print(f"🧠 Showing the sleep update {cap} of {len(facts)} facts, the ones most related to this session")
        return [m for m in facts if m.id in chosen]

    def _session_similarity(self, facts: List[Memory], conversation_log: List[Dict]) -> Optional[Dict[str, float]]:
        """Each fact's best cosine similarity to one of the user's turns, if the model is loaded."""
        if self.embedder is None:
            return None
        try:
            import numpy as np
            from core.recall import _content_hash
            model = getattr(self.embedder, 'model_name', 'unknown')
            stored = self.store.load_vectors(model)
            vectors, missing = {}, []
            for m in facts:
                known = stored.get(m.id)
                if known and known[0] == _content_hash(m):
                    vectors[m.id] = known[1]
                else:
                    missing.append(m)
            if missing:
                for m, v in zip(missing, self.embedder.embed([m.content for m in missing])):
                    vectors[m.id] = v
            turns = [e.get('user_input', '') for e in conversation_log if e.get('user_input')]
            if not turns:
                return None
            queries = self.embedder.embed(turns)
            ids = list(vectors)
            sims = np.vstack([vectors[i] for i in ids]) @ queries.T
            return dict(zip(ids, sims.max(axis=1).tolist()))
        except Exception as e:
            print(f"⚠️ Couldn't compare facts with the session by embedding: {e}")
            return None

    def _record_changes(self, applied: List[Dict], episodes: List[Episode]):
        """
        Salience, stability, validity and evidence for what the sleep
        update changed: a new fact takes its importance as salience and
        points at the episode and exchange it came from; an updated fact's
        valid_to closes when its replacement became true.
        """
        s = self.settings
        now = datetime.now().isoformat()

        def episode_for(index: Optional[int]) -> Optional[Episode]:
            if index is None:
                return None
            return next((e for e in episodes if e.first_line is not None
                         and e.first_line <= index <= e.last_line), None)

        for change in applied:
            new, targets, index = change['memory'], change['targets'], change['exchange']
            if new is not None:
                if new.importance_score is not None:
                    new.salience = new.importance_score
                elif targets:
                    new.salience = max(t.salience for t in targets)
                if targets:
                    new.stability = max(self.stability_of(t) for t in targets)
                    new.pinned = any(t.pinned for t in targets)
                if new.importance_score is not None and new.importance_score >= 0.8:
                    new.stability = max(new.stability or 0, s.important_stability_days)
                if index is not None:
                    new.valid_from = new.timestamp
                episode = episode_for(index)
                if episode is not None:
                    self.store.add_evidence(new.id, episode.id, index)
                for old in targets:
                    for episode_id, exchange in self.store.evidence_for(old.id):
                        self.store.add_evidence(new.id, episode_id, exchange)
                    self.store.add_edge(new.id, old.id, 'supersedes', at=new.timestamp)
            if change['op'] == 'update' and new is not None:
                for old in targets:
                    old.valid_to = new.valid_from or new.timestamp
            elif change['op'] == 'retire':
                for old in targets:
                    old.valid_to = old.valid_to or now

    def _log_recall(self, conversation_log: List[Dict], verdicts: List[Tuple[Memory, str]]):
        """What recall surfaced this session, and whether it was used."""
        use_of = {m.id: {'used': 1, 'ignored': 0, 'contradicted': -1}[use] for m, use in verdicts}
        rows = []
        for entry in conversation_log:
            scores = entry.get('recall_scores') or {}
            for memory_id in entry.get('recalled', ()):
                rows.append((entry.get('timestamp'), memory_id, scores.get(memory_id), use_of.get(memory_id)))
        if rows:
            self.store.log_recall(rows)
