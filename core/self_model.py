"""
Kazka's self-model (memory design, phase 3).

The character prompt (prompts/character_prompt.txt) is the fixed core and is
never edited. The self-model is the layer that grows on top of it: a short
"who I am" narrative, how Kazka feels right now, the traits and opinions her
memories show, how she sees the relationship with the user, and the threads
she means to pick up.

Each sleep rebuilds it from scratch, from the memories scored as shaping her
most (personality impact times current strength), never from last night's
text, so mistakes don't compound. The guards against drift:

- Evidence or nothing: every line cites the memories it rests on; a line
  that cites none is dropped.
- Two clocks: moods fade in days (mood_half_life_days); a trait counts as
  stable only with evidence from trait_min_days different days. Until then
  it's provisional: kept in self_model.md, left out of the prompt.
- Source tagging: what the user said about her counts at asserted_weight
  of what she was seen to do, and a trait resting only on that stays
  provisional.
- A judge call drops lines that contradict the character prompt or a pin.
- A drift alarm: if the lasting part of the new version is less than
  drift_threshold similar (by embedding) to the version live a week
  earlier, it's saved as proposed and the old one stays live until you
  accept it (utils/self_model.py).
- Every version is kept, with what changed and what was turned down. Pinned
  lines are yours: each rebuild carries them over untouched.

The live version is written to self_model.md, which you can read and edit:
a hand edit becomes a new version the next time memories load.

SelfModel and SelfItem are the document; SelfModelKeeper stores versions
and the file; SelfModelBuilder does the nightly rebuild.
"""

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from core.memory_manager import relative_time
from core.memory_store import LIVE, PAST, PROPOSED, REJECTED, ROLLED_BACK, MemoryStore

# Sections, in the order they're written
WHO_I_AM, RIGHT_NOW, TRAITS, RELATIONSHIP, OPEN_THREADS = \
    'who_i_am', 'right_now', 'traits', 'relationship', 'open_threads'
SECTIONS = ((WHO_I_AM, "Who I am"), (RIGHT_NOW, "Right now"), (TRAITS, "Traits and opinions"),
            (RELATIONSHIP, "The two of us"), (OPEN_THREADS, "Open threads"))
SECTION_TITLES = dict(SECTIONS)
LASTING_SECTIONS = (TRAITS, RELATIONSHIP)

# Line status
PINNED, STABLE, PROVISIONAL = 'pinned', 'stable', 'provisional'
INTENSITIES = ('mild', 'moderate', 'strong')

MAX_LINE_CHARS = 300
MAX_NARRATIVE_CHARS = 1200
CHARS_PER_TOKEN = 4

_HEADER_NOTE = ("<!-- Kazka's sense of herself, rebuilt from her memories at each sleep. "
                "Lines marked [pinned] are kept exactly as they are; change a line's [stable] or "
                "[provisional] to [pinned] to keep it. Other edits last until the next sleep. "
                "The note at the end of each line names the memories behind it. -->")


def _clean(text: str, limit: int = MAX_LINE_CHARS) -> str:
    text = " ".join(str(text or "").split())
    text = re.sub(r"^[-•*]\s*", "", text)
    if len(text) > limit:
        cut = text[:limit].rsplit(" ", 1)[0]
        text = cut.rstrip(",;:") + "…"
    return text


def _key(text: str) -> str:
    return " ".join(re.findall(r"\w+", (text or "").lower()))


def _day(timestamp: Optional[str]) -> Optional[date]:
    try:
        return datetime.fromisoformat(timestamp).date() if timestamp else None
    except (TypeError, ValueError):
        return None


def _age_days(timestamp: Optional[str], now: datetime) -> float:
    try:
        when = datetime.fromisoformat(timestamp)
    except (TypeError, ValueError):
        return 0.0
    if when.tzinfo is not None and now.tzinfo is None:
        now = now.astimezone(when.tzinfo)
    elif when.tzinfo is None and now.tzinfo is not None:
        when = when.replace(tzinfo=now.tzinfo)
    return max(0.0, (now - when).total_seconds() / 86400)


def _short_date(timestamp: Optional[str]) -> Optional[str]:
    day = _day(timestamp)
    return f"{day:%b} {day.day}" if day else None


# ----------------------------------------------------------------------
# The document
# ----------------------------------------------------------------------

@dataclass
class SelfItem:
    """One line of the self-model (or the narrative)."""
    section: str
    text: str
    status: str = PROVISIONAL
    cites: List[str] = field(default_factory=list)   # memory ids: episodes and facts
    intensity: Optional[str] = None                   # moods
    since: Optional[str] = None                       # moods: when the newest cited memory happened
    due: Optional[str] = None                         # open threads: YYYY-MM-DD

    @property
    def key(self) -> str:
        return f"{self.section}:{_key(self.text)}"

    @property
    def shown(self) -> bool:
        """Whether the line goes into the prompt: provisional traits don't."""
        return self.status != PROVISIONAL or self.section not in LASTING_SECTIONS

    def to_dict(self) -> Dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, [])}

    @classmethod
    def from_dict(cls, data: Dict) -> 'SelfItem':
        return cls(section=data['section'], text=data['text'], status=data.get('status', PROVISIONAL),
                   cites=list(data.get('cites') or ()), intensity=data.get('intensity'),
                   since=data.get('since'), due=data.get('due'))


@dataclass
class SelfModel:
    items: List[SelfItem] = field(default_factory=list)
    version: Optional[int] = None
    updated: Optional[str] = None

    def section(self, name: str) -> List[SelfItem]:
        return [i for i in self.items if i.section == name]

    @property
    def narrative(self) -> Optional[SelfItem]:
        return next(iter(self.section(WHO_I_AM)), None)

    def pins(self) -> List[SelfItem]:
        return [i for i in self.items if i.status == PINNED]

    def is_empty(self) -> bool:
        return not self.items

    def to_json(self) -> List[Dict]:
        return [i.to_dict() for i in self.items]

    @classmethod
    def from_json(cls, items: Iterable[Dict], version: Optional[int] = None,
                  updated: Optional[str] = None) -> 'SelfModel':
        return cls([SelfItem.from_dict(i) for i in items], version, updated)

    # -- for the system prompt -----------------------------------------

    def lasting_text(self) -> str:
        """The part that should change slowly: narrative, stable traits and the relationship."""
        parts = [self.narrative.text] if self.narrative else []
        parts += [i.text for i in self.items if i.section in LASTING_SECTIONS and i.shown]
        return "\n".join(parts)

    def to_prompt(self, now: Optional[datetime] = None, max_tokens: int = 400,
                  assistant_name: str = "you") -> str:
        """
        The self-model as it goes into the system prompt, after the
        character prompt: the narrative, each mood with its age and
        intensity, then the pinned and stable lines. Provisional traits and
        open threads stay out. Lines past the budget are left off.
        """
        now = now or datetime.now()
        budget = max(0, max_tokens) * CHARS_PER_TOKEN
        lines: List[str] = []

        def fits(text: str) -> bool:
            return sum(len(l) + 1 for l in lines) + len(text) + 1 <= budget

        narrative = self.narrative
        if narrative and narrative.text:
            text = narrative.text
            if not fits(text):
                text = _clean(text, max(budget // 2, 80))
            lines.append(text)

        moods = []
        for item in self.section(RIGHT_NOW):
            age = (relative_time(item.since, now) or "earlier today") if item.since else ""
            detail = ", ".join(x for x in (age, item.intensity) if x)
            moods.append(f"- {item.text}" + (f" ({detail})" if detail else ""))
        lasting = []
        for section in LASTING_SECTIONS:
            items = [i for i in self.section(section) if i.shown]
            items.sort(key=lambda i: i.status != PINNED)
            lasting += [f"- {i.text}" for i in items]

        for title, block in (("Right now:", moods), ("Who you've become:", lasting)):
            if not block:
                continue
            if not fits(title):
                break
            added = []
            for line in block:
                if fits("\n".join([title, *added, line])):
                    added.append(line)
            if added:
                lines.append("")
                lines.append(title)
                lines.extend(added)
        if not lines:
            return ""
        return ("\n=== WHO YOU ARE NOW ===\n"
                f"Your own notes on who you've become, rebuilt from your memories while you sleep. "
                f"They are yours, in your words. The character above always comes first; these add to it.\n"
                + "\n".join(lines) + "\n=== END WHO YOU ARE NOW ===\n")

    def open_threads(self, now: Optional[datetime] = None, days: int = 7) -> List[SelfItem]:
        """Threads with no date, due within `days`, or at most `days` overdue; soonest first."""
        today = (now or datetime.now()).date()
        result = []
        for item in self.section(OPEN_THREADS):
            due = _day(item.due) if item.due else None
            if due is None or abs((due - today).days) <= days:
                result.append(item)
        return sorted(result, key=lambda i: (i.due is None, i.due or ""))

    # -- self_model.md -------------------------------------------------

    def to_markdown(self, labels: Optional[Dict[str, str]] = None,
                    core: str = "prompts/character_prompt.txt") -> str:
        """
        The readable file. labels maps memory ids to a short date for the
        note after each line.
        """
        labels = labels or {}
        out = ["---", f"version: {self.version if self.version is not None else 'draft'}",
               f"updated: {(self.updated or datetime.now().isoformat())[:10]}",
               f"core: {core}   # the fixed anchor, never edited by sleep", "---", _HEADER_NOTE, ""]

        def note(item: SelfItem) -> str:
            parts = []
            dates = sorted({labels[c] for c in item.cites if labels.get(c)},
                           key=lambda d: datetime.strptime(d, "%b %d").timetuple()[1:3])
            if dates:
                parts.append(", ".join(dates))
            if item.since:
                parts.append(f"since: {item.since}")
            if item.cites:
                parts.append("ids: " + ", ".join(item.cites))
            return f" <!-- {'; '.join(parts)} -->" if parts else ""

        for section, title in SECTIONS:
            out.append(f"## {title}")
            items = self.section(section)
            if section == WHO_I_AM:
                for item in items:
                    out.append(item.text + note(item))
                if not items:
                    out.append("<!-- Written at the next sleep. -->")
            else:
                for item in items:
                    tags = [item.status] if section != OPEN_THREADS or item.status == PINNED else []
                    if section == RIGHT_NOW:
                        tags = [PINNED] if item.status == PINNED else []
                        tags.append(item.intensity or 'moderate')
                    if section == OPEN_THREADS:
                        tags.append(f"due {item.due}" if item.due else "open")
                    out.append(f"- [{', '.join(tags)}] {item.text}{note(item)}")
            out.append("")
        return "\n".join(out).rstrip() + "\n"

    @classmethod
    def from_markdown(cls, text: str) -> 'SelfModel':
        """
        Read self_model.md back, hand edits included. A list line is
        "- [tags] text <!-- note -->"; an untagged line is provisional
        (an untagged thread is open). Text outside the known sections is
        ignored.
        """
        model = cls()
        body = text
        if body.startswith("---"):
            end = body.find("\n---", 3)
            if end != -1:
                front = body[3:end]
                match = re.search(r"^version:\s*(\d+)", front, re.M)
                if match:
                    model.version = int(match.group(1))
                body = body[end + 4:]
        titles = {title.lower(): name for name, title in SECTIONS}
        section = None
        narrative: List[str] = []
        narrative_cites: List[str] = []

        def parse_note(note: str) -> Tuple[List[str], Optional[str]]:
            cites, since = [], None
            for part in note.split(";"):
                part = part.strip()
                if part.startswith("ids:"):
                    cites = [c.strip() for c in part[4:].split(",") if c.strip()]
                elif part.startswith("since:"):
                    since = part[6:].strip() or None
            return cites, since

        for raw in body.splitlines():
            line = raw.strip()
            heading = re.match(r"^#{1,6}\s+(.*)$", line)
            if heading:
                section = titles.get(heading.group(1).strip().lower())
                continue
            if section is None or not line:
                continue
            note = ""
            match = re.search(r"<!--(.*?)-->\s*$", line)
            if match:
                note = match.group(1)
                line = line[:match.start()].rstrip()
            cites, since = parse_note(note)
            if section == WHO_I_AM:
                if line:
                    narrative.append(line)
                narrative_cites += [c for c in cites if c not in narrative_cites]
                continue
            match = re.match(r"^[-*•]\s*(?:\[([^\]]*)\])?\s*(.*)$", line)
            if not match or not match.group(2).strip():
                continue
            tags = [t.strip().lower() for t in (match.group(1) or "").split(",") if t.strip()]
            item = SelfItem(section=section, text=_clean(match.group(2)), cites=cites, since=since)
            item.status = PINNED if PINNED in tags else STABLE if STABLE in tags else PROVISIONAL
            if section == RIGHT_NOW:
                item.intensity = next((t for t in tags if t in INTENSITIES), 'moderate')
                if item.status != PINNED:
                    item.status = STABLE
            elif section == OPEN_THREADS:
                due = next((t[4:].strip() for t in tags if t.startswith("due ")), None)
                item.due = due if _day(due) else None
                if item.status != PINNED:
                    item.status = STABLE
            model.items.append(item)
        if narrative:
            model.items.insert(0, SelfItem(WHO_I_AM, _clean(" ".join(narrative), MAX_NARRATIVE_CHARS),
                                           STABLE, narrative_cites))
        return model


def diff_models(old: Optional[SelfModel], new: SelfModel) -> Dict:
    """Lines added and removed between two versions, by section and wording."""
    old_items = {i.key: i for i in (old.items if old else [])}
    new_items = {i.key: i for i in new.items}
    return {
        'added': [{'section': i.section, 'text': i.text} for k, i in new_items.items() if k not in old_items],
        'removed': [{'section': i.section, 'text': i.text} for k, i in old_items.items() if k not in new_items],
        'kept': sum(1 for k in new_items if k in old_items),
    }


# ----------------------------------------------------------------------
# Versions and the file
# ----------------------------------------------------------------------

class SelfModelKeeper:
    """Stores self-model versions in the memory store and keeps self_model.md in step with the live one."""

    def __init__(self, store: MemoryStore, file_path: str, core_file: str = "prompts/character_prompt.txt"):
        self.store = store
        self.file_path = file_path
        self.core_file = core_file

    # -- reading -------------------------------------------------------

    @staticmethod
    def _model(row: Optional[Dict]) -> Optional[SelfModel]:
        if row is None:
            return None
        return SelfModel.from_json(json.loads(row['items'] or '[]'), row['version'], row['created_at'])

    def live(self) -> Optional[SelfModel]:
        return self._model(self.store.self_version())

    def get(self, version: int) -> Optional[SelfModel]:
        return self._model(self.store.self_version(version))

    def live_at(self, when: datetime) -> Optional[SelfModel]:
        return self._model(self.store.live_self_version_at(when.isoformat()))

    def has_versions(self) -> bool:
        return bool(self.store._query("SELECT 1 FROM self_version LIMIT 1"))

    # -- writing -------------------------------------------------------

    def labels(self, ids: Iterable[str]) -> Dict[str, str]:
        """Short dates for memory ids, for the notes in self_model.md."""
        ids = list(dict.fromkeys(ids))
        result = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            marks = ", ".join("?" * len(chunk))
            for row in self.store._query(
                    f"SELECT id, COALESCE(ended_at, started_at) AS at FROM episode WHERE id IN ({marks}) "
                    f"UNION ALL SELECT id, recorded_at AS at FROM fact WHERE id IN ({marks})", chunk + chunk):
                label = _short_date(row['at'])
                if label:
                    result[row['id']] = label
        return result

    def render(self, model: SelfModel) -> str:
        return model.to_markdown(self.labels(c for i in model.items for c in i.cites), self.core_file)

    def save(self, model: SelfModel, diff: Dict, status: str, now: Optional[datetime] = None,
             previous_status: str = PAST) -> int:
        """
        Store a new version. A live one replaces the live version (which
        gets previous_status) and is written to self_model.md.
        """
        now = now or datetime.now()
        with self.store.transaction():
            rows = self.store._query("SELECT MAX(version) AS v FROM self_version")
            model.version = (rows[0]['v'] or 0) + 1
            model.updated = now.isoformat()
            body = self.render(model)
            version = self.store.add_self_version(body, model.to_json(), diff, status, now.isoformat())
            if status == LIVE:
                self.store.make_live(version, now.isoformat(), previous_status)
        if status == LIVE:
            self.write_file(body)
        return version

    def write_file(self, body: Optional[str] = None):
        """Write the live version to self_model.md (atomically)."""
        if body is None:
            row = self.store.self_version()
            if row is None:
                return
            body = row['body']
        directory = os.path.dirname(os.path.abspath(self.file_path))
        os.makedirs(directory, exist_ok=True)
        temp = f"{self.file_path}.tmp"
        with open(temp, 'w', encoding='utf-8') as f:
            f.write(body)
        os.replace(temp, self.file_path)

    def sync_file(self, now: Optional[datetime] = None) -> Optional[int]:
        """
        Make a hand edit of self_model.md the live version, or write the
        file if it's missing.

        Returns:
            The new version's number if the file had been edited
        """
        row = self.store.self_version()
        if row is None:
            return None
        if not os.path.exists(self.file_path):
            self.write_file(row['body'])
            return None
        with open(self.file_path, encoding='utf-8') as f:
            text = f.read()
        if text.strip() == (row['body'] or "").strip():
            return None
        edited = SelfModel.from_markdown(text)
        live = self._model(row)
        if edited.is_empty() and not live.is_empty():
            print(f"⚠️ {self.file_path} has no lines Kazka can read; leaving the live self-model as it is")
            return None
        diff = diff_models(live, edited)
        diff['edited_by_hand'] = True
        version = self.save(edited, diff, LIVE, now)
        print(f"🪞 {self.file_path} was edited by hand; saved it as self-model version {version}")
        return version

    def seed(self, self_facts: List, now: Optional[datetime] = None) -> Optional[int]:
        """
        The first version: self_model.md if you've written one, otherwise
        Kazka's existing self_fact memories as stable lines. Nothing when
        there's neither.
        """
        if os.path.exists(self.file_path):
            with open(self.file_path, encoding='utf-8') as f:
                model = SelfModel.from_markdown(f.read())
            if not model.is_empty():
                return self.save(model, {**diff_models(None, model), 'seeded_from': self.file_path}, LIVE, now)
        items = [SelfItem(TRAITS, _clean(m.content), STABLE, [m.id]) for m in self_facts if m.content]
        if not items:
            return None
        model = SelfModel(items)
        return self.save(model, {**diff_models(None, model), 'seeded_from': 'self_fact memories'}, LIVE, now)

    # -- by hand (utils/self_model.py) ---------------------------------

    def _change_live(self, change: Callable[[SelfModel], Dict], now: Optional[datetime] = None) -> int:
        live = self.live()
        if live is None:
            raise ValueError("there is no live self-model yet")
        before = SelfModel.from_json(live.to_json())
        diff = change(live)
        return self.save(live, {**diff_models(before, live), **diff}, LIVE, now)

    def find_line(self, model: SelfModel, text: str) -> SelfItem:
        wanted = _key(text)
        matches = [i for i in model.items if i.section != WHO_I_AM and wanted and wanted in _key(i.text)]
        exact = [i for i in matches if _key(i.text) == wanted]
        if len(exact) == 1:
            return exact[0]
        if len(matches) != 1:
            raise ValueError(f"{len(matches)} lines match {text!r}; give more of the line")
        return matches[0]

    def pin(self, text: str, pinned: bool = True, now: Optional[datetime] = None) -> int:
        """Pin (or unpin) the live line containing this text, as a new version."""
        def change(model: SelfModel) -> Dict:
            item = self.find_line(model, text)
            if pinned:
                item.status = PINNED
            else:
                item.status = STABLE if item.section != TRAITS or item.cites else PROVISIONAL
            return {'pinned' if pinned else 'unpinned': item.text}
        return self._change_live(change, now)

    def rollback(self, version: int, now: Optional[datetime] = None) -> int:
        """Make an earlier version's lines live again, as a new version."""
        old = self.get(version)
        if old is None:
            raise ValueError(f"there is no version {version}")
        live = self.live()
        model = SelfModel.from_json(old.to_json())
        return self.save(model, {**diff_models(live, model), 'rolled_back_to': version}, LIVE, now,
                         previous_status=ROLLED_BACK)

    def accept(self, version: int, now: Optional[datetime] = None) -> int:
        """Make a proposed version live."""
        row = self.store.self_version(version)
        if row is None or row['status'] != PROPOSED:
            raise ValueError(f"version {version} isn't waiting to be accepted")
        self.store.make_live(version, (now or datetime.now()).isoformat())
        self.write_file(row['body'])
        return version

    def reject(self, version: int):
        row = self.store.self_version(version)
        if row is None or row['status'] != PROPOSED:
            raise ValueError(f"version {version} isn't waiting to be accepted")
        self.store.set_self_version_status(version, REJECTED)


# ----------------------------------------------------------------------
# The nightly rebuild
# ----------------------------------------------------------------------

@dataclass
class Candidate:
    """A memory the rebuild may draw on."""
    code: str
    memory_id: str
    kind: str            # episode | fact
    text: str
    when: Optional[str]
    impact: float
    impact_kind: str     # mood | trait
    source: str          # observed | asserted
    score: float
    established: bool = False   # a self_fact memory from before the self-model existed


class SelfModelBuilder:
    """
    Rebuilds the self-model during sleep. Works on a SqliteMemoryManager:
    its episodes, facts, strength and task LLM.
    """

    def __init__(self, manager, settings, keeper: SelfModelKeeper,
                 core_prompt: Callable[[], str], assistant_name: str = "Kazka"):
        self.manager = manager
        self.settings = settings
        self.keeper = keeper
        self.core_prompt = core_prompt
        self.assistant_name = assistant_name

    # -- choosing memories ---------------------------------------------

    def candidates(self, now: Optional[datetime] = None) -> List[Candidate]:
        """
        The memories that shape Kazka most right now, at most max_memories,
        oldest first and coded p1, p2, ...: episodes with a personality
        impact, and her self_fact memories. A mood scores impact x salience
        halved every mood_half_life_days; anything else impact x its
        current strength. What the user only said about her counts at
        asserted_weight.
        """
        s = self.settings
        now = now or datetime.now()
        seeded_at = self.manager.store.get_meta('self_model_seeded_at') or ""
        found: List[Candidate] = []
        for episode in self.manager.episodes:
            if episode.state == 'archived' or not episode.personality_impact:
                continue
            kind = 'mood' if episode.impact_kind == 'mood' else 'trait'
            source = 'asserted' if episode.impact_source == 'asserted' else 'observed'
            view = self.manager._episode_views.get(episode.id)
            if kind == 'mood':
                fade = 0.5 ** (_age_days(episode.timestamp, now) / max(s.mood_half_life_days, 1e-6))
                score = episode.personality_impact * episode.salience * fade
            else:
                strength = self.manager.strength_of(view, now) if view else episode.salience
                score = episode.personality_impact * strength
            if source == 'asserted':
                score *= s.asserted_weight
            found.append(Candidate("", episode.id, 'episode', episode.text, episode.timestamp,
                                   episode.personality_impact, kind, source, score))
        for memory in self.manager.memories:
            if memory.category != 'self_fact':
                continue
            score = 0.5 * self.manager.strength_of(memory, now)
            found.append(Candidate("", memory.id, 'fact', memory.content, memory.timestamp, 0.5, 'trait',
                                   'observed', score,
                                   established=bool(seeded_at) and (memory.timestamp or "") <= seeded_at))
        found = [c for c in found if c.score >= s.min_score]
        found.sort(key=lambda c: c.score, reverse=True)
        chosen = sorted(found[:max(0, s.max_memories)], key=lambda c: (c.when or "", c.memory_id))
        for number, candidate in enumerate(chosen, start=1):
            candidate.code = f"p{number}"
        return chosen

    def _candidates_text(self, candidates: List[Candidate], now: datetime) -> str:
        lines = []
        for c in candidates:
            when = _short_date(c.when) or "date unknown"
            ago = relative_time(c.when, now) if c.when else ""
            what = "memory about herself" if c.kind == 'fact' else "episode"
            tags = [what, f"{when}" + (f", {ago}" if ago else ""), c.impact_kind, f"impact {c.impact:.1f}",
                    "the user said so" if c.source == 'asserted' else "how she behaved"]
            if c.established:
                tags.append("long held")
            lines.append(f"{c.code} [{' · '.join(tags)}]: {c.text}")
        return "\n".join(lines)

    @staticmethod
    def _pins_text(pins: List[SelfItem]) -> str:
        return "\n".join(f"- ({SECTION_TITLES[p.section]}) {p.text}" for p in pins) or "(none)"

    # -- the rebuild ---------------------------------------------------

    def rebuild(self, now: Optional[datetime] = None) -> Optional[Tuple[int, str]]:
        """
        Write a new version from the scored memories, check it, and save it.

        Returns:
            (version, status), or None when nothing was saved (no memories
            to build from, or the LLM gave no usable answer)
        """
        now = now or datetime.now()
        s = self.settings
        live = self.keeper.live()
        pins = live.pins() if live else []
        candidates = self.candidates(now)
        if not candidates:
            print("🪞 No memories shape Kazka strongly enough to rebuild her self-model; keeping it as it is")
            return None

        prompt = self.manager.prompts['self_reflection'] \
            .replace("{assistant_name}", self.assistant_name) \
            .replace("{today}", f"{now:%A %Y-%m-%d}") \
            .replace("{pinned}", self._pins_text(pins)) \
            .replace("{memories}", self._candidates_text(candidates, now))
        print(f"🪞 Rebuilding the self-model from {len(candidates)} memories...")
        response = self.manager.llm.query_chat_for_task(prompt)
        result = self.manager._parse_json_object(self.manager._remove_thinking_blocks(response or ""))
        if not isinstance(result, dict):
            print("⚠️ The self-model rebuild gave no usable answer; keeping the live version")
            return None

        model, dropped = self._read_answer(result, candidates, pins, now)
        rejected: List[Dict] = []
        judged = True
        if s.judge and any(i.status != PINNED for i in model.items):
            judged, rejected = self._judge(model, pins, live, now)
            if rejected:
                rejected_keys = {r['key'] for r in rejected}
                model.items = [i for i in model.items if i.key not in rejected_keys]
                for r in rejected:
                    print(f"🪞 Judge turned down: {r['text']} ({r['reason']})")
        for d in dropped:
            print(f"🪞 Dropped: {d['text']} ({d['reason']})")

        similarity = self._drift(model, live, now)
        diff = diff_models(live, model)
        diff.update({'memories': len(candidates), 'dropped': dropped,
                     'rejected': [{k: v for k, v in r.items() if k != 'key'} for r in rejected]})
        if similarity is not None:
            diff['similarity_to_last_week'] = round(similarity, 3)
        status = LIVE
        if not judged:
            status = PROPOSED
            diff['held_because'] = "the judge gave no usable answer"
        elif similarity is not None and similarity < s.drift_threshold:
            status = PROPOSED
            diff['held_because'] = (f"it is only {similarity:.2f} similar to last week's version "
                                    f"(below {s.drift_threshold})")
        elif not any(i.status != PINNED for i in model.items):
            status = PROPOSED
            diff['held_because'] = "every new line was dropped or turned down"
        version = self.keeper.save(model, diff, status, now)
        if status == LIVE:
            print(f"🪞 Self-model version {version} is live: {len(diff['added'])} lines added, "
                  f"{len(diff['removed'])} removed, {diff['kept']} kept")
        else:
            print(f"⚠️ Self-model version {version} was saved as proposed, not used, because "
                  f"{diff['held_because']}. Run python -m utils.self_model history to look at it.")
        return version, status

    def _read_answer(self, result: Dict, candidates: List[Candidate], pins: List[SelfItem],
                     now: datetime) -> Tuple[SelfModel, List[Dict]]:
        """The answer as a model: lines checked for evidence and given their status."""
        s = self.settings
        by_code = {c.code: c for c in candidates}
        dropped: List[Dict] = []
        items: List[SelfItem] = []
        seen = {p.key for p in pins}

        def cited(entry: Dict) -> List[Candidate]:
            codes = entry.get('cites') or entry.get('memories') or []
            if isinstance(codes, (str, int)):
                codes = [codes]
            result = []
            for code in codes:
                code = str(code).strip().lower()
                code = code if code.startswith('p') else f"p{code}"
                if code in by_code and by_code[code] not in result:
                    result.append(by_code[code])
            return result

        def entries(name: str) -> List[Dict]:
            value = result.get(name)
            if isinstance(value, dict):
                value = [value]
            if not isinstance(value, list):
                return []
            return [e if isinstance(e, dict) else {'text': e} for e in value if isinstance(e, (dict, str))]

        for section, _ in SECTIONS:
            for entry in entries(section)[:1 if section == WHO_I_AM else 12]:
                text = _clean(entry.get('text'), MAX_NARRATIVE_CHARS if section == WHO_I_AM else MAX_LINE_CHARS)
                if not text:
                    continue
                cites = cited(entry)
                if not cites:
                    dropped.append({'section': section, 'text': text, 'reason': "cites no memory"})
                    continue
                item = SelfItem(section, text, STABLE, [c.memory_id for c in cites])
                if section == RIGHT_NOW:
                    moods = [c for c in cites if c.impact_kind == 'mood']
                    if not moods:
                        dropped.append({'section': section, 'text': text,
                                        'reason': "a mood needs a recent memory behind it"})
                        continue
                    newest = max(moods, key=lambda c: c.when or "")
                    item.since = newest.when
                    intensity = str(entry.get('intensity') or "").lower()
                    if intensity not in INTENSITIES:
                        top = max(c.score for c in moods)
                        intensity = 'strong' if top >= 0.4 else 'moderate' if top >= 0.2 else 'mild'
                    item.intensity = intensity
                elif section in LASTING_SECTIONS:
                    observed_days = {_day(c.when) for c in cites if c.source == 'observed' and _day(c.when)}
                    if any(c.established for c in cites) or len(observed_days) >= max(1, s.trait_min_days):
                        item.status = STABLE
                    else:
                        item.status = PROVISIONAL
                elif section == OPEN_THREADS:
                    due = entry.get('due')
                    item.due = due if isinstance(due, str) and _day(due) else None
                if item.key in seen:
                    continue
                seen.add(item.key)
                items.append(item)

        # Pins are carried over untouched, in their sections
        for pin in pins:
            items.append(SelfItem.from_dict(pin.to_dict()))
        order = {name: n for n, (name, _) in enumerate(SECTIONS)}
        items.sort(key=lambda i: order[i.section])
        return SelfModel(items), dropped

    def _judge(self, model: SelfModel, pins: List[SelfItem], live: Optional[SelfModel],
               now: datetime) -> Tuple[bool, List[Dict]]:
        """
        Ask whether any new line contradicts the character prompt or a pin.

        Returns:
            (whether the judge answered, the lines it turned down with reasons)
        """
        checked = [i for i in model.items if i.status != PINNED]
        numbered = {f"L{n}": i for n, i in enumerate(checked, start=1)}
        lines = "\n".join(f"{code} ({SECTION_TITLES[i.section]}): {i.text}" for code, i in numbered.items())
        previous = live.to_prompt(now, max_tokens=10 ** 6) if live else ""
        prompt = self.manager.prompts['self_judge'] \
            .replace("{assistant_name}", self.assistant_name) \
            .replace("{core}", self.core_prompt() or "(empty)") \
            .replace("{pinned}", self._pins_text(pins)) \
            .replace("{previous}", previous.strip() or "(none yet)") \
            .replace("{lines}", lines)
        response = self.manager.llm.query_chat_for_task(prompt)
        result = self.manager._parse_json_object(self.manager._remove_thinking_blocks(response or ""))
        if not isinstance(result, dict) or not isinstance(result.get('rejected', []), list):
            print("⚠️ The self-model judge gave no usable answer")
            return False, []
        rejected = []
        for entry in result.get('rejected', []):
            if not isinstance(entry, dict):
                continue
            code = str(entry.get('line', '')).strip().upper()
            code = code if code.startswith('L') else f"L{code}"
            item = numbered.get(code)
            if item is None or any(r['key'] == item.key for r in rejected):
                continue
            rejected.append({'key': item.key, 'section': item.section, 'text': item.text,
                             'reason': _clean(entry.get('reason') or "contradicts the core or a pin", 200)})
        return True, rejected

    def _drift(self, model: SelfModel, live: Optional[SelfModel], now: datetime) -> Optional[float]:
        """
        Similarity of the lasting part to the version live drift_days ago
        (or the live one, if the self-model is younger), by embedding.
        None when there's nothing to compare or no embedding model.
        """
        reference = self.keeper.live_at(now - timedelta(days=self.settings.drift_days)) or live
        old, new = (reference.lasting_text() if reference else ""), model.lasting_text()
        if not old.strip() or not new.strip():
            return None
        embedder = self.manager.self_model_embedder()
        if embedder is None:
            print("⚠️ No embedding model, so the self-model's drift alarm is off for this sleep")
            return None
        try:
            vectors = np.asarray(embedder.embed([old, new]), dtype=np.float32)
            a, b = vectors[0], vectors[1]
            denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
            return float(a @ b) / denominator if denominator else None
        except Exception as e:
            print(f"⚠️ Couldn't compare the self-model with last week's: {e}")
            return None
