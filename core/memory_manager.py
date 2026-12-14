"""
Memory Management module for persistent conversation context.
Handles memory extraction, ranking, summarization, and injection into system prompts.
"""

import json
import re
import uuid
import os
import shutil
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict, fields
from core.config import config
from core.llm_interface import LLMInterface, HistoryMessage
from core.anthropic_llm_interface import AnthropicLLMInterface


# Categories the extractor may write. 'conversation' holds session summaries,
# which sleep writes itself and the extractor never edits.
FACT_CATEGORIES = ('user_fact', 'preference', 'event', 'project', 'self_fact')


def relative_time(timestamp: str, now: Optional[datetime] = None) -> str:
    """
    Calculate a human-readable relative time string.

    Args:
        timestamp: ISO format timestamp string
        now: The time to measure from (default: the current time)

    Returns:
        Bare, human-readable relative time with no surrounding punctuation
        (e.g., "2 days ago", "last week"). Empty string for same-day or
        unparseable timestamps; callers supply their own wording for that
        case (e.g. "less than a day ago").
    """
    try:
        memory_time = datetime.fromisoformat(timestamp)
        if now is None:
            now = datetime.now(memory_time.tzinfo)  # Preserve timezone if present
        elif memory_time.tzinfo is None and now.tzinfo is not None:
            now = now.astimezone().replace(tzinfo=None)  # Naive times are local
        elif memory_time.tzinfo is not None and now.tzinfo is None:
            now = now.astimezone(memory_time.tzinfo)

        delta = now - memory_time

        # Handle future timestamps (shouldn't happen, but handle gracefully)
        if delta.total_seconds() < 0:
            return ""

        days = delta.days
        if days == 0:
            return ""  # Same day; caller supplies its own wording
        elif days == 1:
            return "yesterday"
        elif days < 7:
            return f"{days} days ago"
        elif days < 14:
            return "last week"
        elif days < 30:
            weeks = days // 7
            return f"{weeks} week{'s' if weeks > 1 else ''} ago"
        elif days < 60:
            return "last month"
        else:
            months = days // 30
            return f"{months} month{'s' if months > 1 else ''} ago"

    except Exception as e:
        print(f"⚠️ Failed to parse timestamp {timestamp}: {e}")
        return ""


@dataclass
class Memory:
    """Represents a single memory entry."""
    id: str
    content: str
    category: str  # 'user_fact', 'preference', 'event', 'project', 'conversation', 'self_fact'
    timestamp: str  # When the fact was observed: the time of the exchange it came from
    importance_score: Optional[float] = None
    access_count: int = 0
    source: Optional[str] = None  # "<log file>:<line>" of the source exchange, or "<log file>" for summaries
    last_recalled: Optional[str] = None  # When a per-turn recall of this memory was last used

    # Used by the SQLite store ([memory] backend = "sqlite"); the JSON file
    # leaves them out while they hold their defaults.
    valid_from: Optional[str] = None  # When it became true in the world, when known
    valid_to: Optional[str] = None    # When it stopped being true (set when updated)
    salience: float = 0.5             # 0..1, how much it matters; scales its strength
    stability: Optional[float] = None  # Days; how slowly it fades. None = the default
    pinned: bool = False              # Never fades
    state: str = 'active'             # active | faded (archived ones carry archived_at)

    # Set only on archived memories
    archived_at: Optional[str] = None
    archived_reason: Optional[str] = None
    superseded_by: Optional[str] = None  # id of the memory that replaced this one

    def __post_init__(self):
        if not self.id:
            self.id = str(uuid.uuid4())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Memory':
        """Build a Memory from saved data, ignoring fields this version doesn't know."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def to_json(self) -> Dict[str, Any]:
        """The memory as saved in the JSON file, without store-only fields left at their defaults."""
        data = asdict(self)
        for name, default in STORE_FIELD_DEFAULTS.items():
            if data.get(name) == default:
                del data[name]
        return data


# Store-only fields and their defaults; to_json() leaves them out when unset
STORE_FIELD_DEFAULTS = {
    'valid_from': None, 'valid_to': None, 'salience': 0.5, 'stability': None,
    'pinned': False, 'state': 'active',
}


def create_memory_manager(settings=None) -> 'MemoryManager':
    """
    The memory manager for [memory] backend: the JSON file ("json", the
    default) or the SQLite store ("sqlite", core/sqlite_memory.py).
    """
    settings = settings or config.memory
    backend = (settings.backend or "json").lower()
    if backend == "sqlite":
        from core.sqlite_memory import SqliteMemoryManager
        return SqliteMemoryManager(settings.db_path, import_from=settings.file_path)
    if backend != "json":
        print(f"⚠️ Unknown [memory] backend {settings.backend!r}; using the JSON file")
    return MemoryManager(settings.file_path)


class MemoryManager:
    """
    Manages persistent memory for the voice assistant using LLM-based extraction and ranking.

    This class handles:
    - Extracting memories from conversations
    - Ranking memories by importance using LLM
    - Summarizing and compacting memories
    - Injecting relevant memories into system prompts
    """

    def __init__(self, memory_file: str = "assistant_memories.json"):
        """
        Initialize memory manager.

        Args:
            memory_file: Path to the memory storage file
        """
        self.memory_file = memory_file

        # Memory storage
        self.memories: List[Memory] = []  # Active memories, injected into the prompt
        self.archived: List[Memory] = []  # Superseded, retired or culled; kept, never injected

        # Directories for conversation logs and memory backups (from config)
        # Set to None in settings to disable either independently
        self.log_dir = config.memory.conversation_log_dir
        self.backup_dir = config.memory.memory_backup_dir

        # Load prompts from files
        self.prompts = self._load_prompts()

        # Dedicated LLM client for background tasks, initialized with the
        # task system prompt so we never need to swap prompts at runtime.
        task_system_prompt = config.assistant.get_task_system_prompt()
        if config.network.api_type.lower() == "anthropic":
            self.llm = AnthropicLLMInterface(system_prompt=task_system_prompt)
        else:
            self.llm = LLMInterface(system_prompt=task_system_prompt)

    def _load_prompts(self) -> Dict[str, str]:
        """
        Load all prompts from files.

        Returns:
            Dictionary mapping prompt names to their content
        """
        prompts = {}


        prompt_files = {
            'memory_extraction': 'memory_extraction',
            'memory_ranking': 'memory_ranking',
            'conversation_summarization': 'conversation_summarization',
            'memory_summarization': 'memory_summarization'
        }

        for prompt_name, file_name in prompt_files.items():
            try:
                prompt_path = config.memory.get_prompt_file(file_name)
                with open(prompt_path, 'r', encoding='utf-8') as f:
                    prompts[prompt_name] = f.read().strip()
                print(f"📝 Loaded prompt: {prompt_name}")
            except Exception as e:
                print(f"⚠️ Failed to load prompt {prompt_name}: {e}")
                raise

        return prompts

    def _remove_thinking_blocks(self, text: str) -> str:
        """
        Remove thinking blocks from LLM responses.

        Some models (especially in thinking mode) include <thinking>...</thinking>
        blocks in their responses. This removes them to clean up the output.

        Args:
            text: Response text that may contain thinking blocks

        Returns:
            Cleaned text with thinking blocks removed
        """
        if not text:
            return text

        # Remove <thinking>...</thinking> blocks (with or without newlines)
        pattern = r'<thinking>.*?</thinking>'
        cleaned = re.sub(pattern, '', text, flags=re.DOTALL)

        # Clean up any extra whitespace
        cleaned = cleaned.strip()

        return cleaned

    def load_memories(self):
        """Load existing memories from file."""
        try:
            if hasattr(self, 'memory_file'):
                with open(self.memory_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.memories = [Memory.from_dict(d) for d in data.get('memories', [])]
                    self.archived = [Memory.from_dict(d) for d in data.get('archived', [])]
                print(f"🧠 Loaded {len(self.memories)} existing memories ({len(self.archived)} archived)")
            else:
                print("⚠️ No memory file path set, starting with empty memory")
                self.memories = []
                self.archived = []
        except FileNotFoundError:
            print("📝 No existing memories found. Starting fresh!")
            self.memories = []
            self.archived = []
        except Exception as e:
            print(f"❌ Error loading memories: {e}")
            self.memories = []
            self.archived = []

    @staticmethod
    def derive_conversation_log(history: List[HistoryMessage]) -> List[Dict]:
        """
        Derive a list of user/assistant exchange pairs from raw LLM history.

        Walks the message list, grouping consecutive entries into turns
        delimited by user messages and system wake notifications. Each
        emitted entry has:
            - user_input: text of the user message starting the turn
            - assistant_response: concatenated text from any assistant messages
              in the turn (tool calls and tool results are skipped)
            - timestamp: timestamp of the user message starting the turn
            - recalled: ids of memories recalled for the turn, when there were any

        Args:
            history: LLM conversation history as a list of HistoryMessage

        Returns:
            List of {user_input, assistant_response, timestamp} dicts
        """
        log: List[Dict] = []
        current: Optional[Dict] = None
        assistant_parts: List[str] = []

        def flush():
            if current is not None:
                current["assistant_response"] = " ".join(assistant_parts)
                log.append(current)

        for msg in history:
            # Turn boundary: a user message, or a system-injected wake message.
            is_user_turn = msg.role == "user"
            is_system_wake = msg.role == "system"

            if is_user_turn or is_system_wake:
                flush()
                current = {
                    "user_input": msg.extract_text() if is_user_turn else "",
                    "assistant_response": "",
                    "timestamp": msg.timestamp,
                }
                recalled = [item.get("id") for item in (msg.recall or ()) if item.get("id")]
                if recalled:
                    current["recalled"] = recalled
                    scores = {item["id"]: item["score"] for item in msg.recall
                              if item.get("id") and isinstance(item.get("score"), (int, float))}
                    if scores:
                        current["recall_scores"] = scores
                assistant_parts = []
                continue

            # Assistant text accumulates into the current turn.
            if msg.role == "assistant" and current is not None:
                text = msg.extract_text()
                if text:
                    assistant_parts.append(text)

            # Tool messages are skipped — they belong to the in-flight turn
            # but aren't part of the user-facing exchange.

        flush()
        return log

    @staticmethod
    def _parse_json_object(response: str) -> Optional[Dict]:
        """
        Parse a JSON object out of an LLM response that may wrap it in a
        code fence or stray text.

        Returns:
            The parsed object, or None if no JSON object could be parsed
        """
        if not response:
            return None

        if "```json" in response:
            start = response.find("```json") + 7
            end = response.find("```", start)
            response = response[start:end]
        elif "```" in response:
            start = response.find("```") + 3
            end = response.find("```", start)
            response = response[start:end]
        else:
            start = response.find('{')
            end = response.rfind('}') + 1
            if start != -1 and end > start:
                response = response[start:end]

        response = response.strip()
        try:
            result = json.loads(response)
        except json.JSONDecodeError as e:
            print(f"⚠️ JSON parsing failed: {e}")
            print(f"Response was: '{response[:500]}'")
            return None

        return result if isinstance(result, dict) else None

    @staticmethod
    def _format_exchange_time(timestamp: Optional[str]) -> str:
        """Format an exchange timestamp like "Sat 2026-11-28 14:03", or "" if unparseable."""
        try:
            return datetime.fromisoformat(timestamp).strftime("%a %Y-%m-%d %H:%M")
        except (TypeError, ValueError):
            return ""

    def _format_numbered_conversation(self, conversation_log: List[Dict],
                                      id_to_code: Optional[Dict[str, str]] = None) -> str:
        """
        Format exchanges as e1, e2, ... with their times, so operations can
        cite them. Memories recalled for an exchange are listed by code
        between the user's words and the reply.
        """
        lines = []
        for number, entry in enumerate(conversation_log, start=1):
            when = self._format_exchange_time(entry.get('timestamp'))
            lines.append(f"[e{number}] ({when})" if when else f"[e{number}]")
            lines.append(f"User: {entry['user_input']}")
            codes = [id_to_code[i] for i in entry.get('recalled', ()) if id_to_code and i in id_to_code]
            if codes:
                lines.append(f"(Recalled for {config.assistant.name} before replying: {', '.join(codes)})")
            lines.append(f"{config.assistant.name}: {entry.get('assistant_response', '')}")
            lines.append("")  # Empty line for readability
        return "\n".join(lines)

    def _find_memory(self, memory_id: str) -> Optional[Memory]:
        """An active or archived memory by id."""
        for memory in self.memories:
            if memory.id == memory_id:
                return memory
        for memory in self.archived:
            if memory.id == memory_id:
                return memory
        return None

    def recallable_memories(self) -> List[Memory]:
        """
        Memories per-turn recall may bring up: every active memory, plus
        archived ones culled only for being over a category limit (still
        true, just pushed out of the memory bank).
        """
        from core.recall import is_recallable
        return list(self.memories) + [m for m in self.archived if is_recallable(m, archived=True)]

    def _facts_for_reconcile(self, conversation_log: List[Dict]) -> List[Memory]:
        """The fact memories shown to the extractor: all of them, here."""
        return [m for m in self.memories if m.category in FACT_CATEGORIES]

    def _extract_from_conversation_log(self, conversation_log: List[Dict]) \
            -> Tuple[List[Dict], Dict[str, Memory], List[Dict], Dict[str, Memory]]:
        """
        Ask the LLM how a conversation should change the memory bank.

        Existing fact memories are shown with short codes (m1, m2, ...) so the
        LLM can name the ones to update, merge or retire. Conversation
        summaries are left out: they record what happened and aren't edited.

        Memories recalled for an exchange during the session are listed by
        code too: an active fact by its m code, anything else (a summary, or
        a memory archived for being over a limit) by an r code. The LLM marks
        each as used, ignored or contradicted by the reply.

        Args:
            conversation_log: Derived list of {user_input, assistant_response, timestamp} dicts

        Returns:
            (operations, code_to_memory, recall_use, recall_codes). The
            operations and recall_use entries are dicts exactly as the LLM
            returned them; _apply_operations and _apply_recall_use validate them.
        """
        if not conversation_log:
            return [], {}, [], {}

        facts = self._facts_for_reconcile(conversation_log)
        code_to_memory = {f"m{i}": m for i, m in enumerate(facts, start=1)}

        existing_memories_text = "\n".join(
            f"{code} [{m.category}, {self._get_relative_time(m.timestamp) or 'today'}]: {m.content}"
            for code, m in code_to_memory.items()
        ) or "(none yet)"

        # Codes for recalled memories: m codes where they have one, else r codes
        id_to_code = {m.id: code for code, m in code_to_memory.items()}
        recall_codes: Dict[str, Memory] = {}
        extra: List[Tuple[str, Memory]] = []
        for entry in conversation_log:
            for memory_id in entry.get('recalled', ()):
                if memory_id in id_to_code and id_to_code[memory_id] in recall_codes:
                    continue
                memory = self._find_memory(memory_id)
                if memory is None:
                    continue
                code = id_to_code.get(memory_id)
                if code is None:
                    code = f"r{len(extra) + 1}"
                    id_to_code[memory_id] = code
                    extra.append((code, memory))
                recall_codes[code] = memory
        recalled_text = "\n".join(
            f"{code} [{m.category}, {self._get_relative_time(m.timestamp) or 'today'}]: {m.content}"
            for code, m in extra
        ) or "(none)"

        print(f"🧠 Analyzing conversation with {len(conversation_log)} exchanges and {len(facts)} existing memories...")

        # Use safe string replacement to avoid format placeholder issues.
        # The template's own placeholder goes first, so text inside memories
        # or the conversation is never mistaken for one.
        prompt = self.prompts['memory_extraction'] \
            .replace("{assistant_name}", config.assistant.name) \
            .replace("{existing_memories}", existing_memories_text) \
            .replace("{recalled_memories}", recalled_text) \
            .replace("{conversation_text}", self._format_numbered_conversation(
                conversation_log, id_to_code if recall_codes else None))

        # Debug: Print the full request being sent
        print(f"\n📤 MEMORY UPDATE REQUEST TO LLM:")
        print("=" * 60)
        print(f"Conversation exchanges: {len(conversation_log)}")
        print(f"Existing memories: {len(facts)}")
        print(f"Prompt length: {len(prompt)} characters")
        print(f"\n--- PROMPT CONTENT ---")
        print(prompt)
        print("=" * 60)

        response = self.llm.query_chat_for_task(prompt)
        print(f"\n🔍 LLM memory update response: '{response[:200] if response else 'EMPTY'}...'")

        if not response or not response.strip():
            print("⚠️ Empty response from LLM during memory extraction")
            return [], code_to_memory, [], recall_codes

        result = self._parse_json_object(self._remove_thinking_blocks(response))
        if result is None:
            return [], code_to_memory, [], recall_codes

        recall_use = result.get('recall_use')
        if not isinstance(recall_use, list):
            recall_use = []

        operations = result.get('operations')
        if operations is None and isinstance(result.get('extracted'), list):
            # A custom prompt still in the older add-only format
            operations = [{'op': 'add', **item} for item in result['extracted'] if isinstance(item, dict)]

        if not isinstance(operations, list):
            print("⚠️ Memory update response has no 'operations' list")
            return [], code_to_memory, recall_use, recall_codes

        return operations, code_to_memory, recall_use, recall_codes

    def _apply_recall_use(self, recall_use: List[Dict], recall_codes: Dict[str, Memory],
                          conversation_log: List[Dict]):
        """
        Count the recalled memories the reply actually used.

        A used memory gets access_count + 1 and last_recalled set to the last
        exchange it was recalled for. A memory marked ignored, or not
        mentioned, is left alone: missing a boost costs it nothing. A
        contradicted one is reported, since either the memory or the reply
        was wrong; the extractor can update or retire it in the same answer.
        Unknown codes and verdicts are skipped.

        Returns:
            (memory, use) for each verdict applied
        """
        now = datetime.now().isoformat()
        seen = set()
        applied: List[Tuple[Memory, str]] = []
        for verdict in recall_use:
            if not isinstance(verdict, dict):
                continue
            code = verdict.get('id')
            use = verdict.get('use')
            if not isinstance(code, str) or code not in recall_codes or code in seen:
                print(f"⚠️ Skipping recall verdict (unknown or repeated code): {verdict}")
                continue
            if use not in ('used', 'ignored', 'contradicted'):
                print(f"⚠️ Skipping recall verdict (unknown use): {verdict}")
                continue
            seen.add(code)
            memory = recall_codes[code]
            applied.append((memory, use))
            if use == 'used':
                memory.access_count += 1
                memory.last_recalled = next(
                    (e.get('timestamp') for e in reversed(conversation_log)
                     if memory.id in e.get('recalled', ()) and e.get('timestamp')), now)
                print(f"🔁 Recalled memory used: {memory.content}")
            elif use == 'contradicted':
                print(f"⚠️ Recalled memory contradicted by the reply: {memory.content}")
        return applied

    @staticmethod
    def _exchange_index(reference: Any, count: int) -> Optional[int]:
        """
        Turn an exchange reference like "e4" (or 4) into a 0-based index.

        Returns:
            The index, or None if the reference is missing or out of range
        """
        if isinstance(reference, bool):
            return None
        if isinstance(reference, int):
            number = reference
        elif isinstance(reference, str):
            match = re.fullmatch(r'\s*e?(\d+)\s*', reference, re.IGNORECASE)
            if not match:
                return None
            number = int(match.group(1))
        else:
            return None
        return number - 1 if 1 <= number <= count else None

    def _apply_operations(self, operations: List[Dict], code_to_memory: Dict[str, Memory],
                          conversation_log: List[Dict], log_name: Optional[str]):
        """
        Apply the extractor's add/update/merge/retire operations to the bank.

        Updated, merged and retired memories move to self.archived instead of
        being deleted, with superseded_by pointing at their replacement.
        Invalid operations are skipped with a warning: an unknown op, missing
        content, an invalid category, an unknown code, or a code an earlier
        operation already used. A code may name an already archived memory
        (a recalled one over a limit); it then stays archived with the new
        reason, so recall no longer brings it back.

        Args:
            operations: Operation dicts as returned by the LLM
            code_to_memory: Short codes shown to the LLM, mapped to their memories
            conversation_log: The exchanges the operations cite as e1, e2, ...
            log_name: File name of the saved conversation log, used for sources

        Returns:
            One dict per applied operation: op, memory (the new memory, or
            None for retire), targets (the memories it replaced or retired)
            and exchange (the 0-based index of the cited exchange, or None)
        """
        now = datetime.now().isoformat()
        used_codes = set()
        added: List[Memory] = []
        archived_ids = set()
        applied: List[Dict] = []

        def record(kind: str, op: Dict, memory: Optional[Memory], targets: List[Memory]):
            applied.append({'op': kind, 'memory': memory, 'targets': targets,
                            'exchange': self._exchange_index(op.get('exchange'), len(conversation_log))})

        def importance(op: Dict) -> Optional[float]:
            """An optional 1-5 importance, as a 0.2-1.0 importance_score."""
            value = op.get('importance')
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            return round(min(5.0, max(1.0, float(value))) / 5.0, 2)

        def observed(op: Dict) -> Tuple[str, Optional[str]]:
            """Timestamp and source of the exchange an operation cites, if any."""
            index = self._exchange_index(op.get('exchange'), len(conversation_log))
            if index is None:
                return now, None
            timestamp = conversation_log[index].get('timestamp') or now
            return timestamp, (f"{log_name}:{index}" if log_name else None)

        def claim(codes: Any) -> Optional[List[Memory]]:
            """The memories for these codes, or None if any is unknown, repeated or already used."""
            if (not isinstance(codes, list) or not codes
                    or any(not isinstance(c, str) or c not in code_to_memory or c in used_codes for c in codes)
                    or len(set(codes)) != len(codes)):
                return None
            used_codes.update(codes)
            return [code_to_memory[c] for c in codes]

        def archive(memory: Memory, reason: str, superseded_by: Optional[str] = None):
            memory.archived_at = now
            memory.archived_reason = reason
            memory.superseded_by = superseded_by
            if not any(m is memory for m in self.archived):
                self.archived.append(memory)
            archived_ids.add(memory.id)

        def skip(op: Any, why: str):
            print(f"⚠️ Skipping memory operation ({why}): {op}")

        for op in operations:
            if not isinstance(op, dict):
                skip(op, "not an object")
                continue

            kind = op.get('op')
            content = op.get('content')
            content = content.strip() if isinstance(content, str) else ""
            category = op.get('category')

            if kind == 'add':
                if not content or category not in FACT_CATEGORIES:
                    skip(op, "needs content and a valid category")
                    continue
                timestamp, source = observed(op)
                memory = Memory(id="", content=content, category=category,
                                timestamp=timestamp, source=source,
                                importance_score=importance(op))
                added.append(memory)
                record(kind, op, memory, [])
                print(f"🧠 New memory: {category} - {content}")

            elif kind == 'update':
                if not content:
                    skip(op, "needs content")
                    continue
                targets = claim([op.get('id')])
                if targets is None:
                    skip(op, "unknown or already used id")
                    continue
                old = targets[0]
                if content == old.content:
                    continue
                timestamp, source = observed(op)
                memory = Memory(id="", content=content,
                                category=category if category in FACT_CATEGORIES else old.category,
                                timestamp=timestamp, source=source,
                                importance_score=importance(op) or old.importance_score,
                                access_count=old.access_count,
                                last_recalled=old.last_recalled)
                added.append(memory)
                archive(old, "updated", memory.id)
                record(kind, op, memory, [old])
                print(f"✏️  Updated memory: {old.content} → {content}")

            elif kind == 'merge':
                ids = op.get('ids')
                if not content or not isinstance(ids, list) or len(ids) < 2:
                    skip(op, "needs content and at least two ids")
                    continue
                targets = claim(ids)
                if targets is None:
                    skip(op, "unknown, repeated or already used id")
                    continue
                if self._exchange_index(op.get('exchange'), len(conversation_log)) is not None:
                    timestamp, source = observed(op)
                else:
                    timestamp, source = max(m.timestamp for m in targets), None
                memory = Memory(id="", content=content,
                                category=category if category in FACT_CATEGORIES else targets[0].category,
                                timestamp=timestamp, source=source,
                                access_count=sum(m.access_count for m in targets),
                                last_recalled=max((m.last_recalled for m in targets if m.last_recalled),
                                                  default=None))
                added.append(memory)
                for old in targets:
                    archive(old, "merged", memory.id)
                record(kind, op, memory, targets)
                print(f"🔗 Merged {len(targets)} memories into: {content}")

            elif kind == 'retire':
                targets = claim([op.get('id')])
                if targets is None:
                    skip(op, "unknown or already used id")
                    continue
                reason = op.get('reason')
                reason = reason.strip() if isinstance(reason, str) and reason.strip() else "no longer true"
                archive(targets[0], f"retired: {reason}")
                record(kind, op, None, targets)
                print(f"📦 Retired memory: {targets[0].content} ({reason})")

            else:
                skip(op, "unknown op")

        if archived_ids:
            self.memories = [m for m in self.memories if m.id not in archived_ids]
        self.memories.extend(added)
        return applied

    def process_and_save(self, history: List[HistoryMessage], log_path: Optional[str] = None):
        """
        Update the memory bank from the LLM conversation history and save it.

        Applies the extractor's add/update/merge/retire operations, adds a
        conversation summary, then enforces category limits. Called during
        sleep and shutdown.

        Args:
            history: LLM conversation history; an exchange-pair log is derived from it
            log_path: The conversation log saved from this same history, if any.
                New memories point into it as "<file>:<line>" sources.
        """
        conversation_log = self.derive_conversation_log(history)

        if not conversation_log and not self.memories:
            print("🧠 No conversation or memories to process")
            return

        try:
            # Backup the current memory file BEFORE making any modifications
            self._backup_memories_to_log()

            log_name = os.path.basename(log_path) if log_path else None

            if conversation_log:
                operations, code_to_memory, recall_use, recall_codes = \
                    self._extract_from_conversation_log(conversation_log)
                # Count recall use first: an update below copies access_count over
                self._apply_recall_use(recall_use, recall_codes, conversation_log)
                # A recalled fact archived over a limit (an r code) can be
                # corrected too, so a wrong one stops coming back
                editable = dict(code_to_memory)
                editable.update({code: m for code, m in recall_codes.items()
                                 if code not in editable and m.category in FACT_CATEGORIES})
                self._apply_operations(operations, editable, conversation_log, log_name)

                print("📝 Creating conversation summary...")
                conversation_summary = self._create_conversation_summary(conversation_log)
                if conversation_summary:
                    self.memories.append(Memory(
                        id="",
                        content=conversation_summary,
                        category="conversation",
                        timestamp=conversation_log[-1].get('timestamp') or datetime.now().isoformat(),
                        source=log_name
                    ))
                    print(f"📝 Conversation summary created: {conversation_summary}")

            if not self.memories and not self.archived:
                print("🧠 No new memories extracted from conversation")
                return

            # Apply category-based memory limits with intelligent ranking
            self._manage_memory_limits()

            # Save to file
            self._save_to_file()

            print(f"✅ Processed and saved {len(self.memories)} memories ({len(self.archived)} archived)")

        except Exception as e:
            print(f"❌ Error processing memories: {e}")

    def _create_conversation_summary(self, conversation_log: List[Dict]) -> str:
        """
        Create a concise summary of the given conversation log.

        Args:
            conversation_log: Derived list of {user_input, assistant_response, timestamp} dicts

        Returns:
            Concise bullet-point summary of the conversation
        """
        try:
            # Format conversation for summarization
            conversation_lines = []
            for entry in conversation_log:
                conversation_lines.append(f"User: {entry['user_input']}")
                conversation_lines.append(f"{config.assistant.name}: {entry.get('assistant_response', entry.get('kazka_response', ''))}")
                conversation_lines.append("")  # Empty line for readability

            conversation_text = "\n".join(conversation_lines)

            prompt = self.prompts['conversation_summarization'].replace("{conversation_text}", conversation_text)
            response = self.llm.query_chat_for_task(prompt)

            # Remove thinking blocks if present (some models include them in responses)
            response = self._remove_thinking_blocks(response)

            return response

        except Exception as e:
            print(f"❌ Conversation summarization error: {e}")
            return ""

    def _manage_memory_limits(self):
        """Manage memory limits by category, only summarizing when necessary."""


        # Group memories by category
        categorized_memories = {
            'user_fact': [],
            'self_fact': [],
            'preference': [],
            'event': [],
            'project': [],
            'conversation': []
        }

        for memory in self.memories:
            if memory.category in categorized_memories:
                categorized_memories[memory.category].append(memory)

        # Sort each category by timestamp (oldest first)
        for category in categorized_memories:
            categorized_memories[category].sort(key=lambda m: m.timestamp)

        # Get limits for each category
        limits = {
            'user_fact': config.memory.max_user_facts,
            'self_fact': config.memory.max_self_facts,
            'preference': config.memory.max_preferences,
            'event': config.memory.max_events,
            'project': config.memory.max_projects,
            'conversation': config.memory.max_conversation
        }

        # Keep memories within limits for each category
        final_memories = []
        for category, category_memories in categorized_memories.items():
            limit = limits[category]

            if len(category_memories) <= limit:
                # Keep all memories in this category
                final_memories.extend(category_memories)
            else:
                # Use LLM ranking to determine which memories to keep for ALL categories
                print(f"🧠 Ranking {len(category_memories)} {category} memories to keep {limit} most important...")

                # Retry loop: ask LLM up to N times and validate that returned codes are
                # members of the set of available short codes (presence validation).
                available_codes = {f"m{i+1}" for i in range(len(category_memories))}
                max_retries = 2
                attempt = 0
                selected_ids = []

                while attempt <= max_retries:
                    ranking_result = self._rank_memories_by_importance(category_memories, limit)
                    candidate_codes = ranking_result.get('ranked', []) if isinstance(ranking_result, dict) else []
                    code_to_id = ranking_result.get('code_to_id', {})

                    # Presence validation: accept only codes that are strings and present in available_codes
                    valid_codes = [code for code in candidate_codes if isinstance(code, str) and code in available_codes]

                    # Require the LLM to return every code we provided (i.e., it must have considered all entries).
                    # Accept only when the set of returned valid codes exactly matches the available codes.
                    if set(valid_codes) == available_codes:
                        # The LLM returned a full ordering that includes all items; take the top `limit`.
                        selected_codes = valid_codes[:min(limit, len(category_memories))]
                        # Convert codes back to actual UUIDs
                        selected_ids = [code_to_id[code] for code in selected_codes if code in code_to_id]
                        break

                    # Otherwise, log and retry
                    attempt += 1
                    print(f"⚠️ Ranking attempt {attempt} returned {len(valid_codes)} valid codes (needed {len(available_codes)}). Retrying...")

                # If retries exhausted and we still don't have enough valid ids, do NOT modify
                # the memories for this category — keep them as-is to avoid accidental deletion.
                if not selected_ids or len(selected_ids) < min(limit, len(category_memories)):
                    print(f"⚠️ Ranking failed after {max_retries+1} attempts for category '{category}'. Keeping all {len(category_memories)} memories for this category unchanged.")
                    final_memories.extend(category_memories)
                    continue

                # Build selected memories preserving order of category_memories
                selected_set = set(selected_ids)
                selected_memories = [m for m in category_memories if m.id in selected_set]

                # Identify memories being forgotten (culled)
                forgotten_memories = [m for m in category_memories if m.id not in selected_set]

                # Move what's being forgotten to the archive
                if forgotten_memories:
                    print(f"📦 Archiving {len(forgotten_memories)} {category} memories over the limit:")
                    archived_at = datetime.now().isoformat()
                    for memory in forgotten_memories:
                        print(f"      • {memory.content}")
                        memory.archived_at = archived_at
                        memory.archived_reason = f"over the {category} limit"
                        self.archived.append(memory)

                final_memories.extend(selected_memories)
                print(f"✅ Kept {len(selected_memories)} most important {category} memories")

        self.memories = final_memories

    def _rank_memories_by_importance(self, memories: List[Memory], limit: int) -> Dict[str, List[str]]:
        """
        Use LLM to rank memories by importance and select which ones to keep.

        Uses short codes (m1, m2, etc.) instead of full UUIDs for easier LLM regurgitation.

        Args:
            memories: List of memories to rank
            limit: Maximum number of memories to keep

        Returns:
            Dictionary with 'ranked' key containing list of short codes (e.g., ['m1', 'm2'])
            and 'code_to_id' mapping short codes to actual UUIDs
        """
        try:
            # Create short codes for memories (m1, m2, m3, etc.)
            code_to_id = {}
            memories_with_codes = []
            for idx, memory in enumerate(memories, start=1):
                code = f"m{idx}"
                code_to_id[code] = memory.id
                memories_with_codes.append((code, memory))

            # Format memories for ranking using short codes, with relative timestamps
            memories_text = "\n".join([
                f"{code} [{self._get_relative_time(m.timestamp) or 'today'}]: {m.content}"
                for code, m in memories_with_codes
            ])

            ranking_prompt = self.prompts['memory_ranking'] \
                .replace("{limit}", str(limit)) \
                .replace("{memories_text}", memories_text) \
                .replace("{memories_count}", str(len(memories)))

            response = self.llm.query_chat_for_task(ranking_prompt)

            print(f"🔍 Ranking response: {response}")
            result = self._parse_json_object(response)
            if result is None:
                print("⚠️ Memory ranking JSON parsing failed")
                # Return empty selection to let caller decide (caller will keep originals)
                return {"ranked": [], "code_to_id": code_to_id}

            return {"ranked": result.get('ranked', []), "code_to_id": code_to_id}

        except Exception as e:
            print(f"❌ Memory ranking error: {e}")
            # Return empty selection to let caller decide (caller will keep originals)
            return {"ranked": [], "code_to_id": {}}

    def _summarize_memories(self, memories: List[Memory]) -> str:
        """Summarize a batch of memories using LLM."""
        try:
            memories_text = "\n".join([
                f"{m.category}: {m.content}"
                for m in memories
            ])

            prompt = self.prompts['memory_summarization'].replace("{memories_text}", memories_text)
            response = self.llm.query_chat_for_task(prompt)

            # Remove thinking blocks if present
            response = self._remove_thinking_blocks(response)

            return response

        except Exception as e:
            print(f"❌ Memory summarization error: {e}")
            return ""

    def save_conversation_log(self, history: List[HistoryMessage]) -> Optional[str]:
        """
        Derive and save a conversation log to a .jsonl file in the log directory.
        Each line is a JSON object with user_input, assistant_response, and timestamp.
        Called during shutdown and sleep cycles to preserve raw conversation history.
        Disabled when conversation_log_dir is set to null in settings.

        Args:
            history: LLM conversation history to derive exchange pairs from

        Returns:
            Path to the saved log file, or None if nothing was saved.
        """
        if self.log_dir is None:
            return None

        conversation_log = self.derive_conversation_log(history)

        if not conversation_log:
            print("📝 No conversation exchanges to save")
            return None

        try:
            os.makedirs(self.log_dir, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_path = os.path.join(self.log_dir, f"conversation_{timestamp}.jsonl")

            with open(log_path, 'w', encoding='utf-8') as f:
                for entry in conversation_log:
                    f.write(json.dumps(entry, ensure_ascii=False) + '\n')

            print(f"💬 Saved conversation log ({len(conversation_log)} exchanges) to {log_path}")
            return log_path

        except Exception as e:
            print(f"⚠️ Failed to save conversation log: {e}")
            return None

    def get_resume_history(self, count: int) -> str:
        """
        Load the last N exchanges from the most recent conversation log.

        Args:
            count: Number of exchanges to load

        Returns:
            Formatted string of previous conversation, or "" if unavailable
        """
        if self.log_dir is None or count <= 0:
            return ""

        try:
            import glob
            log_files = sorted(glob.glob(os.path.join(self.log_dir, "conversation_*.jsonl")))
            if not log_files:
                return ""

            # Read entries from the most recent log file
            with open(log_files[-1], 'r', encoding='utf-8') as f:
                entries = [json.loads(line) for line in f if line.strip()]

            if not entries:
                return ""

            # Take the last N entries
            recent = entries[-count:]

            from core.config import config
            name = config.assistant.name
            log_filename = os.path.basename(log_files[-1])
            total_exchanges = len(entries)

            lines = [f"=== PREVIOUS CONVERSATION (from {log_filename}, showing last {len(recent)} of {total_exchanges} exchanges) ==="]
            for entry in recent:
                user = entry.get('user_input', '')
                response = entry.get('assistant_response', entry.get('kazka_response', ''))
                lines.append(f"User: {user}")
                lines.append(f"{name}: {response}")
            lines.append("=== END PREVIOUS CONVERSATION ===")
            lines.append("")  # trailing newline

            result = "\n".join(lines) + "\n"
            print(f"📜 Loaded {len(recent)} previous exchanges from {log_filename} for resume history")
            return result

        except Exception as e:
            print(f"⚠️  Failed to load resume history: {e}")
            return ""

    def _backup_memories_to_log(self):
        """
        Backup the current memory file to the backup directory before updating.
        Creates a timestamped backup file.
        Disabled when memory_backup_dir is set to null in settings.
        """
        if self.backup_dir is None:
            return

        try:
            # Check if the memory file exists
            if not os.path.exists(self.memory_file):
                return  # No existing file to backup

            # Ensure backup directory exists
            os.makedirs(self.backup_dir, exist_ok=True)

            # Create timestamp for backup filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_filename = f"assistant_memories_backup_{timestamp}.json"
            backup_path = os.path.join(self.backup_dir, backup_filename)

            # Copy the current memory file to backup directory
            shutil.copy2(self.memory_file, backup_path)

            print(f"💾 Backed up memories to {backup_path}")

        except Exception as e:
            print(f"⚠️ Warning: Failed to backup memories: {e}")

    def _save_to_file(self):
        """
        Save active and archived memories to the JSON file.

        Writes to a temporary file first and swaps it in, so a crash mid-write
        can't leave a truncated memory bank behind.
        """
        try:
            data = {
                'memories': [memory.to_json() for memory in self.memories],
                'archived': [memory.to_json() for memory in self.archived],
                'last_updated': datetime.now().isoformat()
            }

            temp_path = f"{self.memory_file}.tmp"
            with open(temp_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(temp_path, self.memory_file)

        except Exception as e:
            print(f"❌ Error saving memories: {e}")

    def get_recent_context(self, limit: Optional[int] = None) -> List[Memory]:
        """Get memories for context injection using category-based limits."""


        # Group memories by category
        categorized_memories = {
            'user_fact': [],
            'self_fact': [],
            'preference': [],
            'event': [],
            'project': [],
            'conversation': []
        }

        # Sort all memories by timestamp (newest first)
        sorted_memories = sorted(self.memories, key=lambda m: m.timestamp, reverse=True)

        # Group memories by category
        for memory in sorted_memories:
            if memory.category in categorized_memories:
                categorized_memories[memory.category].append(memory)

        # Apply category-specific limits in priority order
        selected_memories = []

        # Add all user facts (names, personal info) - these are most important
        selected_memories.extend(categorized_memories['user_fact'][:config.memory.max_user_facts])

        # Add assistant's self-facts (personal memories) - second priority for personality development
        selected_memories.extend(categorized_memories['self_fact'][:config.memory.max_self_facts])

        # Add preferences
        selected_memories.extend(categorized_memories['preference'][:config.memory.max_preferences])

        # Add events
        selected_memories.extend(categorized_memories['event'][:config.memory.max_events])

        # Add projects
        selected_memories.extend(categorized_memories['project'][:config.memory.max_projects])

        # Add conversation summaries (keep minimal)
        selected_memories.extend(categorized_memories['conversation'][:config.memory.max_conversation])

        # If a specific limit is provided (legacy support), truncate the final list
        if limit is not None:
            selected_memories = selected_memories[:limit]

        return selected_memories

    def _get_relative_time(self, timestamp: str) -> str:
        """Bare relative time ("2 days ago"), or "" for same-day or unparseable; see relative_time()."""
        return relative_time(timestamp)

    def inject_into_prompt(self, system_prompt: str, memories: List[Memory]) -> str:
        """
        Inject relevant memories into system prompt with organized sections.

        Args:
            system_prompt: Base system prompt
            memories: List of memories to inject

        Returns:
            Enhanced system prompt with organized memory context
        """

        # {self_model} is filled only by the SQLite store's self-model
        system_prompt = system_prompt.replace("{self_model}", "")
        if not memories:
            return system_prompt.replace("{memory_bank}", "")

        # Group memories by category
        categorized = {
            'user_fact': [],
            'self_fact': [],
            'preference': [],
            'event': [],
            'project': [],
            'conversation': []
        }

        for memory in memories:
            if memory.category in categorized:
                categorized[memory.category].append(memory)

        # Build organized memory context
        memory_context = "\n=== MEMORY BANK ===\n"
        memory_context += "Use these memories from previous conversations to provide personalized, informed responses that demonstrate continuity and awareness of shared history."

        # Section: About the user (most important for personalization)
        if categorized['user_fact']:
            memory_context += "\nABOUT THE USER:\n"
            for memory in categorized['user_fact']:
                memory_context += f"  - {memory.content}\n"

        # Section: User preferences
        if categorized['preference']:
            memory_context += "\nUSER PREFERENCES:\n"
            for memory in categorized['preference']:
                memory_context += f"  - {memory.content}\n"

        # Section: Assistant's personality and experiences
        if categorized['self_fact']:
            memory_context += f"\nABOUT {config.assistant.name.upper()} (YOUR PERSONALITY & EXPERIENCES):\n"
            for memory in categorized['self_fact']:
                memory_context += f"  - {memory.content}\n"

        # Section: Active projects and tasks
        if categorized['project']:
            memory_context += "\nACTIVE PROJECTS & TASKS:\n"
            for memory in categorized['project']:
                memory_context += f"  - {memory.content}\n"

        # Section: Important events
        if categorized['event']:
            memory_context += "\nIMPORTANT EVENTS:\n"
            for memory in categorized['event']:
                memory_context += f"  - {memory.content}\n"

        # Section: Conversation history (chronological, most recent first)
        if categorized['conversation']:
            memory_context += "\nNOTABLE CONVERSATIONS (most recent first):\n"
            # Sort by timestamp descending (newest first)
            sorted_conversations = sorted(
                categorized['conversation'],
                key=lambda m: m.timestamp,
                reverse=True
            )
            for i, memory in enumerate(sorted_conversations):
                # Uniform header that always qualifies the conversation with when
                # it happened; same-day conversations get an explicit phrasing.
                when = self._get_relative_time(memory.timestamp) or "less than a day ago"
                memory_context += f"Conversation ({when}):\n"
                for line in memory.content.splitlines():
                    if line:
                        memory_context += f"  {line}\n"

                # Add blank line between conversations (but not after the last one)
                if i < len(sorted_conversations) - 1:
                    memory_context += "\n"

        memory_context += "\n=== END MEMORY BANK ===\n"

        if "{memory_bank}" in system_prompt:
            return system_prompt.replace("{memory_bank}", memory_context)
        return system_prompt + memory_context

    def pending_sleep_sessions(self) -> int:
        """Saved sessions waiting to be consolidated; only the SQLite store keeps a queue."""
        return 0

    def has_memories(self) -> bool:
        """Check if there are any stored memories."""
        return len(self.memories) > 0

    def get_memory_count(self) -> int:
        """Get total number of stored memories."""
        return len(self.memories)

    def print_memories(self):
        """Print all stored memories (for debugging)."""
        if not self.memories:
            print("📝 No memories stored")
            return


        print(f"\n🧠 {config.assistant.name}'s Memory Bank ({len(self.memories)} memories):")
        print("=" * 60)

        # Group by category
        by_category = {}
        for memory in self.memories:
            if memory.category not in by_category:
                by_category[memory.category] = []
            by_category[memory.category].append(memory)

        for category, category_memories in by_category.items():
            print(f"\n{category.upper()} ({len(category_memories)}):")
            for memory in category_memories:
                print(f"  • {memory.content}")
                print(f"    (Stored: {memory.timestamp[:10]})")

    def print_memory_injection_breakdown(self):
        """Print what memories would be injected using category-based limits."""


        if not self.memories:
            print("📝 No memories to analyze")
            return

        print("\n💉 Memory Injection Analysis:")
        print("=" * 50)

        # Get the memories that would be injected
        injected_memories = self.get_recent_context()

        # Group all memories by category
        categorized_memories = {
            'user_fact': [],
            'self_fact': [],
            'preference': [],
            'event': [],
            'project': [],
            'conversation': []
        }

        for memory in self.memories:
            if memory.category in categorized_memories:
                categorized_memories[memory.category].append(memory)

        # Show limits vs actual counts
        print(f"User Facts: {len(categorized_memories['user_fact'])} available, "
              f"{min(len(categorized_memories['user_fact']), config.memory.max_user_facts)} injected "
              f"(limit: {config.memory.max_user_facts})")

        print(f"{config.assistant.name}'s Self-Facts: {len(categorized_memories['self_fact'])} available, "
              f"{min(len(categorized_memories['self_fact']), config.memory.max_self_facts)} injected "
              f"(limit: {config.memory.max_self_facts})")

        print(f"Preferences: {len(categorized_memories['preference'])} available, "
              f"{min(len(categorized_memories['preference']), config.memory.max_preferences)} injected "
              f"(limit: {config.memory.max_preferences})")

        print(f"Events: {len(categorized_memories['event'])} available, "
              f"{min(len(categorized_memories['event']), config.memory.max_events)} injected "
              f"(limit: {config.memory.max_events})")

        print(f"Projects: {len(categorized_memories['project'])} available, "
              f"{min(len(categorized_memories['project']), config.memory.max_projects)} injected "
              f"(limit: {config.memory.max_projects})")

        print(f"Conversations: {len(categorized_memories['conversation'])} available, "
              f"{min(len(categorized_memories['conversation']), config.memory.max_conversation)} injected "
              f"(limit: {config.memory.max_conversation})")

        print(f"\nTotal memories: {len(self.memories)}")
        print(f"Total injected: {len(injected_memories)}")

        print(f"\n📋 Injected memories:")
        for memory in injected_memories:
            print(f"  [{memory.category}] {memory.content}")

    def clear_all_memories(self):
        """Clear all stored memories, archived ones included."""
        self.memories = []
        self.archived = []
        try:
            if hasattr(self, 'memory_file'):
                if os.path.exists(self.memory_file):
                    os.remove(self.memory_file)
            print("🗑️ All memories cleared")
        except Exception as e:
            print(f"❌ Error clearing memory file: {e}")
