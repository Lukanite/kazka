"""
Offline recall evaluation (memory design, phase 0).

Replays an evaluation set (a memory bank plus user turns with known
answers, and turns where nothing should be recalled) against:

- today's design: the memory bank pasted into the system prompt, capped
  per category ([memory] max_* settings). A turn is answered if one of its
  expected memories is in the bank. Memories over a cap are archived and
  only the conversation search tool can reach them, if the model thinks
  to call it, so they count as missed.
- per-turn recall: the same bank plus the [RECALL] note from RecallService
  with the [recall] settings, over the bank and the archived memories.

No LLM is needed. The embedding model is the one in [conversation_search]
(downloaded on first use). Over-the-cap memories are chosen by recency,
newest kept, which stands in for the LLM ranking call that picks them in
a real sleep.

    python -m utils.recall_eval                       # tests/data/recall_eval.json
    python -m utils.recall_eval my_set.json --sweep   # also try other thresholds
    python -m utils.recall_eval --json results.json   # save the numbers

The settings come from tests/test_settings.toml, so your memory file and
logs are never read; recall weights can be set on the command line.
"""

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SET = os.path.join(REPO_ROOT, "tests", "data", "recall_eval.json")


def load_set(path: str):
    """The evaluation set as (now, memories by key, questions, null turns)."""
    from core.memory_manager import Memory
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    memories = {
        item["key"]: Memory(id=item["key"], content=item["content"], category=item["category"],
                            timestamp=item["timestamp"])
        for item in data["memories"]
    }
    now = datetime.fromisoformat(data["now"]) if data.get("now") else datetime.now()
    return now, memories, data["questions"], data.get("null_turns", [])


def apply_caps(memories: Dict[str, "Memory"]):
    """
    Split the bank the way today's sleep leaves it: the newest memories in
    each category up to its cap stay active, the rest are archived as over
    the limit. Returns (active, archived, memory_bank).
    """
    from core.config import config
    from core.memory_manager import MemoryManager
    caps = {
        'user_fact': config.memory.max_user_facts, 'self_fact': config.memory.max_self_facts,
        'preference': config.memory.max_preferences, 'event': config.memory.max_events,
        'project': config.memory.max_projects, 'conversation': config.memory.max_conversation,
    }
    active, archived = [], []
    for category, cap in caps.items():
        items = sorted((m for m in memories.values() if m.category == category),
                       key=lambda m: m.timestamp, reverse=True)
        active.extend(items[:cap])
        for m in items[cap:]:
            m.archived_reason = f"over the {category} limit"
            m.archived_at = m.timestamp
            archived.append(m)
    # What today's engine would inject, using its own selection code
    manager = MemoryManager.__new__(MemoryManager)
    manager.memories = active
    manager.archived = archived
    bank = manager.get_recent_context()
    return active, archived, bank


def evaluate(path: str = DEFAULT_SET, settings=None, embedder=None, top_k: int = 5,
             verbose: bool = False) -> Dict:
    """Run the evaluation and return its numbers."""
    from core.config import config
    from core.embedder import get_embedder
    from core.recall import RecallService

    now, memories, questions, null_turns = load_set(path)
    active, archived, bank = apply_caps(memories)
    bank_ids = {m.id for m in bank}
    recallable = active + archived

    settings = settings or config.recall
    embedder = embedder or get_embedder()
    t0 = time.perf_counter()
    if hasattr(embedder, "load"):
        embedder.load()
    load_ms = (time.perf_counter() - t0) * 1000

    service = RecallService(embedder, None, settings)
    t0 = time.perf_counter()
    service.refresh(recallable, bank_ids)
    index_ms = (time.perf_counter() - t0) * 1000

    latencies: List[float] = []
    rows = []
    baseline_hits = recall_hits = index_hits = 0
    shown_items = useful_items = 0
    archived_questions = archived_recalled = 0

    for q in questions:
        expect = set(q["expect"])
        in_bank = bool(expect & bank_ids)
        items = service.recall(q["turn"], now=now)
        latencies.append(service.last_latency_ms)
        recalled = [i["id"] for i in items]
        # Ranker quality on its own: top k over everything, bank included
        ranked = _rank_all(service, q["turn"], now)
        index_hit = bool(expect & set(ranked[:top_k]))

        baseline_hits += in_bank
        hit = in_bank or bool(expect & set(recalled))
        recall_hits += hit
        index_hits += index_hit
        shown_items += len(recalled)
        useful_items += sum(1 for r in recalled if r in expect)
        if not in_bank:
            archived_questions += 1
            archived_recalled += bool(expect & set(recalled))
        rows.append({"turn": q["turn"], "expect": sorted(expect), "in_bank": in_bank,
                     "recalled": recalled, "hit": hit, "index_top": ranked[:top_k]})
        if verbose:
            mark = "✓" if hit else "✗"
            print(f"{mark} {q['turn']}\n    expect {sorted(expect)} bank={in_bank} recalled={recalled}")

    null_rows = []
    silent = 0
    for turn in null_turns:
        items = service.recall(turn, now=now)
        if service.last_latency_ms is not None and service.should_recall(turn):
            latencies.append(service.last_latency_ms)
        silent += not items
        null_rows.append({"turn": turn, "recalled": [i["id"] for i in items]})
        if verbose and items:
            print(f"· null turn recalled something: {turn!r} → {[i['id'] for i in items]}")

    n = len(questions)
    return {
        "set": os.path.relpath(path, REPO_ROOT) if path.startswith(REPO_ROOT) else path,
        "memories": len(memories), "memory_bank": len(bank), "archived_over_limit": len(archived),
        "questions": n, "null_turns": len(null_turns),
        "settings": {k: getattr(settings, k) for k in (
            "min_score", "max_items", "max_tokens", "similarity_weight", "recency_weight",
            "recency_days", "min_words", "include_memory_bank")},
        "today_answer_in_context": round(baseline_hits / n, 3),
        "recall_answer_in_context": round(recall_hits / n, 3),
        "recall_reaches_archived": round(archived_recalled / archived_questions, 3) if archived_questions else None,
        "archived_questions": archived_questions,
        f"index_recall_at_{top_k}": round(index_hits / n, 3),
        "note_precision": round(useful_items / shown_items, 3) if shown_items else None,
        "items_per_note": round(shown_items / n, 2),
        "null_turns_silent": round(silent / len(null_turns), 3) if null_turns else None,
        "latency_ms": {
            "model_load": round(load_ms, 1),
            "index_build": round(index_ms, 1),
            "per_turn_mean": round(statistics.mean(latencies), 2) if latencies else None,
            "per_turn_p95": round(_percentile(latencies, 95), 2) if latencies else None,
        },
        "rows": rows,
        "null_rows": null_rows,
    }


def _rank_all(service, text: str, now: datetime) -> List[str]:
    """Rank every recallable memory, memory bank included."""
    saved = service.settings.include_memory_bank
    service.settings.include_memory_bank = True
    try:
        return [m.id for _, _, m in service.score(text, now=now)]
    finally:
        service.settings.include_memory_bank = saved


def _percentile(values: List[float], pct: float) -> float:
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1))))
    return ordered[k]


def print_report(result: Dict, top_k: int = 5):
    print(f"\nRecall evaluation: {result['set']}")
    print(f"  {result['memories']} memories: {result['memory_bank']} in the memory bank, "
          f"{result['archived_over_limit']} archived over a limit")
    print(f"  {result['questions']} questions, {result['null_turns']} turns that need nothing")
    print(f"\n  Answer in context, today's design:   {result['today_answer_in_context']:.0%}")
    print(f"  Answer in context, per-turn recall:  {result['recall_answer_in_context']:.0%}")
    if result['recall_reaches_archived'] is not None:
        print(f"  Archived answers the note brings back: {result['recall_reaches_archived']:.0%} "
              f"of {result['archived_questions']}")
    print(f"  Index recall@{top_k} (bank included):    {result[f'index_recall_at_{top_k}']:.0%}")
    if result['note_precision'] is not None:
        print(f"  Note precision (strict):             {result['note_precision']:.0%} "
              f"({result['items_per_note']} items a turn)")
    if result['null_turns_silent'] is not None:
        print(f"  Turns needing nothing left silent:   {result['null_turns_silent']:.0%}")
    lat = result['latency_ms']
    print(f"\n  Latency: model load {lat['model_load']} ms, index build {lat['index_build']} ms, "
          f"per turn {lat['per_turn_mean']} ms mean / {lat['per_turn_p95']} ms p95")


def main(argv: Optional[List[str]] = None):
    sys.path.insert(0, REPO_ROOT)
    import tests  # noqa: F401  (test settings: never reads your memory file)
    from core.config import config

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("set", nargs="?", default=DEFAULT_SET, help="evaluation set (JSON)")
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--recency-weight", type=float)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--sweep", action="store_true", help="also report other min_score values")
    parser.add_argument("--json", help="write the full results here")
    parser.add_argument("-v", "--verbose", action="store_true", help="show every turn")
    args = parser.parse_args(argv)

    s = config.recall
    if args.min_score is not None:
        s.min_score = args.min_score
    if args.recency_weight is not None:
        s.recency_weight = args.recency_weight
    if args.max_items is not None:
        s.max_items = args.max_items

    result = evaluate(args.set, s, verbose=args.verbose)
    print_report(result)

    if args.sweep:
        base = s.min_score
        print("\n  min_score  in context  precision  items/turn  null silent")
        sweep = []
        for threshold in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
            s.min_score = threshold
            r = evaluate(args.set, s)
            sweep.append({k: r[k] for k in ("recall_answer_in_context", "note_precision",
                                              "items_per_note", "null_turns_silent")} | {"min_score": threshold})
            print(f"  {threshold:9.2f}  {r['recall_answer_in_context']:10.0%}  "
                  f"{(r['note_precision'] or 0):9.0%}  {r['items_per_note']:10}  {r['null_turns_silent']:11.0%}")
        s.min_score = base
        result["sweep"] = sweep

    if args.json:
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n  Saved results to {args.json}")


if __name__ == "__main__":
    main()
