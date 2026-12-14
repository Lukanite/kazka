"""
Look at Kazka's self-model and steer it (memory design, phase 3).

Each sleep writes a new version of the self-model from her memories; the
live one is self_model.md. Every version is kept in the memory database
with what changed and what was turned down. From here you can read them,
compare them, pin a line so every rebuild keeps it, roll back to an
earlier version, and accept or reject a version that sleep held back
(after the judge failed or the drift alarm went off).

    python -m utils.self_model show              # the live version
    python -m utils.self_model show 12           # version 12
    python -m utils.self_model history           # every version, newest last
    python -m utils.self_model diff              # the latest version against the one before
    python -m utils.self_model diff 9 12
    python -m utils.self_model pin "kitsune folklore"     # keep the line containing these words
    python -m utils.self_model unpin "kitsune folklore"
    python -m utils.self_model rollback 9        # make version 9's lines live again
    python -m utils.self_model accept 13         # use a version sleep held back
    python -m utils.self_model reject 13

Changes take effect when Kazka next starts a session (after a sleep or a
reset, or a restart). The database is [memory] db_path and the file is
[self_model] file_path unless --db or --file is given.
"""

import argparse
import difflib
import json
import os
import sys


def _summary(row) -> str:
    diff = json.loads(row['diff'] or '{}')
    parts = [f"+{len(diff.get('added', []))} -{len(diff.get('removed', []))}"]
    for key, label in (('rejected', 'turned down'), ('dropped', 'dropped')):
        if diff.get(key):
            parts.append(f"{len(diff[key])} {label}")
    for key, label in (('edited_by_hand', 'edited by hand'), ('seeded_from', 'seeded'),
                       ('rolled_back_to', 'rolled back to'), ('pinned', 'pinned'), ('unpinned', 'unpinned')):
        if diff.get(key):
            value = diff[key]
            parts.append(label if value is True else f"{label}: {value}")
    if 'similarity_to_last_week' in diff:
        parts.append(f"similarity {diff['similarity_to_last_week']}")
    if diff.get('held_because'):
        parts.append(f"held because {diff['held_because']}")
    return "; ".join(parts)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", help="Database file (default: [memory] db_path)")
    parser.add_argument("--file", help="The live self-model file (default: [self_model] file_path)")
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show", help="Print a version (default: the live one)")
    show.add_argument("version", nargs="?", type=int)
    commands.add_parser("history", help="List every version")
    diff = commands.add_parser("diff", help="Compare two versions")
    diff.add_argument("versions", nargs="*", type=int)
    for name in ("pin", "unpin"):
        sub = commands.add_parser(name, help=f"{name.capitalize()} the live line containing some words")
        sub.add_argument("text")
    for name, text in (("rollback", "Make an earlier version live again, as a new version"),
                       ("accept", "Make a proposed version live"),
                       ("reject", "Turn down a proposed version")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("version", type=int)
    args = parser.parse_args(argv)

    from core.config import config
    from core.memory_store import MemoryStore
    from core.self_model import SelfModelKeeper

    db_path = args.db or config.memory.db_path
    if not os.path.exists(db_path):
        print(f"❌ No memory database at {db_path}")
        return 1
    store = MemoryStore(db_path)
    keeper = SelfModelKeeper(store, args.file or config.self_model.file_path,
                             config.assistant.character_prompt_file)
    try:
        rows = store.self_versions()
        if args.command == "history":
            if not rows:
                print("No self-model versions yet.")
            for row in rows:
                print(f"{row['version']:>4}  {row['created_at'][:16].replace('T', ' ')}  "
                      f"{row['status']:<11}  {_summary(row)}")
            return 0
        if args.command == "show":
            row = store.self_version(args.version)
            if row is None:
                print("❌ No such version" if args.version else "No live self-model yet.")
                return 1
            print(row['body'], end="")
            return 0
        if args.command == "diff":
            numbers = args.versions or [r['version'] for r in rows[-2:]]
            if len(numbers) == 1:
                numbers = [numbers[0] - 1, numbers[0]]
            if len(numbers) != 2:
                print("❌ Give two versions, one, or none")
                return 1
            old, new = (store.self_version(n) for n in numbers)
            if old is None or new is None:
                print("❌ No such version")
                return 1
            sys.stdout.writelines(difflib.unified_diff(
                old['body'].splitlines(keepends=True), new['body'].splitlines(keepends=True),
                f"version {numbers[0]}", f"version {numbers[1]}"))
            return 0
        try:
            if args.command in ("pin", "unpin"):
                version = keeper.pin(args.text, pinned=args.command == "pin")
                print(f"✅ {args.command.capitalize()}ned; version {version} is live")
            elif args.command == "rollback":
                version = keeper.rollback(args.version)
                print(f"✅ Version {args.version}'s lines are live again, as version {version}")
            elif args.command == "accept":
                keeper.accept(args.version)
                print(f"✅ Version {args.version} is live")
            elif args.command == "reject":
                keeper.reject(args.version)
                print(f"✅ Version {args.version} rejected; the live version stays")
        except ValueError as e:
            print(f"❌ {e}")
            return 1
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
