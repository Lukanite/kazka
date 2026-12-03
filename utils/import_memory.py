"""
Import an assistant_memories.json file into the SQLite memory store
(memory design, phase 2).

Kazka does this by itself the first time it starts with
[memory] backend = "sqlite" and an empty database. Run it by hand to see
what an import would bring in first, or to add another file.

    python -m utils.import_memory                       # [memory] file_path into db_path
    python -m utils.import_memory old_memories.json
    python -m utils.import_memory --db test.db          # into another database
    python -m utils.import_memory --dry-run             # import into a throwaway copy and report

Active memories become live facts, memories archived only for being over a
category limit are brought back (fading replaces the caps), updated,
merged and retired ones stay archived, and conversation summaries become
episodes. Anything already in the database (same id) is skipped.
"""

import argparse
import os
import shutil
import sqlite3
import sys
import tempfile


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", nargs="?", help="Memory JSON file (default: [memory] file_path)")
    parser.add_argument("--db", help="Database file (default: [memory] db_path)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Import into a temporary copy of the database and report, changing nothing")
    args = parser.parse_args(argv)

    from core.config import config
    from core.memory_store import MemoryStore

    source = args.source or config.memory.file_path
    db_path = args.db or config.memory.db_path
    if not os.path.exists(source):
        print(f"❌ No memory file at {source}")
        return 1

    scratch = None
    target = db_path
    if args.dry_run:
        scratch = tempfile.mkdtemp(prefix="kazka-import-")
        target = os.path.join(scratch, "dry_run.db")
        if os.path.exists(db_path):
            # The backup API, not a file copy, so writes still in the WAL file come along
            source_conn, copy_conn = sqlite3.connect(db_path), sqlite3.connect(target)
            try:
                source_conn.backup(copy_conn)
            finally:
                source_conn.close()
                copy_conn.close()
    try:
        store = MemoryStore(target)
        try:
            counts = store.import_json(source)
            total = store.counts()
        finally:
            store.close()
    finally:
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)

    verb = "Would import" if args.dry_run else "Imported"
    print(f"{'🔎' if args.dry_run else '✅'} {verb} {source} into {db_path}:")
    print(f"   {counts['facts']} active facts")
    print(f"   {counts['restored']} facts brought back from being over a category limit")
    print(f"   {counts['archived']} archived facts (updated, merged or retired)")
    print(f"   {counts['episodes']} conversation summaries as episodes")
    print(f"   {counts['skipped']} skipped (already there, or archived summaries)")
    print(f"   The database {'would hold' if args.dry_run else 'holds'} {total['fact']} facts "
          f"and {total['episode']} episodes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
