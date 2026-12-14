"""
Write the SQLite memory store out as readable JSON (memory design, phase 2).

Facts (live and archived, each with the episodes it came from), episodes,
entities with their aliases, the links between them and the recall log go
into one JSON file you can open in any editor. Vectors are left out: they
are rebuilt from the text.

    python -m utils.export_memory                     # kazka_memory_export.json
    python -m utils.export_memory out.json
    python -m utils.export_memory --db other.db out.json
    python -m utils.export_memory --stats             # counts only

The database is [memory] db_path from assistant_settings.toml unless --db
is given. Sleep writes the same export to the backup directory before it
changes anything.
"""

import argparse
import json
import os
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", nargs="?", default="kazka_memory_export.json")
    parser.add_argument("--db", help="Database file (default: [memory] db_path)")
    parser.add_argument("--stats", action="store_true", help="Print counts instead of exporting")
    args = parser.parse_args(argv)

    from core.config import config
    from core.memory_store import MemoryStore

    db_path = args.db or config.memory.db_path
    if not os.path.exists(db_path):
        print(f"❌ No memory database at {db_path}")
        return 1
    store = MemoryStore(db_path)
    try:
        if args.stats:
            print(json.dumps(store.counts(), indent=2))
            return 0
        path = store.write_export(args.output)
        counts = store.counts()
        print(f"✅ Wrote {path}: {counts['fact_active'] + counts['fact_faded']} facts "
              f"({counts['fact_faded']} faded), {counts['fact_archived']} archived, "
              f"{counts['episode']} episodes, {counts['entity']} entities")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
