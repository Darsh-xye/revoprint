"""Maintenance commands, run inside the container:

    docker compose exec api python -m api.manage backup /data/backups/revoprint.db
    docker compose exec api python -m api.manage stats
    docker compose exec api python -m api.manage purge --days 30
"""
from __future__ import annotations

import argparse
import json
import time

from api.config import Settings
from api.store import Store


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m api.manage")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backup", help="consistent copy of the live database")
    b.add_argument("dest", nargs="?", default=None)
    sub.add_parser("stats", help="user and attempt counts")
    pu = sub.add_parser("purge", help="delete attempt-log rows older than N days")
    pu.add_argument("--days", type=float, required=True)
    args = p.parse_args(argv)

    store = Store(Settings().db)
    if args.cmd == "backup":
        dest = args.dest or str(store.path).replace(".db", time.strftime("-%Y%m%d-%H%M%S.db"))
        print(f"backed up to {store.backup(dest)}")
    elif args.cmd == "stats":
        print(json.dumps(store.stats(), indent=2))
    elif args.cmd == "purge":
        print(f"deleted {store.purge_attempts(args.days)} attempt rows")


if __name__ == "__main__":
    main()
