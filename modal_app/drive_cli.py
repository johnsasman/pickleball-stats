"""Tiny Drive helper for lab runs (paths are relative to the Pickleball folder):
  python -m modal_app.drive_cli get Processed/IMG_4789.MOV /lab/IMG_4789.MOV
  python -m modal_app.drive_cli put /lab/out.json results/out.json   -> Pickleball/Lab/results/out.json (only under Lab/)
"""
import os
import sys

from modal_app.drive_sync import GoogleDrive, Mirror


def main(argv):
    cmd, a, b = argv
    m = Mirror(GoogleDrive(), "/tmp/unused", print)
    m.scan()
    if cmd == "get":
        if a not in m.remote:
            sys.exit(f"Not on Drive: Pickleball/{a}")
        os.makedirs(os.path.dirname(b) or ".", exist_ok=True)
        m.d.download(m.remote[a]["id"], b)
        print(f"Got Pickleball/{a} -> {b} ({os.path.getsize(b) / 1e6:.1f} MB)")
    elif cmd == "put":
        rel = "Lab/" + b
        rel_dir, _, name = rel.rpartition("/")
        if rel in m.remote:
            m.d.update(m.remote[rel]["id"], a)
        else:
            m.d.upload(m._folder(rel_dir), name, a)
        print(f"Saved {a} -> Pickleball/{rel}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
