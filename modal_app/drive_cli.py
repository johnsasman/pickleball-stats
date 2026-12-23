"""Tiny Drive helper for lab runs (paths are relative to the Pickleball folder):
  python -m modal_app.drive_cli get Processed/IMG_4789.MOV /lab/IMG_4789.MOV
  python -m modal_app.drive_cli put /lab/out.json results/out.json   -> Pickleball/Lab/results/out.json (only under Lab/)
  python -m modal_app.drive_cli ballmodel /lab/new.pt ballnet-old-2026-12-22.pt
        switch the production ball model: renames BallTracking/ballnet.pt to the backup name, uploads the new one
  python -m modal_app.drive_cli dupes [trash]   list files with the same name in the same folder (Data/, App/);
                                                 with "trash", move all but the newest copy to Drive's trash (30-day undo)
"""
import os
import sys

from modal_app.drive_sync import GoogleDrive, Mirror


def dupes(trash=False):
    from collections import defaultdict
    d = GoogleDrive()
    m = Mirror(d, "/tmp/unused", print)
    m.scan()
    for rel_dir, fid in sorted(m.folders.items()):
        if not rel_dir.startswith(("Data", "App")):
            continue
        groups = defaultdict(list)
        page = None
        while True:
            r = d.s.files().list(q=f"'{fid}' in parents and trashed = false and mimeType != 'application/vnd.google-apps.folder'",
                                 pageSize=1000, pageToken=page, fields="nextPageToken, files(id, name, modifiedTime, size, md5Checksum)").execute()
            for f in r.get("files", []):
                groups[f["name"]].append(f)
            page = r.get("nextPageToken")
            if not page:
                break
        for name, fs in sorted(groups.items()):
            if len(fs) < 2:
                continue
            fs.sort(key=lambda f: f["modifiedTime"], reverse=True)
            print(f"{rel_dir}/{name}: {len(fs)} copies; keeping {fs[0]['modifiedTime']} ({fs[0].get('size')} bytes)")
            for f in fs[1:]:
                same = "same content" if f.get("md5Checksum") == fs[0].get("md5Checksum") else "different content"
                print(f"   {'trashing' if trash else 'extra'}: {f['modifiedTime']} ({f.get('size')} bytes, {same})")
                if trash:
                    d.trash(f["id"])


def main(argv):
    if argv and argv[0] == "dupes":
        return dupes(trash=argv[1:2] == ["trash"])
    cmd, a, b = argv
    m = Mirror(GoogleDrive(), "/tmp/unused", print)
    m.scan()
    if cmd == "get":
        if a not in m.remote:
            sys.exit(f"Not on Drive: Pickleball/{a}")
        os.makedirs(os.path.dirname(b) or ".", exist_ok=True)
        m.d.download(m.remote[a]["id"], b)
        print(f"Got Pickleball/{a} -> {b} ({os.path.getsize(b) / 1e6:.1f} MB)")
    elif cmd == "ballmodel":
        cur = "BallTracking/ballnet.pt"
        if f"BallTracking/{b}" in m.remote:
            sys.exit(f"Backup name already used: Pickleball/BallTracking/{b}")
        folder = m._folder("BallTracking")
        if cur in m.remote:
            m.d.move(m.remote[cur]["id"], folder, folder, b)
            print(f"Kept the old model as Pickleball/BallTracking/{b}")
        m.d.upload(folder, "ballnet.pt", a)
        print(f"New ball model -> Pickleball/{cur}")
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
