"""Mirror the parts of the Pickleball Drive folder the pipeline needs onto local disk, and push its results back.

Colab mounts Google Drive as a folder. Modal can't, so before a run we copy what the pipeline reads (App/, the match
files, the debug files, the ball model) and put empty placeholders for the videos (only names matter until a match
is picked); then the chosen videos are downloaded for real. After the run, every local change goes back to Drive:
new and changed files are uploaded (a file that already exists on Drive is updated in place, never duplicated), and
files the pipeline moved (Inbox -> Processed, corrections -> corrections-old, Deleted/) are moved on Drive too, so
nothing big is uploaded twice. Nothing on Drive is ever deleted.

Signs in as John with a saved Google token (a service account can't own files in a personal Drive)."""
from __future__ import annotations

import hashlib
import io
import os

FOLDER = "application/vnd.google-apps.folder"
PLACEHOLDER = "__placeholder__"
# What to copy down. Videos and other big or write-only files get empty placeholders instead: the pipeline only needs
# their names (to find work, or to move them to Processed/ or Deleted/). Everything else stays on Drive untouched.
PULL = ("App/", "Data/matches/", "BallTracking/ballnet.pt")
PULL_SUFFIX = {"Data/logs/": ".debug.json"}
PLACEHOLD = ("Inbox/", "Processed/", "Data/video/", "Data/logs/")


class GoogleDrive:
    """The few Drive API calls the sync needs (googleapiclient, offline token from the environment)."""

    def __init__(self):
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
        creds = Credentials(None, refresh_token=os.environ["GOOGLE_REFRESH_TOKEN"], client_id=os.environ["GOOGLE_CLIENT_ID"],
                            client_secret=os.environ["GOOGLE_CLIENT_SECRET"], token_uri="https://oauth2.googleapis.com/token",
                            scopes=["https://www.googleapis.com/auth/drive"])
        self.s = build("drive", "v3", credentials=creds, cache_discovery=False)

    def find_root(self, name="Pickleball"):
        q = f"name = '{name}' and 'root' in parents and mimeType = '{FOLDER}' and trashed = false"
        got = self.s.files().list(q=q, fields="files(id)").execute().get("files", [])
        if not got:
            raise RuntimeError(f"No folder called {name} at the top of My Drive")
        return got[0]["id"]

    def children(self, folder_id):
        out, page = [], None
        while True:
            r = self.s.files().list(q=f"'{folder_id}' in parents and trashed = false", pageSize=1000, pageToken=page,
                                    fields="nextPageToken, files(id, name, mimeType, md5Checksum, size)").execute()
            out += r.get("files", [])
            page = r.get("nextPageToken")
            if not page:
                return out

    def find(self, folder_id, name):
        """Id of a file with this name in the folder right now, or None."""
        q = f"'{folder_id}' in parents and name = '{name.replace(chr(39), chr(92) + chr(39))}' and trashed = false"
        got = self.s.files().list(q=q, fields="files(id)").execute().get("files", [])
        return got[0]["id"] if got else None

    def trash(self, file_id):
        self.s.files().update(fileId=file_id, body={"trashed": True}).execute()

    def download(self, file_id, path):
        from googleapiclient.http import MediaIoBaseDownload
        with io.FileIO(path, "wb") as fh:
            dl = MediaIoBaseDownload(fh, self.s.files().get_media(fileId=file_id), chunksize=64 * 1024 * 1024)
            done = False
            while not done:
                _, done = dl.next_chunk()

    def upload(self, parent_id, name, path):
        from googleapiclient.http import MediaFileUpload
        media = MediaFileUpload(path, resumable=os.path.getsize(path) > 5e6, chunksize=64 * 1024 * 1024)
        return self.s.files().create(body={"name": name, "parents": [parent_id]}, media_body=media, fields="id").execute()["id"]

    def update(self, file_id, path):
        from googleapiclient.http import MediaFileUpload
        media = MediaFileUpload(path, resumable=os.path.getsize(path) > 5e6, chunksize=64 * 1024 * 1024)
        self.s.files().update(fileId=file_id, media_body=media).execute()

    def move(self, file_id, old_parent, new_parent, new_name):
        self.s.files().update(fileId=file_id, addParents=new_parent, removeParents=old_parent, body={"name": new_name}).execute()

    def mkdir(self, parent_id, name):
        return self.s.files().create(body={"name": name, "parents": [parent_id], "mimeType": FOLDER}, fields="id").execute()["id"]


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _flat(rel, d):
    return rel.startswith(d) and "/" not in rel[len(d):]


def _wanted(rel):
    if any(rel == p or rel.startswith(p) for p in PULL):
        return "pull"
    if any(_flat(rel, d) and rel.endswith(sfx) for d, sfx in PULL_SUFFIX.items()):
        return "pull"
    if any(_flat(rel, d) for d in PLACEHOLD):
        return "placeholder"
    return None


class Mirror:
    """remote: {rel path: {id, parent}} for every file under the Pickleball folder; folders: {rel dir: id}.
    before: {rel path: (md5 or PLACEHOLDER, inode)} for what was copied down. A file the pipeline moves keeps its
    inode (same disk), which is how push tells a move (Inbox -> Processed, -> Deleted/, renamed too) from a new file."""

    def __init__(self, drive, local_root, log=print):
        self.d, self.root, self.log = drive, local_root, log
        self.remote, self.folders, self.before = {}, {}, {}

    def _path(self, rel):
        return os.path.join(self.root, rel)

    def scan(self):
        rid = self.d.find_root()
        self.folders = {"": rid}
        stack = [("", rid)]
        while stack:
            rel_dir, fid = stack.pop()
            for f in self.d.children(fid):
                rel = f"{rel_dir}{f['name']}"
                if f["mimeType"] == FOLDER:
                    self.folders[rel] = f["id"]
                    stack.append((rel + "/", f["id"]))
                elif rel not in self.remote:  # duplicate names on Drive: the first one wins
                    self.remote[rel] = {"id": f["id"], "parent": fid}

    def _remember(self, rel, placeholder=False):
        path = self._path(rel)
        self.before[rel] = (PLACEHOLDER if placeholder else _md5(path), os.stat(path).st_ino)

    def pull(self, skip=()):
        self.scan()
        for d in ("Inbox", "Processed", "App", "App/corrections", "Data/matches", "Data/logs", "Data/video"):
            os.makedirs(self._path(d), exist_ok=True)
        n = p = 0
        for rel, f in sorted(self.remote.items()):
            how = _wanted(rel)
            if not how or rel.startswith(tuple(skip)):
                continue
            path = self._path(rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if how == "pull":
                self.d.download(f["id"], path)
                n += 1
            else:
                open(path, "wb").close()
                p += 1
            self._remember(rel, placeholder=how != "pull")
        self.log(f"Copied {n} files from Drive and listed {p} others (videos and logs) by name.")

    def fetch_video(self, rel):
        """Replace a placeholder with the real video (same file, so its inode stays)."""
        self.log(f"Downloading {rel} from Drive...")
        self.d.download(self.remote[rel]["id"], self._path(rel))
        self._remember(rel)

    def _local(self):
        out = {}
        for dp, _, files in os.walk(self.root):
            for fn in files:
                path = os.path.join(dp, fn)
                rel = os.path.relpath(path, self.root).replace(os.sep, "/")
                st = os.stat(path)
                out[rel] = (st.st_ino, st.st_size)
        return out

    def _folder(self, rel_dir):
        if rel_dir in self.folders:
            return self.folders[rel_dir]
        parent, _, name = rel_dir.rpartition("/")
        self.folders[rel_dir] = self.d.mkdir(self._folder(parent), name)
        return self.folders[rel_dir]

    def _changed(self, rel, was):
        """Does the local file differ from what was copied down (a placeholder that got real content counts)?"""
        size = os.path.getsize(self._path(rel))
        return size > 0 if was == PLACEHOLDER else _md5(self._path(rel)) != was

    def push(self):
        now = self._local()
        gone = [rel for rel in self.before if rel not in now]
        new = sorted(rel for rel in now if rel not in self.before)
        n = {"uploaded": 0, "updated": 0, "moved": 0}
        for rel in new:
            ino = now[rel][0]
            src = next((g for g in gone if g in self.remote and self.before[g][1] == ino), None)
            if src is None and now[rel][1] > 0:  # moved by copying: same content as a file that vanished
                h = _md5(self._path(rel))
                src = next((g for g in gone if g in self.remote and self.before[g][0] == h), None)
            rel_dir, _, name = rel.rpartition("/")
            if src is not None:
                gone.remove(src)
                f = self.remote.pop(src)
                self.d.move(f["id"], f["parent"], self._folder(rel_dir), name)
                self.remote[rel] = {**f, "parent": self.folders[rel_dir]}
                n["moved"] += 1
                if self._changed(rel, self.before[src][0]):
                    self.d.update(f["id"], self._path(rel))
                    n["updated"] += 1
            elif rel in self.remote:  # on Drive but not copied down: update in place, never a second copy
                self.d.update(self.remote[rel]["id"], self._path(rel))
                n["updated"] += 1
            else:
                folder = self._folder(rel_dir)
                fid = self.d.find(folder, name)  # someone (another run) may have made it since we looked
                if fid:
                    self.d.update(fid, self._path(rel))
                    self.remote[rel] = {"id": fid, "parent": folder}
                    n["updated"] += 1
                else:
                    self.remote[rel] = {"id": self.d.upload(folder, name, self._path(rel)), "parent": folder}
                    n["uploaded"] += 1
        for rel, (was, _) in self.before.items():
            if rel in now and self._changed(rel, was):
                self.d.update(self.remote[rel]["id"], self._path(rel))
                n["updated"] += 1
        self.log(f"Saved to Drive: {n['uploaded']} new, {n['updated']} updated, {n['moved']} moved."
                 + (f" Left alone on Drive (removed only here): {', '.join(gone)}." if gone else ""))
        return {**n, "gone": gone}
