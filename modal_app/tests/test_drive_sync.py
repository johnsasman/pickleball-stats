"""The Drive mirror against an in-memory fake Drive: python -m unittest modal_app.tests.test_drive_sync"""
import json
import os
import shutil
import tempfile
import unittest

from modal_app.drive_sync import FOLDER, Mirror


class FakeDrive:
    def __init__(self):
        self.f, self.n, self.calls = {}, 0, []
        self.root = self.mkdir(None, "Pickleball")

    def _new(self, **kw):
        self.n += 1
        fid = f"id{self.n}"
        self.f[fid] = kw
        return fid

    def mkdir(self, parent, name):
        return self._new(name=name, parent=parent, mime=FOLDER, data=None)

    def put(self, rel, data):
        parent = self.root
        *dirs, name = rel.split("/")
        for d in dirs:
            parent = next((i for i, v in self.f.items() if v["parent"] == parent and v["name"] == d), None) or self.mkdir(parent, d)
        return self._new(name=name, parent=parent, mime="file", data=data)

    def path_of(self, fid):
        parts, cur = [], fid
        while self.f[cur]["parent"] is not None:
            parts.append(self.f[cur]["name"])
            cur = self.f[cur]["parent"]
        return "/".join(reversed(parts))

    def files(self):
        return {self.path_of(i): (i, v["data"]) for i, v in self.f.items() if v["mime"] != FOLDER}

    # the GoogleDrive interface
    def find_root(self, name="Pickleball"):
        return self.root

    def children(self, fid):
        return [{"id": i, "name": v["name"], "mimeType": v["mime"]} for i, v in self.f.items() if v["parent"] == fid]

    def find(self, folder, name):
        return next((i for i, v in self.f.items() if v["parent"] == folder and v["name"] == name), None)

    def download(self, fid, path):
        self.calls.append(("download", self.path_of(fid)))
        with open(path, "wb") as fh:
            fh.write(self.f[fid]["data"])

    def upload(self, parent, name, path):
        self.calls.append(("upload", name))
        return self._new(name=name, parent=parent, mime="file", data=open(path, "rb").read())

    def update(self, fid, path):
        self.calls.append(("update", self.path_of(fid)))
        self.f[fid]["data"] = open(path, "rb").read()

    def move(self, fid, old_parent, new_parent, new_name):
        assert self.f[fid]["parent"] == old_parent
        self.calls.append(("move", self.path_of(fid)))
        self.f[fid].update(parent=new_parent, name=new_name)


class MirrorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = os.path.join(self.tmp, "Pickleball")
        d = self.d = FakeDrive()
        self.ids = {rel: d.put(rel, data) for rel, data in {
            "Inbox/IMG_1.MOV": b"new video" * 1000,
            "Processed/IMG_0.MOV": b"old original",
            "App/setups.json": b"[]",
            "App/deleted.json": json.dumps(["M0"]).encode(),
            "App/corrections/M1.json": b'{"fix": 1}',
            "Data/matches/M0.json": b"{m0}",
            "Data/matches/M1.json": b"{m1}",
            "Data/logs/M1.txt": b"old log",
            "Data/logs/M1.debug.json": b"{dbg}",
            "Data/video/M0.mp4": b"m0 playback",
            "Data/video/M1.mp4": b"m1 playback",
            "Other/notes.txt": b"leave me",
        }.items()}

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_pull_copies_small_files_and_lists_videos(self):
        m = Mirror(self.d, self.root, lambda s: None)
        m.pull()
        P = lambda r: os.path.join(self.root, r)
        self.assertEqual(open(P("App/setups.json"), "rb").read(), b"[]")
        self.assertEqual(open(P("Data/logs/M1.debug.json"), "rb").read(), b"{dbg}")
        for r in ("Inbox/IMG_1.MOV", "Processed/IMG_0.MOV", "Data/video/M1.mp4", "Data/logs/M1.txt"):
            self.assertEqual(os.path.getsize(P(r)), 0, r)
        self.assertFalse(os.path.exists(P("Other/notes.txt")))
        self.assertNotIn(("download", "Inbox/IMG_1.MOV"), self.d.calls)

    def test_a_pipeline_run_lands_on_drive_without_duplicates(self):
        from pipeline.run import tidy_deleted
        m = Mirror(self.d, self.root, lambda s: None)
        m.pull()
        m.fetch_video("Inbox/IMG_1.MOV")
        P = lambda r: os.path.join(self.root, r)
        # what pipeline.run does: tidy deleted matches, process the new video, process M1 again, move files
        tidy_deleted(self.root)
        os.makedirs(P("App/corrections-old"), exist_ok=True)
        shutil.move(P("App/corrections/M1.json"), P("App/corrections-old/M1.20261221.json"))
        open(P("Data/matches/M2.json"), "w").write("{m2}")
        open(P("Data/video/M2.mp4"), "wb").write(b"m2 playback")
        open(P("Data/video/M1.mp4"), "wb").write(b"m1 playback v2")
        open(P("Data/logs/M1.txt"), "w").write("new log")
        open(P("App/setups.json"), "w").write('[{"id": "M2"}]')
        shutil.move(P("Inbox/IMG_1.MOV"), P("Processed/IMG_1.MOV"))
        r = m.push()

        after = self.d.files()
        self.assertEqual(after["Processed/IMG_1.MOV"][0], self.ids["Inbox/IMG_1.MOV"])  # moved, not re-uploaded
        self.assertEqual(after["Processed/IMG_1.MOV"][1], b"new video" * 1000)
        self.assertNotIn("Inbox/IMG_1.MOV", after)
        self.assertEqual(after["Deleted/M0.playback.mp4"], (self.ids["Data/video/M0.mp4"], b"m0 playback"))  # placeholder moved, content kept
        self.assertEqual(after["Deleted/M0.json"][0], self.ids["Data/matches/M0.json"])
        self.assertEqual(after["App/corrections-old/M1.20261221.json"], (self.ids["App/corrections/M1.json"], b'{"fix": 1}'))
        self.assertEqual(after["Data/video/M1.mp4"], (self.ids["Data/video/M1.mp4"], b"m1 playback v2"))
        self.assertEqual(after["Data/logs/M1.txt"], (self.ids["Data/logs/M1.txt"], b"new log"))
        self.assertEqual(after["App/setups.json"][1], b'[{"id": "M2"}]')
        self.assertEqual(after["Data/matches/M2.json"][1], b"{m2}")
        self.assertEqual(after["Data/video/M2.mp4"][1], b"m2 playback")
        self.assertEqual(after["Processed/IMG_0.MOV"][1], b"old original")
        self.assertEqual(after["Other/notes.txt"][1], b"leave me")
        self.assertEqual(len(after), 14)  # the 12 we started with + the new match file and playback video
        self.assertEqual(r["gone"], [])
        self.assertEqual(r["uploaded"], 2)
        self.assertEqual(r["moved"], 4)  # video to Processed, M0 match + playback to Deleted, correction to corrections-old
        self.assertFalse(any(c[0] == "upload" and c[1].endswith(".MOV") for c in self.d.calls))

    def test_a_file_another_run_saved_meanwhile_is_updated_not_doubled(self):
        m = Mirror(self.d, self.root, lambda s: None)
        m.pull()
        self.d.put("Data/matches/M2.json", b"{from the other run}")
        with open(os.path.join(self.root, "Data/matches/M2.json"), "w") as f:
            f.write("{m2}")
        r = m.push()
        self.assertEqual(len([1 for v in self.d.f.values() if v["name"] == "M2.json"]), 1)
        self.assertEqual(self.d.files()["Data/matches/M2.json"][1], b"{m2}")
        self.assertEqual((r["uploaded"], r["updated"]), (0, 1))

    def test_nothing_changed_means_nothing_sent(self):
        m = Mirror(self.d, self.root, lambda s: None)
        m.pull()
        n = len(self.d.calls)
        r = m.push()
        self.assertEqual((r["uploaded"], r["updated"], r["moved"]), (0, 0, 0))
        self.assertEqual(len(self.d.calls), n)


if __name__ == "__main__":
    unittest.main()
