"""Fetch the official INTACT E1 archive once, keeping only the PushT weights."""
import hashlib
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

URL = ("https://huggingface.co/INTACT-JEPA/INTACT/resolve/"
       "51a7ad90193c69b8e247a1cf434d90d4a416ae1f/INTACT/"
       "intact-goal-e1-single-seed0.tar.gz")
ARCHIVE_SHA = "4fc8cd34768ddc431cf0138d8016a1e65330ae1cd5bd060f0846cebe39c0611d"
MEMBER = "checkpoints/intact_goal_pusht_s0_p77_v1/weights_epoch_1.pt"


def download(path):
    print("Downloading the official INTACT checkpoint archive (310 MB)...", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        archive = Path(folder) / "checkpoint.tar.gz"
        with urllib.request.urlopen(URL, timeout=120) as response, archive.open("wb") as f:
            shutil.copyfileobj(response, f)
        with archive.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA:
                raise ValueError("INTACT archive checksum mismatch")
        weight = Path(folder) / path.name
        with tarfile.open(archive, "r:gz") as bundle:
            with bundle.extractfile(MEMBER) as src, weight.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        weight.replace(path)
