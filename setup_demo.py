"""Local, isolated install. Requires CPython 3.11 or 3.12."""

import os
import sys
import subprocess
import venv
import hashlib
import platform
from pathlib import Path

root = Path(__file__).resolve().parent
os.chdir(root)
venvdir = root / ".jepa-venv"
python = venvdir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def call(*args):
    subprocess.run([str(python), *args], check=True)


def main():
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        print("Use 64-bit Python 3.11 or 3.12 to launch setup_demo.py.")
        return 1
    if sys.maxsize < 2**32:
        print("64-bit Python is required.")
        return 1
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(str(venvdir))
    digest = hashlib.sha256((root / "requirements.txt").read_bytes()).hexdigest()
    mark = venvdir / "ready"
    if not mark.exists() or mark.read_text() != digest:
        print(
            "Installing dependencies in the local .jepa-venv folder. The checkpoint is included.",
            flush=True,
        )
        if sys.platform in ("linux", "win32") and platform.machine().lower() in (
            "x86_64",
            "amd64",
        ):
            call(
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "torch==2.8.0",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
            )
        call(
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "-r",
            "requirements.txt",
        )
        call("-c", "import view, pygame, engine")
        mark.write_text(digest)
    return subprocess.call([str(python), "demo.py", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
