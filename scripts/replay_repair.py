"""Replay both post-release runs in isolation using the exact frozen study scripts."""

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from toolswap.determinism import content_hash
from toolswap.replay import ArtifactError

# The study pins the three scripts and expects two sibling experiment directories.
# Keep the published results read-only. Recreate the original layout in a scratch folder.
CHECKSUMS = {
    "repair-followup-v1": "sha256:b77c131e22d21db805306daa89519a36e146a54922e65ba2f98d0bcee5292ebe",
    "repair-normalized-v1": (
        "sha256:ec8e927af89c6253541ddd81bee477e5b77e3b545726297a98d424e44563e1bd"
    ),
}


def replay(root: Path) -> None:
    study = root / "repair-normalized-v1"
    for name, digest in CHECKSUMS.items():
        source = Path("results") / name
        if content_hash((source / "SHA256SUMS").read_bytes()) != digest:
            raise ArtifactError(f"Changed checksum manifest in {name}")
        shutil.copytree(source, root / name / "results")
    for name in ("compare_repair.py", "normalize_repair.py", "run_study.py"):
        shutil.copyfile(Path(__file__).parent / "repair" / name, study / name)
    (study / "inputs").mkdir()
    shutil.copyfile(study / "results/protocol.json", study / "inputs/protocol.json")
    subprocess.run([sys.executable, str(study / "run_study.py"), "replay"], check=True)


if __name__ == "__main__":
    with TemporaryDirectory() as scratch:
        replay(Path(scratch).resolve())
