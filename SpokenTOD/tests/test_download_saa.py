"""`scripts/download_dataset.sh saa` must keep the shipped speaker manifest."""

import os
import subprocess
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_dataset.sh"
MANIFEST = "filename,category,cohort,sex,age,country,native_language\n"


def _archive(tmp_path: Path) -> str:
    path = tmp_path / "saa.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("speakers_all.csv", "speakerid,filename\n1,english1\n")
        archive.writestr("recordings/recordings/english1.mp3", b"audio")
    return path.as_uri()


def _download(tmp_path: Path, data_dir: Path, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), "saa"],
        env={
            **os.environ,
            "DATA_DIR": str(data_dir),
            "SAA_URL": _archive(tmp_path),
            "PARALLEL": "0",
            **env,
        },
        capture_output=True,
        text=True,
    )


def test_download_into_checkout_that_holds_only_the_manifest(tmp_path):
    saa = tmp_path / "datasets" / "SpeechAccentArchive"
    saa.mkdir(parents=True)
    (saa / "selected_speakers.csv").write_text(MANIFEST)

    result = _download(tmp_path, tmp_path / "datasets")

    assert result.returncode == 0, result.stderr
    assert (saa / "selected_speakers.csv").read_text() == MANIFEST
    assert (saa / "recordings" / "recordings" / "english1.mp3").exists()


def test_forced_download_keeps_the_manifest(tmp_path):
    saa = tmp_path / "datasets" / "SpeechAccentArchive"
    (saa / "recordings").mkdir(parents=True)
    (saa / "recordings" / "stale.mp3").write_bytes(b"old")
    (saa / "selected_speakers.csv").write_text(MANIFEST)

    result = _download(tmp_path, tmp_path / "datasets", FORCE="1")

    assert result.returncode == 0, result.stderr
    assert (saa / "selected_speakers.csv").read_text() == MANIFEST
    assert not (saa / "recordings" / "stale.mp3").exists()
    assert (saa / "speakers_all.csv").exists()


def test_existing_download_is_not_overwritten_without_force(tmp_path):
    saa = tmp_path / "datasets" / "SpeechAccentArchive"
    saa.mkdir(parents=True)
    (saa / "speakers_all.csv").write_text("kept")
    (saa / "selected_speakers.csv").write_text(MANIFEST)

    result = _download(tmp_path, tmp_path / "datasets")

    assert result.returncode != 0
    assert (saa / "speakers_all.csv").read_text() == "kept"
    assert (saa / "selected_speakers.csv").read_text() == MANIFEST
