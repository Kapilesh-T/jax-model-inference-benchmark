"""Keep wheel build dependencies hash-pinned and the package metadata coherent."""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_build_tool_requirements_have_exact_sha256_hashes():
    lines = (ROOT / "requirements-build-lock.txt").read_text().splitlines()
    pinned = [line for line in lines if line and not line.startswith("#")]
    assert {line.split("==", 1)[0] for line in pinned} == {
        "build", "pyproject-hooks", "setuptools", "wheel",
    }
    for line in pinned:
        assert re.fullmatch(
            r"[a-z][a-z-]*==[0-9][0-9.a-z]* --hash=sha256:[0-9a-f]{64}",
            line,
        )


def test_release_metadata_is_consistent():
    with (ROOT / "pyproject.toml").open("rb") as handle:
        metadata = tomllib.load(handle)
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:rc\d+)?", metadata["project"]["version"])
    assert "setuptools.build_meta" == metadata["build-system"]["build-backend"]
