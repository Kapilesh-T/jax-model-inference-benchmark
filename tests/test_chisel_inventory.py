"""Nonprivileged regression tests for scanner inventory generation."""
import json
import sys

import pytest

from scripts import chisel_inventory


def test_empty_manifest_fails_closed(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.jsonwall"
    manifest.write_text("")
    output = tmp_path / "status"
    monkeypatch.setattr(sys, "argv", ["chisel_inventory.py", str(manifest),
                                      str(tmp_path / "native.deb"), str(output)])
    with pytest.raises(ValueError, match="Incomplete Chisel manifest"):
        chisel_inventory.main()
    assert not output.exists()


def test_duplicate_chisel_package_fails_closed(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.jsonwall"
    entry = {"kind": "package", "name": "libexample", "version": "1.0",
             "arch": "amd64"}
    records = [{"count": 3}, entry, dict(entry)]
    manifest.write_text("\n".join(json.dumps(row) for row in records))
    output = tmp_path / "status"
    monkeypatch.setattr(sys, "argv", ["chisel_inventory.py", str(manifest),
                                      str(tmp_path / "native.deb"), str(output)])
    monkeypatch.setattr(chisel_inventory, "command", lambda *args:
                        "Package: libexample\nVersion: 1.0\nArchitecture: amd64\n")
    with pytest.raises(ValueError, match="Duplicate Chisel package entry"):
        chisel_inventory.main()
    assert not output.exists()
