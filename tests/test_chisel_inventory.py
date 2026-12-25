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
    with pytest.raises(ValueError, match="Duplicate Chisel package entry"):
        chisel_inventory.main()
    assert not output.exists()


def test_inventory_uses_exact_manifest_versions(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.jsonwall"
    records = [
        {"count": 2},
        {"kind": "package", "name": "libc6", "version": "2.39-0ubuntu8.13",
         "arch": "amd64"},
    ]
    manifest.write_text("\n".join(json.dumps(row) for row in records))
    output = tmp_path / "status"
    deb = tmp_path / "libstdc++6.deb"
    monkeypatch.setattr(sys, "argv", ["chisel_inventory.py", str(manifest),
                                      str(deb), str(output)])
    monkeypatch.setattr(
        chisel_inventory, "command",
        lambda *args: "Package: libstdc++6\nVersion: 14.2.0-4ubuntu2~24.04\n"
                      "Architecture: amd64\n",
    )

    chisel_inventory.main()

    result = output.read_text()
    assert "Package: libc6\nVersion: 2.39-0ubuntu8.13\nArchitecture: amd64" in result
    assert "Package: libstdc++6\nVersion: 14.2.0-4ubuntu2~24.04\nArchitecture: amd64" in result
    assert result.count("Status: install ok installed") == 2


def test_invalid_manifest_package_metadata_fails_closed():
    with pytest.raises(ValueError, match="Invalid Chisel package metadata"):
        chisel_inventory.status("libc6", "2.39\nStatus: malicious", "amd64")
