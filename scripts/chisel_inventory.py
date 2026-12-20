"""Translate Chisel package records into Debian scanner metadata, fail closed."""
import json
import subprocess
import sys
from pathlib import Path


def command(*args: str) -> str:
    return subprocess.check_output(args, text=True)  # noqa: S603 -- fixed dpkg commands, no shell


def fields(record: str) -> dict[str, str]:
    return dict(line.split(": ", 1) for line in record.splitlines()
                if not line.startswith((" ", "\t")) and ": " in line)


def status(record: str) -> str:
    lines = [line for line in record.strip().splitlines()
             if not line.startswith("Status:")]
    return "\n".join(lines + ["Status: install ok installed"])


def main() -> None:
    manifest, deb, output = map(Path, sys.argv[1:])
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    if not records or records[0].get("count") != len(records):
        raise ValueError("Incomplete Chisel manifest")
    packages = [row for row in records if row.get("kind") == "package"]
    if not packages:
        raise ValueError("Missing OS inventory")
    metadata = {}
    for package in packages:
        name, version, arch = (package[key] for key in ("name", "version", "arch"))
        key = (name, arch)
        if key in metadata:
            raise ValueError(f"Duplicate Chisel package entry: {name} {arch}")
        choices = command("apt-cache", "show", f"{name}={version}").strip().split("\n\n")
        match = next((entry for entry in choices
                      if fields(entry).get("Package") == name
                      and fields(entry).get("Version") == version
                      and fields(entry).get("Architecture") == arch), None)
        if match is None:
            raise ValueError(f"Exact metadata unavailable: {name} {version} {arch}")
        metadata[key] = status(match)
    extra = command("dpkg-deb", "-f", str(deb))
    info = fields(extra)
    if info["Package"] != "libstdc++6":
        raise ValueError("Unexpected native package")
    key = (info["Package"], info["Architecture"])
    if key in metadata:
        raise ValueError("Unexpected existing libstdc++ slice")
    metadata[key] = status(extra)
    output.write_text("\n\n".join(metadata.values()) + "\n\n")
    print(f"Recorded {len(metadata)} OS packages for scanning")


if __name__ == "__main__":
    main()
