"""Translate the exact Chisel manifest into Debian scanner metadata."""
import json
import subprocess
import sys
from pathlib import Path


def command(*args: str) -> str:
    return subprocess.check_output(args, text=True)  # noqa: S603 -- fixed dpkg command, no shell


def status(package: str, version: str, arch: str) -> str:
    """Create the required dpkg status fields from the image's own manifest."""
    values = (package, version, arch)
    if any(not isinstance(value, str) or not value or "\n" in value for value in values):
        raise ValueError("Invalid Chisel package metadata")
    return (
        f"Package: {package}\n"
        f"Version: {version}\n"
        f"Architecture: {arch}\n"
        "Status: install ok installed"
    )


def main() -> None:
    manifest, deb, output = map(Path, sys.argv[1:])
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    if not records or records[0].get("count") != len(records):
        raise ValueError("Incomplete Chisel manifest")
    packages = [row for row in records if row.get("kind") == "package"]
    if not packages:
        raise ValueError("Missing OS inventory")

    metadata: dict[tuple[str, str], str] = {}
    for package in packages:
        name, version, arch = (package.get(key) for key in ("name", "version", "arch"))
        record = status(name, version, arch)
        key = (name, arch)
        if key in metadata:
            raise ValueError(f"Duplicate Chisel package entry: {name} {arch}")
        metadata[key] = record

    # The extra native library is not part of the base Chisel manifest. Read
    # its exact installed package identity from the downloaded .deb itself.
    extra = command("dpkg-deb", "-f", str(deb))
    fields = dict(line.split(": ", 1) for line in extra.splitlines()
                  if ": " in line and not line.startswith((" ", "\t")))
    if fields.get("Package") != "libstdc++6":
        raise ValueError("Unexpected native package")
    key = (fields.get("Package", ""), fields.get("Architecture", ""))
    if key in metadata:
        raise ValueError("Unexpected existing libstdc++ slice")
    metadata[key] = status(key[0], fields.get("Version", ""), key[1])

    output.write_text("\n\n".join(metadata.values()) + "\n\n")
    print(f"Recorded {len(metadata)} OS packages for scanning")


if __name__ == "__main__":
    main()
