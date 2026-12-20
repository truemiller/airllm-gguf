"""Check locked package sources and query OSV for every resolved version."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


PYPI = "https://pypi.org/simple"
TORCH_INDEXES = {
    "https://download.pytorch.org/whl/cpu",
    "https://download.pytorch.org/whl/cu130",
}
HASH = re.compile(r"sha256:[a-f0-9]{64}")


def check_lock(lock: dict, profile: str) -> set[tuple[str, str]]:
    packages = set()
    for entry in lock["package"]:
        name, version, source = entry["name"], entry["version"], entry["source"]
        if (name == "airllm-gguf" and source == {"editable": "../../"}
                or name == f"airllm-gguf-{profile}-environment" and source == {"virtual": "."}):
            continue
        index = source.get("registry", "").rstrip("/")
        if index == PYPI:
            hosts = {"files.pythonhosted.org"}
        elif index in TORCH_INDEXES and name in {"torch", "torchvision"}:
            hosts = {"download.pytorch.org", "download-r2.pytorch.org"}
            expected = "cpu" if profile == "cpu" else "cu130"
            if not index.endswith("/" + expected) or not version.endswith("+" + expected):
                raise ValueError(f"Unexpected PyTorch build in the {profile} profile: {name} {version}")
        else:
            raise ValueError(f"Unexpected registry for {name} {version}: {source}")
        wheels = entry.get("wheels", [])
        if not wheels:
            raise ValueError(f"No locked wheels for {name} {version}")
        archives = wheels + ([entry["sdist"]] if "sdist" in entry else [])
        for archive in archives:
            url = urlsplit(archive["url"])
            if url.scheme != "https" or url.netloc not in hosts or not HASH.fullmatch(archive.get("hash", "")):
                raise ValueError(f"Unapproved artifact URL or missing SHA-256 for {name} {version}")
        packages.add((name, version))
    if not packages:
        raise ValueError("Empty dependency lock")
    return packages


def audit(packages: set[tuple[str, str]]) -> list[dict]:
    # Search the variant and its upstream release. Advisories may only name the public version.
    queries = sorted(packages | {(name, version.split("+")[0]) for name, version in packages})
    payload = {"queries": [{"package": {"ecosystem": "PyPI", "name": name}, "version": version}
                           for name, version in queries]}
    request = Request(
        "https://api.osv.dev/v1/querybatch",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=40) as response:
        results = json.load(response)["results"]
    findings = []
    for (name, version), result in zip(queries, results, strict=True):
        if result.get("next_page_token"):
            raise ValueError(f"Incomplete OSV response for {name} {version}")
        ids = [advisory["id"] for advisory in result.get("vulns", [])]
        if ids:
            findings.append({"name": name, "version": version, "advisories": ids})
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="*", help="Audit cpu, cuda, or both by default")
    args = parser.parse_args()
    profiles = args.profiles or ["cpu", "cuda"]
    if set(profiles) - {"cpu", "cuda"}:
        parser.error("Profiles must be cpu or cuda")
    directory = Path(__file__).resolve().parents[1] / "environments"
    try:
        inventories = {}
        for profile in profiles:
            with (directory / profile / "uv.lock").open("rb") as source:
                inventories[profile] = check_lock(tomllib.load(source), profile)
        packages = set().union(*inventories.values())
        findings = audit(packages)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Audit incomplete: {error}", file=sys.stderr)
        return 2
    print(json.dumps({
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "profiles": {profile: len(inventory) for profile, inventory in inventories.items()},
        "locked_name_version_pairs": len(packages),
        "findings": findings,
    }, indent=2))
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
