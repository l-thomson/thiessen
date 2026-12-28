"""Upload a release to Zenodo as an unpublished draft.

The metadata comes from CITATION.cff, rendered to JSON (for example with
`yq -o=json CITATION.cff`). The script creates a deposition, or a new
version of an earlier record, uploads the files and sets the metadata. It
never publishes: the maintainer checks the draft on Zenodo and publishes
it there, which mints the DOI.

Usage:
    python tools/zenodo.py metadata CFF_JSON
    python tools/zenodo.py upload CFF_JSON FILE...

`metadata` prints the deposition metadata. `upload` reads ZENODO_URL
(https://zenodo.org or https://sandbox.zenodo.org), ZENODO_TOKEN and, for
a new version, ZENODO_RECORD: the id of the latest published version.
The token needs the scope deposit:write, and deposit:actions as well when
ZENODO_RECORD is set. CFF_JSON may be `-` for standard input.

API: https://developers.zenodo.org/ (the deposit API).
"""

from __future__ import annotations

import html
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Zenodo takes one licence per record; the notes give the full expression.
LICENCES = {"MIT": "mit", "Apache-2.0": "apache-2.0"}

RESOURCE_TYPES = {
    "article": "publication-article",
    "thesis": "publication-thesis",
    "software": "software",
}

USER_AGENT = "thiessen-release"


def creator(person: dict[str, Any]) -> dict[str, str]:
    """Return a Zenodo creator for a CFF person."""
    out = {"name": f"{person['family-names']}, {person['given-names']}"}
    if "orcid" in person:
        out["orcid"] = person["orcid"].rsplit("/", 1)[-1]
    if "affiliation" in person:
        out["affiliation"] = person["affiliation"]
    return out


def related(cff: dict[str, Any]) -> list[dict[str, str]]:
    """Return the tagged source and the CFF references as related identifiers."""
    out = [
        {
            "identifier": f"{cff['repository-code']}/tree/v{cff['version']}",
            "relation": "isSupplementTo",
            "resource_type": "software",
        }
    ]
    for ref in cff.get("references", []):
        identifier = ref.get("doi") or ref.get("url")
        if identifier is None:
            continue
        out.append(
            {
                "identifier": identifier,
                "relation": "references",
                "resource_type": RESOURCE_TYPES[ref["type"]],
            }
        )
    return out


def metadata(cff: dict[str, Any]) -> dict[str, Any]:
    """Return the deposition metadata for a CFF record."""
    abstract = html.escape(" ".join(cff["abstract"].split()), quote=False)
    licences = cff["license"]
    if isinstance(licences, str):
        licences = [licences]
    return {
        "upload_type": "software",
        "title": cff["title"],
        "version": str(cff["version"]),
        "publication_date": cff["date-released"],
        "creators": [creator(p) for p in cff["authors"]],
        "description": f"<p>{abstract}</p>",
        "access_right": "open",
        "license": LICENCES[licences[0]],
        "notes": f"Licensed under {' OR '.join(licences)}.",
        "keywords": cff.get("keywords", []),
        "related_identifiers": related(cff),
    }


def request(
    method: str,
    url: str,
    token: str,
    body: bytes | None = None,
    content_type: str | None = None,
) -> Any:
    """Send a request to Zenodo and return the decoded JSON reply, if any."""
    headers = {"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT}
    if content_type is not None:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            text = resp.read()
    except urllib.error.HTTPError as err:
        sys.exit(f"{method} {url}: {err.code}\n{err.read().decode(errors='replace')}")
    return json.loads(text) if text else None


def send_json(method: str, url: str, token: str, payload: Any) -> Any:
    """Send a JSON body to Zenodo."""
    body = json.dumps(payload).encode()
    return request(method, url, token, body, "application/json")


def draft(base: str, token: str, record: str | None) -> dict[str, Any]:
    """Create an empty draft, or a new version of `record` with no files."""
    if record is None:
        dep: dict[str, Any] = send_json(
            "POST", f"{base}/api/deposit/depositions", token, {}
        )
        return dep
    # The action returns the earlier record; the new draft starts with a
    # copy of its files, which are replaced.
    earlier = request(
        "POST", f"{base}/api/deposit/depositions/{record}/actions/newversion", token
    )
    dep = request("GET", earlier["links"]["latest_draft"], token)
    assert isinstance(dep, dict)
    for f in dep.get("files", []):
        request("DELETE", f"{dep['links']['self']}/files/{f['id']}", token)
    return dep


def upload(cff: dict[str, Any], files: list[Path]) -> None:
    """Upload `files` with the metadata of `cff` as an unpublished draft."""
    base = os.environ["ZENODO_URL"].rstrip("/")
    token = os.environ["ZENODO_TOKEN"]
    record = os.environ.get("ZENODO_RECORD") or None
    meta = metadata(cff)
    dep = draft(base, token, record)
    for path in files:
        with path.open("rb") as fh:
            request(
                "PUT",
                f"{dep['links']['bucket']}/{path.name}",
                token,
                fh.read(),
                "application/octet-stream",
            )
    dep = send_json("PUT", dep["links"]["self"], token, {"metadata": meta})
    link = dep["links"].get("latest_draft_html") or dep["links"]["html"]
    print(f"Draft deposition {dep['id']}: {link}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(f"Zenodo draft for {meta['version']}: {link}\n")


def main(argv: list[str]) -> None:
    """Run the command line."""
    if len(argv) < 2 or argv[0] not in {"metadata", "upload"}:
        sys.exit(__doc__)
    source = sys.stdin if argv[1] == "-" else open(argv[1], encoding="utf-8")
    with source:
        cff = json.load(source)
    if argv[0] == "metadata":
        print(json.dumps(metadata(cff), indent=2, ensure_ascii=False))
        return
    files = [Path(p) for p in argv[2:]]
    if not files:
        sys.exit("upload needs at least one file")
    upload(cff, files)


if __name__ == "__main__":
    main(sys.argv[1:])
