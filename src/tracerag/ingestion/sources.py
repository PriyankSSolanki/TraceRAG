from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


def _pdf_urls(record: dict, session: requests.Session) -> list[tuple[str, str]]:
    url = record["source_url"]
    if url.lower().split("?")[0].endswith(".pdf"):
        return [(url, Path(url.split("?")[0]).name or record["document_id"] + ".pdf")]
    response = session.get(url, timeout=45)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    terms = [word.casefold() for word in re.findall(r"[A-Za-z]+", record["name"])
             if len(word) > 3]
    anchors = []
    for anchor in soup.find_all("a", href=True):
        href = urljoin(url, anchor["href"])
        if ".pdf" not in href.lower():
            continue
        label = f"{anchor.get_text(' ', strip=True)} {href}".casefold()
        hits = sum(term in label for term in terms)
        boost = 3 if "compendium" in label else 0
        anchors.append((hits + boost, anchor.get_text(" ", strip=True) or Path(href).name, href))
    if not anchors:
        raise ValueError(f"No PDF links found at {url}; download manually and place in data/raw")
    anchors.sort(reverse=True)
    if record.get("download_all_pdfs"):
        matches = [(label, href) for score, label, href in anchors if score > 0]
        if not matches:
            raise ValueError(f"No matching PDF links found at {url}; download manually")
        result = []
        for label, href in matches:
            basename = re.sub(r"[^A-Za-z0-9._-]+", "_", label)[:100]
            if not basename.lower().endswith(".pdf"):
                basename += ".pdf"
            result.append((href, basename))
        return result
    if anchors[0][0] == 0:
        raise ValueError(f"Could not identify the correct PDF on {url}; download manually")
    return [(anchors[0][2], Path(anchors[0][2].split("?")[0]).name)]


def download_sources(catalog_path: str | Path, raw_dir: str | Path) -> list[dict]:
    catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    target = Path(raw_dir)
    target.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "TraceRAG research ingestion/0.1 (source attribution enabled)"
    manifest = []
    for record in catalog:
        if not record.get("download", False):
            continue
        try:
            pdfs = _pdf_urls(record, session)
        except (ValueError, requests.RequestException) as error:
            manifest.append({**record, "download_status": "needs_manual_download",
                             "download_note": str(error)})
            continue
        for number, (pdf_url, basename) in enumerate(pdfs, 1):
            response = session.get(pdf_url, timeout=90)
            response.raise_for_status()
            filename = f"{record['document_id']}-{number:02d}-{basename}"
            path = target / filename
            path.write_bytes(response.content)
            manifest.append({**record, "download_url": pdf_url, "local_path": filename,
                             "bytes": len(response.content)})
    (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    return manifest

