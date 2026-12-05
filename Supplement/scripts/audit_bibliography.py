"""Check bibliography DOI metadata against Crossref; this does not verify claims."""
import csv
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent.parent
BIB = HERE / "bibliography.csv"
SOURCE_MAP = HERE / "equation-source-map.csv"
OUT_BIB = HERE / "bibliography_audit.csv"
OUT_MAP = HERE / "equation_source_audit.csv"


def crossref_record(doi):
    url = "https://api.crossref.org/works/" + quote(doi, safe="/")
    request = Request(url, headers={"User-Agent": "RJSI-EKF-reference-check/1.0"})
    try:
        with urlopen(request, timeout=20) as response:
            import json
            payload = json.loads(response.read().decode("utf-8"))
        record = payload["message"]
        authors = "; ".join(
            " ".join(filter(None, (author.get("given"), author.get("family"))))
            for author in record.get("author", [])
        )
        date = (record.get("published-print") or record.get("published-online")
                or record.get("issued") or {}).get("date-parts", [[None]])[0]
        year = date[0] if date else ""
        return {
            "crossref_status": "found",
            "crossref_doi": record.get("DOI", ""),
            "crossref_title": (record.get("title") or [""])[0],
            "crossref_authors": authors,
            "crossref_venue": (record.get("container-title") or [""])[0],
            "crossref_year": year or "",
            "metadata_access": "Crossref metadata retrieved",
        }
    except (HTTPError, URLError, TimeoutError, OSError, KeyError, ValueError) as error:
        return {
            "crossref_status": f"lookup failed: {type(error).__name__}: {error}",
            "crossref_doi": "",
            "crossref_title": "",
            "crossref_authors": "",
            "crossref_venue": "",
            "crossref_year": "",
            "metadata_access": "not retrieved",
        }


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def normalize(text):
    return "".join(character.lower() for character in text if character.isalnum())


def compare_record(reference, record):
    match = re.search(r'(?<!\\)["“](.+?)["”]', reference)
    if not match or record["crossref_status"] != "found":
        return "not compared", "not compared"
    expected_title = normalize(match.group(1).replace(r"\&", "&"))
    actual_title = normalize(record["crossref_title"])
    title_match = (SequenceMatcher(None, expected_title, actual_title).ratio()
                   >= 0.9)
    reference_without_doi = re.split(r"\bdoi\s*:", reference, maxsplit=1,
                                     flags=re.IGNORECASE)[0]
    year_matches = re.findall(
        r"\b(?:19|20)\d{2}\b", reference_without_doi[match.end():])
    expected_year = year_matches[-1] if year_matches else ""
    actual_year = str(record["crossref_year"])
    return ("match" if title_match else "mismatch",
            "match" if expected_year and expected_year == actual_year
            else "mismatch" if expected_year else "not compared")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    bibliography = read_csv(BIB)
    if not bibliography:
        raise ValueError(f"Bibliography is empty: {BIB}")

    lookup = {}
    audit_rows = []
    for row in bibliography:
        key = row["key"].strip()
        doi = row.get("doi", "").strip()
        if doi:
            record = crossref_record(doi)
            time.sleep(0.12)
            record["doi_identity"] = (
                "match" if record["crossref_doi"].lower() == doi.lower()
                else "mismatch"
            ) if record["crossref_status"] == "found" else "not verified"
        else:
            record = {
                "crossref_status": "no DOI listed",
                "crossref_doi": "",
                "crossref_title": "",
                "crossref_authors": "",
                "crossref_venue": "",
                "crossref_year": "",
                "metadata_access": "no DOI; source identity, publisher, and locator not independently checked",
                "doi_identity": "not applicable",
            }
        title_match, year_match = compare_record(
            row.get("full_reference", ""), record)
        audited = {
            "key": key,
            "listed_doi": doi,
            "reference": row.get("full_reference", ""),
            **record,
            "title_match": title_match,
            "year_match": year_match,
            "claim_support": "not verified: cited source text was not checked",
        }
        audit_rows.append(audited)
        lookup[key] = audited
    write_csv(OUT_BIB, audit_rows)

    map_rows = []
    for source_row in read_csv(SOURCE_MAP):
        source_text = source_row.get("source_keys (resolve in bibliography.csv)",
                                     source_row.get("source_keys", ""))
        source_keys = [key for key in lookup if re.search(
            rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])", source_text)]
        if not source_keys:
            source_keys = ["(no bibliography key resolved)"]
        for key in source_keys:
            audited = lookup.get(key, {})
            map_rows.append({
                "result_or_relation": source_row.get("result_or_relation", ""),
                "source_key": key,
                "locator": source_row.get("locator", ""),
                "listed_doi": audited.get("listed_doi", ""),
                "metadata_status": audited.get("crossref_status", "not a bibliography key"),
                "doi_identity": audited.get("doi_identity", "not checked"),
                "title_match": audited.get("title_match", "not checked"),
                "year_match": audited.get("year_match", "not checked"),
                "metadata_access": audited.get("metadata_access", "not applicable"),
                "claim_support": "not verified: source text/locator not checked",
            })
    if map_rows:
        write_csv(OUT_MAP, map_rows)
    print(f"Audited {len(audit_rows)} bibliography entries.")
    print(f"Wrote {OUT_BIB.name} and {len(map_rows)} source-map audit rows.")
    failed = sum(row["crossref_status"].startswith("lookup failed")
                 for row in audit_rows)
    mismatches = sum(
        row["doi_identity"] == "mismatch"
        or row["title_match"] == "mismatch"
        or row["year_match"] == "mismatch"
        for row in audit_rows
    )
    print(f"Crossref lookup failures: {failed}; metadata mismatches: {mismatches}.")
    print("Claim-level support remains unverified without checking source text.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
