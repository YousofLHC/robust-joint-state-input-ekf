"""Find Crossref records for manuscript citations missing from the source map CSV."""
import csv
import json
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
MANUSCRIPT = ROOT / "manuscript.tex"
SUPPLEMENT = Path(__file__).resolve().parents[1]
BIB = SUPPLEMENT / "bibliography.csv"
OUT = SUPPLEMENT / "missing_citations_audit.csv"
COVERAGE = SUPPLEMENT / "citation_coverage.csv"


def norm(text):
    return "".join(char.lower() for char in text if char.isalnum())


def lookup(title):
    query = quote(title)
    url = f"https://api.crossref.org/works?query.title={query}&rows=5"
    request = Request(url, headers={"User-Agent": "RJSI-EKF-reference-check/1.0"})
    with urlopen(request, timeout=20) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload["message"].get("items", [])


def main():
    citation_locations = {}
    documents = [MANUSCRIPT, SUPPLEMENT / "supplementary-theory.tex"]
    for document in documents:
        content = document.read_text(encoding="utf-8")
        for citation in re.findall(r"\\cite[a-zA-Z*]*\s*\{([^}]*)\}", content):
            for key in citation.split(","):
                citation_locations.setdefault(key.strip(), set()).add(
                    document.name)
    citations = set(citation_locations)
    with BIB.open(encoding="utf-8-sig", newline="") as stream:
        present = {row["key"].strip() for row in csv.DictReader(stream)}
    missing = sorted(citations - present)

    bibitems = {}
    manuscript = MANUSCRIPT.read_text(encoding="utf-8")
    matches = list(re.finditer(r"\\bibitem\{([^}]+)\}", manuscript))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(manuscript)
        bibitems[match.group(1).strip()] = manuscript[match.start():end]

    coverage_rows = [{
        "key": key,
        "cited_in": "; ".join(sorted(citation_locations[key])),
        "present_in_bibliography": "yes" if key in present else "no",
    } for key in sorted(citations)]
    with COVERAGE.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage_rows[0]))
        writer.writeheader()
        writer.writerows(coverage_rows)

    rows = []
    for key in missing:
        reference = bibitems.get(key, "")
        title_match = re.search(r"``(.+?)''", reference, flags=re.DOTALL)
        title = re.sub(r"\s+", " ", title_match.group(1)).strip() if title_match else ""
        years = re.findall(r"\b(?:19|20)\d{2}\b", reference)
        year = years[-1] if years else ""
        candidates = []
        status = "no reference entry found"
        if title:
            try:
                candidates = lookup(title)
                status = "Crossref query completed"
                time.sleep(0.12)
            except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
                status = f"lookup failed: {type(error).__name__}: {error}"

        chosen = None
        chosen_score = 0.0
        chosen_year = ""
        for candidate in candidates:
            candidate_title = (candidate.get("title") or [""])[0]
            score = SequenceMatcher(None, norm(title), norm(candidate_title)).ratio()
            issued = (candidate.get("published-print") or
                      candidate.get("published-online") or
                      candidate.get("issued") or {}).get("date-parts", [[None]])[0]
            candidate_year = str(issued[0]) if issued and issued[0] else ""
            if score > chosen_score:
                chosen = candidate
                chosen_score = score
                chosen_year = candidate_year

        if chosen and chosen_score >= 0.9:
            authors = "; ".join(
                " ".join(filter(None, (author.get("given"), author.get("family"))))
                for author in chosen.get("author", [])
            )
            status = ("exact title/year Crossref match"
                      if year and chosen_year == year
                      else "title matched; publication year differs")
            doi = chosen.get("DOI", "")
            crossref_title = (chosen.get("title") or [""])[0]
            venue = (chosen.get("container-title") or [""])[0]
            crossref_year = chosen_year
        else:
            doi = crossref_title = venue = authors = crossref_year = ""
            if status == "Crossref query completed":
                status = "no exact title/year match; DOI not assigned"
        rows.append({
            "key": key,
            "reference": re.sub(r"\s+", " ", reference).strip(),
            "extracted_title": title,
            "stated_year": year,
            "crossref_status": status,
            "candidate_doi": doi,
            "crossref_title": crossref_title,
            "crossref_authors": authors,
            "crossref_venue": venue,
            "crossref_year": crossref_year,
            "claim_support": "not verified: source text/locator not checked",
        })

    fields = list(rows[0]) if rows else [
        "key", "reference", "extracted_title", "stated_year",
        "crossref_status", "candidate_doi", "crossref_title",
        "crossref_authors", "crossref_venue", "crossref_year", "claim_support",
    ]
    with OUT.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Found {len(missing)} cited keys absent from bibliography.csv.")
    print(f"Checked citation coverage for {len(citations)} unique citation keys.")
    print(f"Wrote {len(rows)} Crossref candidate rows to {OUT.name}.")
    for row in rows:
        print(row["key"], row["crossref_status"], row["candidate_doi"])


if __name__ == "__main__":
    main()
