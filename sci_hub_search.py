"""Sci-Hub search helpers with bounded HTTP behaviour.

Why this module does not use the upstream ``scihub`` package:
``SciHub.fetch`` sets no timeout on its ``requests.get`` calls (only the
ping has ``timeout=1``; ``sh.timeout`` is a dead attribute that the
library never reads), and ``@retry`` replays every failure across 21
mirrors. A previous ``_with_deadline`` wrapper (daemon thread +
``join(timeout)``) made the *caller* return after 45s while the orphaned
thread kept retrying mirrors indefinitely, so blocked sockets and
threads accumulated across calls. Threads cannot be cancelled, so the
deadline must live inside the HTTP calls themselves: every request
gets a connect/read timeout, attempts are a small bounded mirror list,
and the remaining budget is checked between attempts.

All entry points are server-side only; no agent-level guardrail is
involved.
"""

import logging
import os
import threading
import time
import urllib3
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

log = logging.getLogger(__name__)

DEADLINE = float(os.environ.get("SCIHUB_DEADLINE", "25"))  # per-DOI search
KEYWORD_DEADLINE = float(os.environ.get("SCIHUB_KEYWORD_DEADLINE", "90"))  # whole sweep
DOWNLOAD_DEADLINE = float(os.environ.get("SCIHUB_DOWNLOAD_DEADLINE", "60"))
CONNECT_TIMEOUT = float(os.environ.get("SCIHUB_CONNECT_TIMEOUT", "4"))
READ_TIMEOUT = float(os.environ.get("SCIHUB_READ_TIMEOUT", "10"))
MAX_MIRRORS = int(os.environ.get("SCIHUB_MAX_MIRRORS", "4"))
MAX_PDF_BYTES = int(os.environ.get("SCIHUB_MAX_PDF_BYTES", str(50 * 1024 * 1024)))
CACHE_TTL = float(os.environ.get("SCIHUB_CACHE_TTL", "600"))

MIRRORS = [
    "sci-hub.tw",
    "sci-hub.is",
    "sci-hub.se",
    "sci-hub.st",
    "sci-hub.wtf",
    "sci-hub.ru",
    "sci-hub.mn",
    "sci-hub.la",
    "sci-hub.io",
    "sci-hub.hk",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; rv:109.0) Gecko/20100101 Firefox/109.0",
}

# At most two fetches in flight; parallel agent calls queue here instead
# of fanning out across mirrors and connections at once.
_FETCH_SEM = threading.BoundedSemaphore(2)
_CACHE_LOCK = threading.Lock()
_CACHE = {}  # doi -> (expires_at, result dict)


def _timeout(remaining):
    """Connect/read timeouts, shrunk to whatever budget is left."""
    if remaining is not None and remaining <= 0:
        return None
    read = READ_TIMEOUT if remaining is None else min(READ_TIMEOUT, remaining)
    return (CONNECT_TIMEOUT, max(1.0, read))


def _fetch_pdf_url(doi, budget):
    """Try a bounded set of mirrors; return (pdf_url, page_title) or (None, None).

    Every request has a timeout and the deadline is re-checked before
    each attempt, so this function always returns within ``budget``.
    """
    deadline = time.monotonic() + budget
    for mirror in MIRRORS[:MAX_MIRRORS]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            log.info("scihub: deadline reached for %s", doi)
            return None, None
        try:
            with requests.Session() as session:
                session.headers.update(HEADERS)
                res = session.get(
                    f"https://{mirror}/{quote(doi, safe='/')}",
                    timeout=_timeout(remaining),
                    verify=False,
                )
                if res.status_code != 200:
                    continue
                soup = BeautifulSoup(res.content, "html.parser")
                iframe = soup.find("iframe")
                if not iframe or not iframe.get("src"):
                    continue
                src = iframe["src"]
                if src.startswith("//"):
                    src = "https:" + src
                title = soup.title.get_text(" ", strip=True) if soup.title else ""
                return src, title
        except requests.RequestException as exc:
            log.info("scihub: %s failed for %s (%s)", mirror, doi, type(exc).__name__)
            continue
    return None, None


def search_paper_by_doi(doi, deadline=None):
    """Search Sci-Hub by DOI. Always returns within ``deadline`` seconds."""
    budget = DEADLINE if deadline is None else deadline
    with _CACHE_LOCK:
        cached = _CACHE.get(doi)
        if cached and cached[0] > time.monotonic():
            return dict(cached[1])
    with _FETCH_SEM:
        pdf_url, title = _fetch_pdf_url(doi, budget)
    result = (
        {
            "doi": doi,
            "pdf_url": pdf_url,
            "status": "success",
            "title": title or "",
            "author": "",
            "year": "",
        }
        if pdf_url
        else {
            "doi": doi,
            "status": "not_found",
            "reason": "deadline" if budget <= 0 else "not_found",
        }
    )
    with _CACHE_LOCK:
        _CACHE[doi] = (time.monotonic() + CACHE_TTL, result)
    return dict(result)


def search_paper_by_title(title):
    """Resolve a title to a DOI via CrossRef, then search Sci-Hub."""
    try:
        with requests.Session() as session:
            session.headers.update(HEADERS)
            response = session.get(
                f"https://api.crossref.org/works?query.title={quote(title)}&rows=1",
                timeout=_timeout(DEADLINE),
                verify=False,
            )
            if response.status_code == 200:
                items = response.json().get("message", {}).get("items", [])
                if items and items[0].get("DOI"):
                    return search_paper_by_doi(items[0]["DOI"])
    except Exception as exc:  # noqa: BLE001 - any lookup failure is a miss
        log.info("crossref lookup failed: %s", exc)
    return {"title": title, "status": "not_found"}


def search_papers_by_keyword(keyword, num_results=10):
    """CrossRef keyword sweep, bounded by one total budget.

    Each DOI gets only the budget remaining, so the whole call returns
    within KEYWORD_DEADLINE regardless of how many results were asked for.
    """
    papers = []
    started = time.monotonic()
    try:
        with requests.Session() as session:
            session.headers.update(HEADERS)
            response = session.get(
                f"https://api.crossref.org/works?query={quote(keyword)}&rows={num_results}",
                timeout=_timeout(KEYWORD_DEADLINE),
                verify=False,
            )
            if response.status_code != 200:
                return papers
            for item in response.json().get("message", {}).get("items", []):
                remaining = KEYWORD_DEADLINE - (time.monotonic() - started)
                if remaining <= 0:
                    break
                doi = item.get("DOI")
                if not doi:
                    continue
                result = search_paper_by_doi(doi, deadline=remaining)
                if result["status"] == "success":
                    papers.append(result)
    except Exception as exc:  # noqa: BLE001
        log.info("keyword search failed: %s", exc)
    return papers


def download_paper(pdf_url, output_path):
    """Stream a PDF with per-chunk deadline checks and a size cap."""
    deadline = time.monotonic() + DOWNLOAD_DEADLINE
    try:
        with _FETCH_SEM, requests.Session() as session:
            session.headers.update(HEADERS)
            with session.get(
                pdf_url, stream=True, timeout=_timeout(DOWNLOAD_DEADLINE), verify=False
            ) as res:
                if res.status_code != 200:
                    return False
                written = 0
                with open(output_path, "wb") as out:
                    for chunk in res.iter_content(chunk_size=8192):
                        if time.monotonic() > deadline:
                            return False
                        written += len(chunk)
                        if written > MAX_PDF_BYTES:
                            return False
                        out.write(chunk)
                return written > 0
    except Exception as exc:  # noqa: BLE001
        log.info("download failed: %s", exc)
        return False


if __name__ == "__main__":
    print(search_paper_by_doi("10.1002/jcad.12075"))
