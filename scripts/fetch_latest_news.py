"""
Fetch CURRENT news from reputable RSS feeds and save it as data/latest_real.csv.

These are used as REAL-news examples in two ways:
  * default: a "modern news sanity check" - train_model.py reports how many of
    them the model correctly calls REAL (a fresh-data false-alarm test);
  * with `python ml/train_model.py --include-latest`: also TRAIN on them.

Run it whenever you want fresher data (e.g. weekly). Appends + de-duplicates.

    python scripts/fetch_latest_news.py            # RSS title + summary
    python scripts/fetch_latest_news.py --full     # also download full article text
                                                   # (needs: pip install trafilatura)
Standard library only (requests/trafilatura only for --full).
"""
import argparse
import csv
import html
import os
import re
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "latest_real.csv")

# Reputable, free, public RSS feeds. Add/remove as you like.
FEEDS = {
    "bbc": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "guardian": "https://www.theguardian.com/world/rss",
    "npr": "https://feeds.npr.org/1001/rss.xml",
    "nyt": "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
    "aljazeera": "https://www.aljazeera.com/xml/rss/all.xml",
    "dw": "https://rss.dw.com/rdf/rss-en-all",
    "abc_au": "https://www.abc.net.au/news/feed/51120/rss.xml",
    "cbc": "https://www.cbc.ca/webfeed/rss/rss-world",
}
TAG_RE = re.compile(r"<[^>]+>")


def strip(s):
    return re.sub(r"\s+", " ", html.unescape(TAG_RE.sub(" ", s or ""))).strip()


def local(tag):
    return tag.rsplit("}", 1)[-1]


def parse_feed(xml_bytes):
    """Return list of dicts: title, summary, link, published (works for RSS 2.0, RSS 1.0/RDF and Atom)."""
    root = ET.fromstring(xml_bytes)
    items = []
    for el in root.iter():
        if local(el.tag) not in ("item", "entry"):
            continue
        d = {"title": "", "summary": "", "link": "", "published": ""}
        for ch in el:
            t = local(ch.tag)
            if t == "title":
                d["title"] = strip(ch.text)
            elif t in ("description", "summary", "encoded", "content") and not d["summary"]:
                d["summary"] = strip(ch.text)
            elif t == "link":
                d["link"] = (ch.text or ch.attrib.get("href", "")).strip()
            elif t in ("pubDate", "published", "updated", "date"):
                d["published"] = (ch.text or "").strip()
        if d["title"]:
            items.append(d)
    return items


def fetch(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 fake-news-detector-student-project"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def full_text(url):
    try:
        import trafilatura
        return trafilatura.extract(trafilatura.fetch_url(url)) or ""
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="download full article text (needs trafilatura)")
    ap.add_argument("--min-words", type=int, default=15)
    args = ap.parse_args()

    rows, seen = [], set()
    if os.path.exists(OUT):
        with open(OUT, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                seen.add(r["title"])
    new = 0
    for name, url in FEEDS.items():
        try:
            items = parse_feed(fetch(url))
        except Exception as e:  # one dead feed must not kill the run
            print(f"  ! {name}: {e}")
            continue
        got = 0
        for it in items:
            if it["title"] in seen:
                continue
            body = full_text(it["link"]) if args.full else ""
            text = body or it["summary"]
            if len(text.split()) + len(it["title"].split()) < args.min_words:
                continue
            seen.add(it["title"])
            rows.append({"title": it["title"], "text": text, "label": "REAL", "source": name,
                         "published": it["published"], "url": it["link"],
                         "fetched": datetime.now(timezone.utc).strftime("%Y-%m-%d")})
            got += 1
        new += got
        print(f"  {name}: +{got}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["title", "text", "label", "source", "published", "url", "fetched"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} articles ({new} new) -> {OUT}")


if __name__ == "__main__":
    main()
