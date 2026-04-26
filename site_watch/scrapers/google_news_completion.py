"""
Scraper for Google News RSS - COMPLETION-focused variant.

Targets articles announcing that construction/infrastructure projects are
COMPLETED or OPENED, not starting. This is the right trigger for YoY
same-season imagery comparison: the before/after contrast is maximal when
the project has just finished, so the prior-year image still shows the
pre-construction state.

Use this source in place of `google_news` when building the YoY pipeline:

    poetry run site-watch scrape --source google_news_completion --days 30
"""

from datetime import datetime, timedelta
from typing import Iterator
import time
import urllib.parse
import re

import feedparser
from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper

# Regex patterns for coordinates (same as google_news.py)
COORD_PATTERNS = [
    r'(\d{1,3}\.\d{3,})[°]?\s*[NSns]?,?\s*(\d{1,3}\.\d{3,})[°]?\s*[EWew]?',
    r"(\d{1,3})[°]\s*(\d{1,2})['\u2032]\s*(\d{1,2})[\"″]?\s*[NSns]",
]


class GoogleNewsCompletionScraper(BaseScraper):
    """Google News RSS scraper biased toward completed/opened projects."""

    name = "google_news_completion"
    base_url = "https://news.google.com/"

    def __init__(self):
        super().__init__()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "DNT": "1",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "Cache-Control": "max-age=0",
        })

    # Completion/opening-focused queries. Organized so it's easy to trim
    # any block that produces noise.
    SEARCH_QUERIES = [
        # --- Explicit completion phrasing ---
        '"construction completed" airport',
        '"construction completed" terminal',
        '"construction completed" runway',
        '"construction completed" base',
        '"construction completed" facility',
        '"construction completed" plant',
        '"construction completed" port',
        '"construction is complete" facility',
        '"construction is complete" airport',
        '"project completed" military',
        '"project completed" airport',
        '"project completed" infrastructure',
        '"now complete" construction',

        # --- Opening / inauguration ---
        '"officially opened" airport',
        '"officially opened" terminal',
        '"officially opened" military',
        '"officially opened" facility',
        '"officially opened" plant',
        '"officially opened" port',
        '"officially opened" base',
        '"officially inaugurated" airport',
        '"officially inaugurated" facility',
        '"inaugurated" airport',
        '"inaugurated" terminal',
        '"inaugurated" facility',
        '"inaugurated" plant',
        '"inaugurated" port',
        '"grand opening" airport',
        '"grand opening" terminal',
        '"grand opening" facility',
        '"ribbon cutting" airport',
        '"ribbon cutting" terminal',
        '"ribbon cutting" military',
        '"ribbon cutting" facility',
        '"ribbon-cutting" airport',
        '"ribbon-cutting" facility',

        # --- First operational milestones ---
        '"now operational" airport',
        '"now operational" military',
        '"now operational" facility',
        '"now operational" base',
        '"fully operational" airport',
        '"fully operational" military',
        '"fully operational" facility',
        '"begins operations" airport',
        '"begins operations" facility',
        '"begins operations" terminal',
        '"comes online" military',
        '"comes online" facility',
        '"comes online" plant',
        '"goes live" airport',
        '"goes live" facility',
        '"ready for operations"',
        '"first flight" new airport',
        '"maiden flight" new airport',
        '"welcomed its first"',

        # --- "Newly opened" construction ---
        '"newly opened" airport',
        '"newly opened" terminal',
        '"newly opened" military',
        '"newly opened" port',
        '"newly built" airport',
        '"newly built" military',
        '"newly constructed" airport',
        '"newly constructed" base',
        '"newly constructed" facility',

        # --- New-X-opened framings ---
        '"new airport" opened',
        '"new terminal" opened',
        '"new runway" opened',
        '"new base" opened',
        '"new port" opened',
        '"new plant" opened',
        '"new facility" opened',
        '"new shipyard" opened',

        # --- Satellite confirmation of completed build ---
        '"satellite imagery" completed',
        '"satellite images" completed',
        '"satellite imagery" opened',
        '"satellite shows" completed',
        '"satellite reveals" completed',

        # --- Country / actor completions (keeps geographic breadth) ---
        'russia new base opened',
        'russia new facility operational',
        'china new base operational',
        'china new airport opened',
        'iran new facility operational',
        'north korea new facility operational',
        'india new airport opened',
    ]

    def fetch_articles(self, days_back: int = 30) -> Iterator[Article]:
        """Fetch articles from Google News RSS for each completion query."""
        cutoff_date = datetime.now() - timedelta(days=days_back)
        seen_urls = set()

        total_fetched = 0

        for query in self.SEARCH_QUERIES:
            encoded_query = urllib.parse.quote(query)
            rss_url = (
                f"https://news.google.com/rss/search?q={encoded_query}"
                f"+when:{days_back}d&hl=en-US&gl=US&ceid=US:en"
            )

            print(f"  Searching: {query}")

            try:
                feed = feedparser.parse(rss_url)

                if feed.bozo:
                    print(f"    Warning: RSS parse issue")
                    continue

                article_count = 0
                for entry in feed.entries:
                    url = entry.get("link", "")

                    if not url or url in seen_urls:
                        continue
                    seen_urls.add(url)

                    title = entry.get("title", "No title")

                    pub_date = None
                    if hasattr(entry, "published_parsed") and entry.published_parsed:
                        pub_date = datetime(*entry.published_parsed[:6])

                    if pub_date and pub_date < cutoff_date:
                        continue

                    summary = entry.get("summary", "")
                    if summary:
                        soup = BeautifulSoup(summary, "html.parser")
                        summary = soup.get_text(strip=True)

                    text = summary

                    coords = self._extract_coordinates(f"{title} {summary}")
                    if coords:
                        text = f"{summary}\n[COORDS: {coords[0]}, {coords[1]}]"

                    total_fetched += 1
                    article_count += 1

                    yield Article(
                        url=url,
                        title=title,
                        published_date=pub_date,
                        text=text,
                        source_name=self.name,
                    )

                if article_count > 0:
                    print(f"    Found {article_count} articles")

                time.sleep(1.0)

            except Exception as e:
                print(f"    Error: {e}")
                continue

        print(f"  Total: {total_fetched} articles from completion RSS")

    def _extract_coordinates(self, text: str) -> tuple[float, float] | None:
        """Extract coordinates from text if present."""
        for pattern in COORD_PATTERNS:
            match = re.search(pattern, text)
            if match:
                try:
                    lat = float(match.group(1))
                    lon = float(match.group(2))
                    if -90 <= lat <= 90 and -180 <= lon <= 180:
                        return (lat, lon)
                except (ValueError, IndexError):
                    pass
        return None
