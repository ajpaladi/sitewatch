"""
Scraper for Google News RSS - CONSTRUCTION-activity variant.

Laser-focused on articles reporting *physical construction in progress* —
groundbreakings, projects underway, expansions, satellite-verified construction.

Deliberately does NOT include:
  - Ribbon cuttings / opening ceremonies (→ google_news_completion handles those)
  - Generic base news, "secret" sites, weapons deliveries
  - Business openings (a new shop at an airport shouldn't flag)
  - Country-level political / military coverage without physical build context

The narrow focus is meant to feed the YoY + persistent-hotspot pipeline
with the highest-density construction signal, filtering out all the
"an airport restaurant opened" false triggers.

Use with:
    poetry run site-watch scrape --source google_news_construction --days 30
"""

from datetime import datetime, timedelta
from typing import Iterator
import time
import urllib.parse
import re

import feedparser
from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper

COORD_PATTERNS = [
    r'(\d{1,3}\.\d{3,})[°]?\s*[NSns]?,?\s*(\d{1,3}\.\d{3,})[°]?\s*[EWew]?',
    r"(\d{1,3})[°]\s*(\d{1,2})['\u2032]\s*(\d{1,2})[\"″]?\s*[NSns]",
]


class GoogleNewsConstructionScraper(BaseScraper):
    """Google News RSS scraper laser-focused on physical construction activity."""

    name = "google_news_construction"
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

    SEARCH_QUERIES = [
        # --- Construction starts / groundbreaking ---
        '"construction begins" military',
        '"construction begins" base',
        '"construction begins" airbase',
        '"construction begins" airport',
        '"construction begins" facility',
        '"construction begins" plant',
        '"construction begins" port',
        '"construction begins" shipyard',
        '"construction begins" terminal',
        '"construction started" military',
        '"construction started" base',
        '"construction started" airport',
        '"construction started" facility',
        '"construction has begun" military',
        '"construction has begun" facility',
        '"construction has started" military',
        '"groundbreaking" military',
        '"groundbreaking" airbase',
        '"groundbreaking" facility',
        '"groundbreaking" plant',
        '"broke ground" military',
        '"broke ground" base',
        '"broke ground" facility',
        '"broke ground" airbase',
        '"ground has been broken"',
        '"foundation stone" military',
        '"foundation stone" facility',

        # --- Active construction phase (where YoY imagery is most useful) ---
        '"under construction" military',
        '"under construction" airbase',
        '"under construction" base',
        '"under construction" facility',
        '"under construction" airport',
        '"under construction" terminal',
        '"under construction" runway',
        '"under construction" port',
        '"under construction" shipyard',
        '"under construction" plant',
        '"under construction" nuclear',
        '"being built" military',
        '"being built" base',
        '"being built" airbase',
        '"being built" facility',
        '"being built" airport',
        '"being built" plant',
        '"being constructed" military',
        '"being constructed" facility',
        '"being constructed" airbase',
        '"being constructed" base',
        '"being developed" military',
        '"being developed" facility',
        '"construction underway" military',
        '"construction underway" base',
        '"construction underway" facility',
        '"construction underway" airport',
        '"work is underway" military',
        '"work is underway" construction',

        # --- Expansion (same physical-change signal as new construction) ---
        '"expansion underway" military',
        '"expansion underway" airbase',
        '"expansion underway" airport',
        '"expansion under construction"',
        '"being expanded" military',
        '"being expanded" base',
        '"being expanded" airbase',
        '"being expanded" airport',
        '"being expanded" runway',
        '"runway extension" under construction',
        '"terminal expansion" construction',

        # --- Magnitude (large, defensible projects — more YoY signal) ---
        '"large-scale construction" military',
        '"large-scale construction" airbase',
        '"massive construction project" military',
        '"massive construction project" airbase',
        '"massive construction" base',
        '"massive construction" airport',
        '"major construction project" military',
        '"major construction project" airport',
        '"significant construction" military',
        '"new construction" military base',
        '"new construction" airbase',
        '"new construction" facility',
        '"new construction" airport',

        # --- Satellite-verified construction (highest-quality signal) ---
        '"satellite imagery reveals" construction',
        '"satellite imagery shows" construction',
        '"satellite imagery" new construction',
        '"satellite images reveal" construction',
        '"satellite images show" construction',
        '"satellite reveals" construction',
        '"satellite shows" construction',
        '"construction seen" satellite',
        '"construction visible" satellite',
        '"construction spotted" satellite',
        '"imagery shows construction"',
        '"imagery reveals construction"',
        '"imagery confirms construction"',
        '"seen from space" construction',

        # --- Facility-specific construction ---
        '"airbase construction"',
        '"airfield construction"',
        '"runway construction" military',
        '"hangar construction"',
        '"military construction" satellite',
        '"facility construction" military',
        '"naval base construction"',
        '"shipyard construction" military',
        '"missile site construction"',
        '"radar installation" construction',
        '"nuclear facility" construction',
        '"weapons factory" construction',
        '"ammunition plant" construction',
        '"ammunition plant" expansion',

        # --- Country actors + construction (keep geographic breadth) ---
        'russia building new base',
        'russia building new airbase',
        'russia building new military facility',
        'russia constructing new base',
        'russia constructing new facility',
        'china building new military base',
        'china building new airbase',
        'china constructing military facility',
        'iran building new facility satellite',
        'iran constructing military base',
        'north korea building new facility',
        'north korea constructing missile site',
        'india constructing new airbase',
        'turkey constructing new military base',
    ]

    def fetch_articles(self, days_back: int = 30) -> Iterator[Article]:
        """Fetch articles from Google News RSS for each construction query."""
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

        print(f"  Total: {total_fetched} articles from construction RSS")

    def _extract_coordinates(self, text: str) -> tuple[float, float] | None:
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
