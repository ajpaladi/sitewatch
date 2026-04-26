"""
Scraper for Google News RSS.
Search-based scraping for construction/military infrastructure topics.
"""

from datetime import datetime, timedelta
from typing import Iterator
import time
import urllib.parse
import re

import feedparser
from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper

# Regex patterns for coordinates
COORD_PATTERNS = [
    # Decimal degrees: 46.8489, 35.3675 or 46.8489°N, 35.3675°E
    r'(\d{1,3}\.\d{3,})[°]?\s*[NSns]?,?\s*(\d{1,3}\.\d{3,})[°]?\s*[EWew]?',
    # DMS: 46°50'56"N 35°22'03"E
    r"(\d{1,3})[°]\s*(\d{1,2})['\u2032]\s*(\d{1,2})[\"″]?\s*[NSns]",
]


class GoogleNewsScraper(BaseScraper):
    """Scraper for Google News RSS search results."""

    name = "google_news"
    base_url = "https://news.google.com/"

    def __init__(self):
        super().__init__()
        # Better headers to avoid 403s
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

    # Search queries focused on construction/expansion
    SEARCH_QUERIES = [
        # Construction/expansion
        '"military base" construction',
        '"military facility" construction',
        '"airfield" expansion',
        '"naval base" construction',
        '"missile site" construction',
        '"construction begins" military',
        '"construction begins" base',
        '"construction begins" facility',
        '"construction project" military',
        '"construction project" base',
        '"groundbreaking" military',
        '"broke ground" military',

        # New/secret sites
        '"new military base"',
        '"secret military" site',
        '"hidden russian" base',
        '"hidden russian" facility',
        '"hidden ukraine" base',
        '"hidden ukraine" facility',
        '"hidden military" facility',
        '"new facility" military',

        # Satellite imagery discoveries
        '"satellite imagery" military',
        '"satellite images" base',
        '"satellite reveals" military',
        '"satellite shows" construction',
        '"satellite imagery" russia',
        '"satellite imagery" china',
        '"satellite imagery" iran',
        '"satellite imagery" north korea',  
        '"satellite images" ukraine',

        # Fortifications
        'fortification construction',
        'trench construction military',

        # Specific actors
        'russia is building',
        'russian site plans',
        'russia military construction',
        'Russian electronic warfare base',
        'Russian shahed launch site',
        'Russian drone facility construction',
        'China military base construction',
        'Iran nuclear facility',
        'North Korea missile site',

        # Infrastructure
        '"weapons factory" construction',
        '"ammunition plant" expansion',
        'shipyard construction naval',
        '"defense plant" construction',

        # Coordinate-focused (high precision)
        'military coordinates location',
        'satellite imagery coordinates',
        'base latitude longitude',
        'facility coordinates revealed',
        'geolocation military site',
        'military geolocation',
    ]

    def fetch_articles(self, days_back: int = 30) -> Iterator[Article]:
        """Fetch articles from Google News RSS for each search query."""
        cutoff_date = datetime.now() - timedelta(days=days_back)
        seen_urls = set()

        total_fetched = 0

        for query in self.SEARCH_QUERIES:
            encoded_query = urllib.parse.quote(query)
            # Add time filter: when:30d for last 30 days
            rss_url = f"https://news.google.com/rss/search?q={encoded_query}+when:{days_back}d&hl=en-US&gl=US&ceid=US:en"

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

                    # Parse date
                    pub_date = None
                    if hasattr(entry, "published_parsed") and entry.published_parsed:
                        pub_date = datetime(*entry.published_parsed[:6])

                    if pub_date and pub_date < cutoff_date:
                        continue

                    # Get summary from feed as fallback
                    summary = entry.get("summary", "")
                    if summary:
                        soup = BeautifulSoup(summary, "html.parser")
                        summary = soup.get_text(strip=True)

                    # Use RSS summary (skip full article fetch for now)
                    text = summary

                    # Check for coordinates in title/summary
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

                time.sleep(1.0)  # Be polite to Google

            except Exception as e:
                print(f"    Error: {e}")
                continue

        print(f"  Total: {total_fetched} articles from RSS")

    def _extract_coordinates(self, text: str) -> tuple[float, float] | None:
        """Extract coordinates from text if present."""
        for pattern in COORD_PATTERNS:
            match = re.search(pattern, text)
            if match:
                try:
                    lat = float(match.group(1))
                    lon = float(match.group(2))
                    # Validate ranges
                    if -90 <= lat <= 90 and -180 <= lon <= 180:
                        return (lat, lon)
                except (ValueError, IndexError):
                    pass
        return None

    def _extract_actual_url(self, google_url: str, entry) -> str:
        """Extract the actual article URL from Google News redirect."""
        # Method 1: Get source domain from <source url="...">
        source_domain = None
        if hasattr(entry, "source") and hasattr(entry.source, "href"):
            source_domain = entry.source.href

        # Method 2: Try to get direct link from links
        if hasattr(entry, "links"):
            for link in entry.links:
                href = link.get("href", "")
                if href and "news.google.com" not in href:
                    return href

        # Method 3: Follow the Google redirect to get actual URL (stream=True to avoid downloading)
        try:
            response = self.session.get(google_url, timeout=10, allow_redirects=True, stream=True)
            final_url = response.url
            response.close()  # Don't download content
            if final_url and "news.google.com" not in final_url:
                return final_url
        except Exception:
            pass

        # Fallback: return source domain or Google URL
        return source_domain or google_url

    def _fetch_article_content(self, url: str) -> str:
        """Fetch full article content from the source URL."""
        # Follow redirects to get actual article
        response = self.session.get(url, timeout=15, allow_redirects=True)

        # Accept any 2xx status, raise on 4xx/5xx
        if response.status_code >= 400:
            raise Exception(f"HTTP {response.status_code}")

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove unwanted elements
        for el in soup.select("script, style, nav, footer, header, .ad, .ads, .sidebar, .comments, .related"):
            el.decompose()

        # Try common article content selectors
        content_el = soup.select_one(
            "article, .article-content, .article-body, .post-content, "
            ".entry-content, .story-body, .content-body, main .content, "
            "[itemprop='articleBody'], .article__body"
        )

        if content_el:
            return content_el.get_text(separator="\n", strip=True)[:5000]  # Limit size

        # Fallback: get main content area
        main_el = soup.select_one("main, #main, .main, #content, .content")
        if main_el:
            return main_el.get_text(separator="\n", strip=True)[:5000]

        # Last resort: body text
        body = soup.find("body")
        if body:
            return body.get_text(separator="\n", strip=True)[:3000]

        return ""
