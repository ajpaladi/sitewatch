"""
Scraper for GDELT (Global Database of Events, Language, and Tone).
Free API for searching global news articles.
"""

from datetime import datetime, timedelta
from typing import Iterator
import time
import urllib.parse

import requests

from site_watch.scrapers.base import Article, BaseScraper


class GDELTScraper(BaseScraper):
    """Scraper for GDELT DOC API."""

    name = "gdelt"
    base_url = "https://api.gdeltproject.org/"

    # Search queries focused on construction/infrastructure
    SEARCH_QUERIES = [
        # Construction keywords
        "military construction",
        "military base expansion",
        "airfield construction",
        "naval base construction",
        "missile facility construction",

        # New sites / discoveries
        "new military base",
        "secret military facility",
        "hidden military site",

        # Satellite imagery
        "satellite imagery military",
        "satellite images base",
        "satellite reveals",

        # Fortifications
        "fortification construction",
        "trench construction",
        "defensive positions",

        # Nuclear/missile
        "nuclear facility construction",
        "missile site construction",
        "launch site construction",

        # Factories/production
        "weapons factory",
        "ammunition plant",
        "defense factory construction",
        "shipyard construction",
    ]

    def fetch_articles(self, days_back: int = 30) -> Iterator[Article]:
        """Fetch articles from GDELT DOC API."""
        seen_urls = set()

        for query in self.SEARCH_QUERIES:
            print(f"  Searching GDELT: {query}")

            try:
                articles = self._search_gdelt(query, days_back)

                article_count = 0
                for article in articles:
                    url = article.get("url", "")

                    if not url or url in seen_urls:
                        continue
                    seen_urls.add(url)

                    title = article.get("title", "No title")
                    if not title:
                        continue

                    # Parse date (GDELT format: YYYYMMDDHHMMSS)
                    pub_date = None
                    date_str = article.get("seendate", "")
                    if date_str and len(date_str) >= 8:
                        try:
                            pub_date = datetime.strptime(date_str[:8], "%Y%m%d")
                        except:
                            pass

                    # Get domain as source info
                    domain = article.get("domain", "")
                    source_info = article.get("sourcecountry", "")

                    # Build text from available fields
                    text_parts = []
                    if article.get("title"):
                        text_parts.append(article["title"])
                    if article.get("socialimage"):
                        text_parts.append(f"Image: {article['socialimage']}")
                    if domain:
                        text_parts.append(f"Source: {domain}")
                    if source_info:
                        text_parts.append(f"Country: {source_info}")

                    text = "\n".join(text_parts)

                    article_count += 1

                    yield Article(
                        url=url,
                        title=title,
                        published_date=pub_date,
                        text=text,
                        source_name=f"gdelt:{domain}" if domain else "gdelt",
                    )

                if article_count > 0:
                    print(f"    Found {article_count} articles")

                time.sleep(0.5)  # Be polite

            except Exception as e:
                print(f"    Error: {e}")
                continue

    def _search_gdelt(self, query: str, days_back: int) -> list:
        """Search GDELT DOC API."""
        # GDELT DOC API endpoint
        api_url = "https://api.gdeltproject.org/api/v2/doc/doc"

        # Calculate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)

        params = {
            "query": query,
            "mode": "artlist",
            "maxrecords": 75,  # Max per query
            "format": "json",
            "startdatetime": start_date.strftime("%Y%m%d%H%M%S"),
            "enddatetime": end_date.strftime("%Y%m%d%H%M%S"),
            "sort": "datedesc",
        }

        response = requests.get(api_url, params=params, timeout=30)
        response.raise_for_status()

        data = response.json()

        # GDELT returns articles in "articles" key
        return data.get("articles", [])
