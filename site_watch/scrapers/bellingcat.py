"""
Scraper for Bellingcat.
Open source investigations with satellite imagery analysis.
"""

from datetime import datetime, timedelta
from typing import Iterator
import time

import feedparser
from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper


class BellingcatScraper(BaseScraper):
    """Scraper for Bellingcat investigations."""

    name = "bellingcat"
    base_url = "https://www.bellingcat.com/"
    rss_url = "https://www.bellingcat.com/feed/"

    def fetch_articles(self, days_back: int = 60) -> Iterator[Article]:
        """Fetch recent articles from Bellingcat RSS feed."""
        cutoff_date = datetime.now() - timedelta(days=days_back)

        print(f"  Fetching RSS: {self.rss_url}")
        feed = feedparser.parse(self.rss_url)

        if feed.bozo:
            print(f"  Warning: RSS parse error: {feed.bozo_exception}")

        print(f"  Found {len(feed.entries)} entries in feed")

        for entry in feed.entries:
            pub_date = None
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                pub_date = datetime(*entry.published_parsed[:6])

            if pub_date and pub_date < cutoff_date:
                continue

            title = entry.get("title", "No title")
            url = entry.get("link", "")
            summary = entry.get("summary", "")

            if not url:
                continue

            try:
                text = self._fetch_article_content(url)
                time.sleep(1.0)  # Be extra polite to Bellingcat
            except Exception as e:
                print(f"  Error fetching {url}: {e}")
                text = summary

            yield Article(
                url=url,
                title=title,
                published_date=pub_date,
                text=text,
                source_name=self.name,
            )

    def _fetch_article_content(self, url: str) -> str:
        """Fetch full article content."""
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        content_el = soup.select_one(".post-content, .entry-content, article")

        if not content_el:
            return ""

        for el in content_el.select("script, style, .ad, nav, footer, .share"):
            el.decompose()

        return content_el.get_text(separator="\n", strip=True)
