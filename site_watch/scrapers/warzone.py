"""
Scraper for The War Zone (twz.com / thedrive.com/the-war-zone)
Global military news with satellite imagery analysis.
"""

from datetime import datetime, timedelta
from typing import Iterator
import time

import feedparser
from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper


class WarZoneScraper(BaseScraper):
    """Scraper for The War Zone military news."""

    name = "warzone"
    base_url = "https://www.twz.com/"
    rss_url = "https://www.thedrive.com/the-war-zone/feed"

    def fetch_articles(self, days_back: int = 30) -> Iterator[Article]:
        """Fetch recent articles from The War Zone RSS feed."""
        cutoff_date = datetime.now() - timedelta(days=days_back)

        print(f"  Fetching RSS: {self.rss_url}")
        feed = feedparser.parse(self.rss_url)

        if feed.bozo:
            print(f"  Warning: RSS parse error: {feed.bozo_exception}")

        print(f"  Found {len(feed.entries)} entries in feed")

        for entry in feed.entries:
            # Parse publication date
            pub_date = None
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                pub_date = datetime(*entry.published_parsed[:6])

            # Check cutoff
            if pub_date and pub_date < cutoff_date:
                continue

            title = entry.get("title", "No title")
            url = entry.get("link", "")
            summary = entry.get("summary", "")

            if not url:
                continue

            # Fetch full text
            try:
                text = self._fetch_article_content(url)
                time.sleep(0.5)  # Be polite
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

        # The War Zone article content
        content_el = soup.select_one(
            "article .content-body, .article-content, .post-content, [data-type='article-body']"
        )

        if not content_el:
            # Fallback to main article
            content_el = soup.select_one("article")

        if not content_el:
            return ""

        # Remove unwanted elements
        for el in content_el.select("script, style, .ad, .related, .social-share, nav"):
            el.decompose()

        return content_el.get_text(separator="\n", strip=True)
