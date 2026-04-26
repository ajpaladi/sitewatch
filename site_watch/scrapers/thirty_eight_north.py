"""
Scraper for 38 North (38north.org)
North Korea analysis - satellite imagery, nuclear sites, military facilities.
"""

from datetime import datetime, timedelta
from typing import Iterator
import time

import feedparser
from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper


class ThirtyEightNorthScraper(BaseScraper):
    """Scraper for 38 North - North Korea analysis."""

    name = "38north"
    base_url = "https://www.38north.org/"
    rss_url = "https://www.38north.org/feed/"

    # Keywords for filtering relevant articles
    # 38 North is specialized on NK, so we're fairly inclusive
    RELEVANT_KEYWORDS = {
        # Imagery/analysis
        "satellite",
        "imagery",
        "image",
        "analysis",
        # Facilities
        "nuclear",
        "missile",
        "military",
        "facility",
        "site",
        "base",
        "complex",
        "infrastructure",
        "construction",
        "building",
        # Specific locations
        "yongbyon",
        "sohae",
        "punggye",
        "tongchang",
        "sinpo",
        "pyongyang",
        # Activities
        "launch",
        "test",
        "activity",
        "development",
        "program",
        "production",
        "weapons",
        "icbm",
        "slbm",
        "enrichment",
    }

    def fetch_articles(self, days_back: int = 30) -> Iterator[Article]:
        """Fetch recent articles from 38 North RSS feed."""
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
            elif hasattr(entry, "updated_parsed") and entry.updated_parsed:
                pub_date = datetime(*entry.updated_parsed[:6])

            # Check cutoff
            if pub_date and pub_date < cutoff_date:
                continue

            title = entry.get("title", "No title")
            url = entry.get("link", "")

            if not url:
                continue

            # Check if relevant based on title/categories
            categories = [c.get("term", "").lower() for c in entry.get("tags", [])]
            title_lower = title.lower()

            is_relevant = any(
                kw in title_lower or kw in " ".join(categories)
                for kw in self.RELEVANT_KEYWORDS
            )

            # Fetch full text
            try:
                text = self._fetch_article_content(url)
                time.sleep(0.5)  # Be polite
            except Exception as e:
                print(f"  Error fetching {url}: {e}")
                text = entry.get("summary", "")

            # Check relevance in full text too
            if not is_relevant:
                is_relevant = any(kw in text.lower() for kw in self.RELEVANT_KEYWORDS)

            if not is_relevant:
                print(f"  Skipping (not relevant): {title[:50]}...")
                continue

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

        # 38 North article content
        content_el = soup.select_one(".entry-content, article .content, .post-content")

        if not content_el:
            return ""

        # Remove unwanted elements
        for el in content_el.select("script, style, .sharedaddy, .author-bio, .related-posts"):
            el.decompose()

        return content_el.get_text(separator="\n", strip=True)
