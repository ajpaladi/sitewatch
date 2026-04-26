"""
Scraper for Radio Free Europe / Radio Liberty (rferl.org)
Excellent for satellite imagery investigations and detailed construction analysis.
"""

from datetime import datetime, timedelta
from typing import Iterator
import time

import feedparser
from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper


class RFERLScraper(BaseScraper):
    """Scraper for Radio Free Europe / Radio Liberty - web scraping approach."""

    name = "rferl"
    base_url = "https://www.rferl.org/russia"

    # Keywords for filtering relevant articles
    RELEVANT_KEYWORDS = {
        "satellite",
        "imagery",
        "images",
        "military",
        "base",
        "construction",
        "russia",
        "belarus",
        "ukraine",
        "nuclear",
        "missile",
        "facility",
        "airfield",
        "secret",
        "build",
        "drone",
    }

    def fetch_articles(self, days_back: int = 30) -> Iterator[Article]:
        """Fetch recent articles from RFE/RL website."""
        cutoff_date = datetime.now() - timedelta(days=days_back)

        # Scrape multiple sections
        sections = [
            "https://www.rferl.org/russia",
            "https://www.rferl.org/ukraine",
            "https://www.rferl.org/belarus",
        ]

        seen_urls = set()

        for section_url in sections:
            print(f"  Fetching: {section_url}")
            try:
                response = self.session.get(section_url, timeout=30)
                response.raise_for_status()
            except Exception as e:
                print(f"  Error fetching {section_url}: {e}")
                continue

            soup = BeautifulSoup(response.text, "html.parser")

            # Find article links
            for link in soup.select("a[href*='/a/']"):
                url = link.get("href", "")
                if not url or url in seen_urls:
                    continue

                # Make absolute
                if url.startswith("/"):
                    url = f"https://www.rferl.org{url}"

                seen_urls.add(url)

                title = link.get_text(strip=True)
                if not title or len(title) < 15:
                    continue

                # Check relevance
                title_lower = title.lower()
                if not any(kw in title_lower for kw in self.RELEVANT_KEYWORDS):
                    continue

                # Fetch full article
                try:
                    text = self._fetch_article_content(url)
                    time.sleep(0.5)
                except Exception as e:
                    print(f"  Error fetching {url}: {e}")
                    continue

                yield Article(
                    url=url,
                    title=title,
                    published_date=None,  # Will try to parse from article
                    text=text,
                    source_name=self.name,
                )

    def _fetch_article_content(self, url: str) -> str:
        """Fetch full article content."""
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # RFE/RL article content
        content_el = soup.select_one(
            ".article__content, .body-container, .wsw, [class*='article-body']"
        )

        if not content_el:
            content_el = soup.select_one("article")

        if not content_el:
            return ""

        # Remove unwanted elements
        for el in content_el.select("script, style, .share, .related, .infographic-embed"):
            el.decompose()

        return content_el.get_text(separator="\n", strip=True)
