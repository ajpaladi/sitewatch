"""
Scraper for United24 Media (united24media.com)
Ukrainian media - covers Russian military with satellite imagery.
"""

from datetime import datetime, timedelta
from typing import Iterator
import time
import re

from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper


class United24Scraper(BaseScraper):
    """Scraper for United24 Media."""

    name = "united24"
    base_url = "https://united24media.com/latest-news"

    # Keywords for filtering relevant articles
    RELEVANT_KEYWORDS = {
        "satellite",
        "imagery",
        "base",
        "construction",
        "facility",
        "military",
        "missile",
        "oreshnik",
        "radar",
        "airfield",
        "fortification",
        "buildup",
        "deployment",
    }

    def fetch_articles(self, days_back: int = 14) -> Iterator[Article]:
        """Fetch recent articles from United24 Media."""
        cutoff_date = datetime.now() - timedelta(days=days_back)
        page = 1
        max_pages = 5

        while page <= max_pages:
            url = f"{self.base_url}?page={page}" if page > 1 else self.base_url
            print(f"  Fetching page {page}: {url}")

            try:
                response = self.session.get(url, timeout=30)
                response.raise_for_status()
            except Exception as e:
                print(f"  Error fetching page {page}: {e}")
                break

            soup = BeautifulSoup(response.text, "html.parser")
            articles_found = 0

            # Find article cards
            for article_el in soup.select("article, .news-card, .post-item, [class*='article']"):
                link_el = article_el.select_one("a[href*='/latest-news/']")
                if not link_el:
                    link_el = article_el.select_one("a[href]")

                if not link_el:
                    continue

                article_url = link_el.get("href", "")
                if not article_url:
                    continue

                # Make absolute URL
                if article_url.startswith("/"):
                    article_url = f"https://united24media.com{article_url}"

                # Get title
                title_el = article_el.select_one("h2, h3, .title, [class*='title']")
                title = title_el.get_text(strip=True) if title_el else "No title"

                # Quick relevance check
                if not any(kw in title.lower() for kw in self.RELEVANT_KEYWORDS):
                    continue

                articles_found += 1

                # Fetch full article
                try:
                    text, pub_date = self._fetch_article_content(article_url)
                    time.sleep(0.5)
                except Exception as e:
                    print(f"  Error fetching {article_url}: {e}")
                    continue

                # Check date cutoff
                if pub_date and pub_date < cutoff_date:
                    continue

                yield Article(
                    url=article_url,
                    title=title,
                    published_date=pub_date,
                    text=text,
                    source_name=self.name,
                )

            if articles_found == 0:
                break

            page += 1

    def _fetch_article_content(self, url: str) -> tuple[str, datetime | None]:
        """Fetch article content and publication date."""
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # Get publication date
        pub_date = None
        date_el = soup.select_one("time, [class*='date'], [class*='time']")
        if date_el:
            date_str = date_el.get("datetime") or date_el.get_text(strip=True)
            pub_date = self._parse_date(date_str)

        # Get content
        content_el = soup.select_one(
            "article .content, .article-content, .post-content, [class*='body']"
        )

        if not content_el:
            content_el = soup.select_one("article")

        if not content_el:
            return "", pub_date

        # Remove unwanted elements
        for el in content_el.select("script, style, .ad, .social, nav"):
            el.decompose()

        text = content_el.get_text(separator="\n", strip=True)
        return text, pub_date

    def _parse_date(self, date_str: str) -> datetime | None:
        """Parse date string."""
        if not date_str:
            return None

        try:
            return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        except ValueError:
            pass

        # Try common formats
        formats = ["%B %d, %Y", "%d %B %Y", "%Y-%m-%d", "%d.%m.%Y"]
        for fmt in formats:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except ValueError:
                continue

        return None
