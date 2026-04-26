"""
Scraper for RBC Ukraine News (newsukraine.rbc.ua)
Ukrainian news - often has exact coordinates for military construction sites.
"""

from datetime import datetime, timedelta
from typing import Iterator
import re
import time

from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper


class RBCUkraineScraper(BaseScraper):
    """Scraper for RBC Ukraine News."""

    name = "rbc_ukraine"
    base_url = "https://newsukraine.rbc.ua/news"

    # No keyword filter - RBC Ukraine is focused enough on the topic

    def fetch_articles(self, days_back: int = 14) -> Iterator[Article]:
        """Fetch recent articles from RBC Ukraine."""
        cutoff_date = datetime.now() - timedelta(days=days_back)
        seen_urls = set()

        print(f"  Fetching: {self.base_url}")

        try:
            response = self.session.get(self.base_url, timeout=30)
            response.raise_for_status()
        except Exception as e:
            print(f"  Error fetching RBC Ukraine: {e}")
            return

        soup = BeautifulSoup(response.text, "html.parser")
        articles_found = 0

        # Find all links containing /news/ and a numeric ID
        for link_el in soup.select("a[href*='/news/']"):
            article_url = link_el.get("href", "")
            if not article_url:
                continue

            # Must have a numeric ID pattern
            if not re.search(r'-\d+\.html$', article_url):
                continue

            # Skip already seen
            if article_url in seen_urls:
                continue
            seen_urls.add(article_url)
            articles_found += 1

            # Get title from link text or fetch from article
            title = link_el.get_text(strip=True)

            # Fetch full article
            try:
                text, pub_date, fetched_title = self._fetch_article_content(article_url)
                if fetched_title:
                    title = fetched_title
                time.sleep(0.5)
            except Exception as e:
                print(f"  Error fetching {article_url}: {e}")
                continue

            # Check date cutoff
            if pub_date and pub_date < cutoff_date:
                print(f"  Reached articles older than {days_back} days")
                return

            if not title or len(title) < 10:
                continue

            yield Article(
                url=article_url,
                title=title,
                published_date=pub_date,
                text=text,
                source_name=self.name,
            )

        print(f"  Found {articles_found} articles on RBC Ukraine")

    def _fetch_article_content(self, url: str) -> tuple[str, datetime | None, str | None]:
        """Fetch article content, publication date, and title."""
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # Get title
        title = None
        title_el = soup.select_one("h1, .article-title, .news-title, [class*='title']")
        if title_el:
            title = title_el.get_text(strip=True)

        # Get publication date
        pub_date = None
        date_el = soup.select_one("time, [class*='date'], [class*='time']")
        if date_el:
            date_str = date_el.get("datetime") or date_el.get_text(strip=True)
            pub_date = self._parse_date(date_str)

        # Get content
        content_el = soup.select_one(
            "article .content, .article-content, .article__content, .news-content, [class*='body']"
        )

        if not content_el:
            content_el = soup.select_one("article")

        if not content_el:
            return "", pub_date, title

        # Remove unwanted elements
        for el in content_el.select("script, style, .ad, .social, nav, .related"):
            el.decompose()

        text = content_el.get_text(separator="\n", strip=True)
        return text, pub_date, title

    def _parse_date(self, date_str: str) -> datetime | None:
        """Parse date string."""
        if not date_str:
            return None

        try:
            return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        except ValueError:
            pass

        formats = ["%B %d, %Y", "%d %B %Y", "%Y-%m-%d", "%d.%m.%Y"]
        for fmt in formats:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except ValueError:
                continue

        return None
