"""
Scraper for Meduza (meduza.io/en)
Independent Russian news outlet - covers Russian military activities.
"""

from datetime import datetime, timedelta
from typing import Iterator
import time

from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper


class MeduzaScraper(BaseScraper):
    """Scraper for Meduza English news using RSS."""

    name = "meduza"
    base_url = "https://meduza.io/en"
    rss_url = "https://meduza.io/rss/en/all"

    # Keywords for filtering relevant articles
    RELEVANT_KEYWORDS = {
        "military",
        "base",
        "construction",
        "russia",
        "ukraine",
        "war",
        "army",
        "missile",
        "drone",
        "attack",
        "strike",
        "forces",
        "troops",
        "occupied",
        "crimea",
        "nuclear",
        "zaporizhzhia",
        "kherson",
        "donbas",
        "kursk",
    }

    def fetch_articles(self, days_back: int = 14) -> Iterator[Article]:
        """Fetch recent articles from Meduza RSS feed."""
        import feedparser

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

            if not url:
                continue

            # Quick relevance check
            title_lower = title.lower()
            summary = entry.get("summary", "").lower()
            if not any(kw in title_lower or kw in summary for kw in self.RELEVANT_KEYWORDS):
                continue

            # Fetch full article
            try:
                text, _ = self._fetch_article_content(url)
                time.sleep(0.5)
            except Exception as e:
                print(f"  Error fetching {url}: {e}")
                text = entry.get("summary", "")

            yield Article(
                url=url,
                title=title,
                published_date=pub_date,
                text=text,
                source_name=self.name,
            )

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

        # Get content - Meduza uses various content containers
        content_el = soup.select_one(
            ".GeneralMaterial-article, .SimpleBlock-content, article, [class*='content']"
        )

        if not content_el:
            return "", pub_date

        # Remove unwanted elements
        for el in content_el.select("script, style, .share, .related, nav"):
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

        formats = ["%B %d, %Y", "%d %B %Y", "%Y-%m-%d", "%d.%m.%Y"]
        for fmt in formats:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except ValueError:
                continue

        return None
