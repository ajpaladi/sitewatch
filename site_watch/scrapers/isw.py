"""
Scraper for Institute for the Study of War (ISW).
Detailed military analysis including fortifications and positions.
"""

from datetime import datetime, timedelta
from typing import Iterator
import time
import re

from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper


class ISWScraper(BaseScraper):
    """Scraper for Institute for the Study of War."""

    name = "isw"
    base_url = "https://www.understandingwar.org/"

    def fetch_articles(self, days_back: int = 30) -> Iterator[Article]:
        """Fetch recent articles from ISW website."""
        cutoff_date = datetime.now() - timedelta(days=days_back)

        # ISW publishes daily Russian Offensive Campaign Assessments
        # Scrape their publications page
        urls_to_try = [
            "https://www.understandingwar.org/publications",
            "https://www.understandingwar.org/backgrounder/russian-offensive-campaign-assessment",
        ]

        seen_urls = set()

        for page_url in urls_to_try:
            print(f"  Fetching: {page_url}")
            try:
                response = self.session.get(page_url, timeout=30)
                response.raise_for_status()
                soup = BeautifulSoup(response.text, "html.parser")

                # Find article links
                for link in soup.select("a[href*='/backgrounder/'], a[href*='/publication/']"):
                    url = link.get("href", "")
                    if not url:
                        continue

                    if not url.startswith("http"):
                        url = f"https://www.understandingwar.org{url}"

                    if url in seen_urls:
                        continue
                    seen_urls.add(url)

                    title = link.get_text(strip=True)
                    if not title or len(title) < 10:
                        continue

                    # Try to extract date from title or URL
                    pub_date = self._extract_date(title, url)

                    if pub_date and pub_date < cutoff_date:
                        continue

                    try:
                        text = self._fetch_article_content(url)
                        time.sleep(0.5)
                    except Exception as e:
                        print(f"    Error fetching {url}: {e}")
                        text = ""

                    if text:
                        yield Article(
                            url=url,
                            title=title,
                            published_date=pub_date,
                            text=text,
                            source_name=self.name,
                        )

            except Exception as e:
                print(f"    Error fetching {page_url}: {e}")

    def _extract_date(self, title: str, url: str) -> datetime | None:
        """Try to extract date from title or URL."""
        # Common patterns: "February 12, 2026" or "2026-02-12"
        patterns = [
            r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),?\s+(\d{4})',
            r'(\d{4})-(\d{2})-(\d{2})',
        ]

        combined = f"{title} {url}"

        for pattern in patterns:
            match = re.search(pattern, combined, re.IGNORECASE)
            if match:
                try:
                    if match.group(1).isdigit():
                        return datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
                    else:
                        month_map = {
                            'january': 1, 'february': 2, 'march': 3, 'april': 4,
                            'may': 5, 'june': 6, 'july': 7, 'august': 8,
                            'september': 9, 'october': 10, 'november': 11, 'december': 12
                        }
                        month = month_map.get(match.group(1).lower(), 1)
                        return datetime(int(match.group(3)), month, int(match.group(2)))
                except:
                    pass

        return None

    def _fetch_article_content(self, url: str) -> str:
        """Fetch full article content."""
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        content_el = soup.select_one(".field--name-body, .node__content, .content, article")

        if not content_el:
            return ""

        for el in content_el.select("script, style, .ad, nav, footer"):
            el.decompose()

        return content_el.get_text(separator="\n", strip=True)
