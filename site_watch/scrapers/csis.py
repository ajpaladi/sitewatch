"""
Scraper for CSIS (Center for Strategic and International Studies).
Think tank analysis including satellite imagery projects.
"""

from datetime import datetime, timedelta
from typing import Iterator
import time
import re

from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper


class CSISScraper(BaseScraper):
    """Scraper for CSIS analysis."""

    name = "csis"
    base_url = "https://www.csis.org/"

    def fetch_articles(self, days_back: int = 60) -> Iterator[Article]:
        """Fetch recent articles from CSIS website."""
        cutoff_date = datetime.now() - timedelta(days=days_back)

        # CSIS has various program pages with relevant content
        pages = [
            "https://www.csis.org/programs/international-security-program",
            "https://www.csis.org/topics/defense-and-security",
            "https://www.csis.org/regions/russia-and-eurasia",
            "https://www.csis.org/regions/asia",
        ]

        seen_urls = set()

        for page_url in pages:
            print(f"  Fetching: {page_url}")
            try:
                response = self.session.get(page_url, timeout=30)
                response.raise_for_status()
                soup = BeautifulSoup(response.text, "html.parser")

                # Find article links
                for link in soup.select("a[href*='/analysis/'], a[href*='/commentary/']"):
                    url = link.get("href", "")
                    if not url:
                        continue

                    if not url.startswith("http"):
                        url = f"https://www.csis.org{url}"

                    if url in seen_urls:
                        continue
                    seen_urls.add(url)

                    title = link.get_text(strip=True)
                    if not title or len(title) < 10:
                        continue

                    try:
                        text, pub_date = self._fetch_article_content(url)
                        time.sleep(0.5)
                    except Exception as e:
                        print(f"    Error fetching {url}: {e}")
                        continue

                    if pub_date and pub_date < cutoff_date:
                        continue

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

    def _fetch_article_content(self, url: str) -> tuple[str, datetime | None]:
        """Fetch full article content and date."""
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # Extract date
        pub_date = None
        date_el = soup.select_one("time, .date, .published")
        if date_el:
            date_text = date_el.get("datetime") or date_el.get_text(strip=True)
            pub_date = self._parse_date(date_text)

        # Extract content
        content_el = soup.select_one(".body-content, .node-content, article .content")

        if not content_el:
            return "", pub_date

        for el in content_el.select("script, style, .ad, nav, footer"):
            el.decompose()

        return content_el.get_text(separator="\n", strip=True), pub_date

    def _parse_date(self, date_text: str) -> datetime | None:
        """Parse date from various formats."""
        patterns = [
            (r'(\d{4})-(\d{2})-(\d{2})', lambda m: datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))),
            (r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),?\s+(\d{4})',
             lambda m: datetime(int(m.group(3)), self._month_to_num(m.group(1)), int(m.group(2)))),
        ]

        for pattern, parser in patterns:
            match = re.search(pattern, date_text, re.IGNORECASE)
            if match:
                try:
                    return parser(match)
                except:
                    pass
        return None

    def _month_to_num(self, month: str) -> int:
        months = {
            'january': 1, 'february': 2, 'march': 3, 'april': 4,
            'may': 5, 'june': 6, 'july': 7, 'august': 8,
            'september': 9, 'october': 10, 'november': 11, 'december': 12
        }
        return months.get(month.lower(), 1)
