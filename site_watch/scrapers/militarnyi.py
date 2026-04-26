"""
Scraper for Militarnyi (militarnyi.com)
Ukrainian defense news - covers Russian military construction, equipment, bases.
"""

from datetime import datetime, timedelta
from typing import Iterator
import re
import time

from bs4 import BeautifulSoup

from site_watch.scrapers.base import Article, BaseScraper


class MilitarnyiScraper(BaseScraper):
    """Scraper for Militarnyi defense news."""

    name = "militarnyi"
    base_url = "https://militarnyi.com/en/news/"

    def fetch_articles(self, days_back: int = 30) -> Iterator[Article]:
        """Fetch recent articles from Militarnyi."""
        cutoff_date = datetime.now() - timedelta(days=days_back)
        page = 1
        max_pages = 20  # Increased limit
        seen_urls = set()

        while page <= max_pages:
            url = self.base_url if page == 1 else f"{self.base_url}page/{page}/"
            print(f"  Fetching page {page}: {url}")

            try:
                response = self.session.get(url, timeout=30)
                # Check for 404 or redirect (end of pagination)
                if response.status_code == 404:
                    print(f"  Page {page} not found (404)")
                    break
                response.raise_for_status()
            except Exception as e:
                print(f"  Error fetching page {page}: {e}")
                break

            soup = BeautifulSoup(response.text, "html.parser")
            articles_found = 0

            # Try multiple selectors - site structure may vary
            article_elements = []

            # Method 1: collection items
            article_elements.extend(soup.select(".collection_news-item"))

            # Method 2: news items
            article_elements.extend(soup.select(".news_item"))

            # Method 3: list items with role
            article_elements.extend(soup.select("[role='listitem']"))

            # Method 4: Any article-like containers
            article_elements.extend(soup.select("article"))

            # Method 5: Links directly to news articles
            if not article_elements:
                # Fallback: find all news links and create pseudo-elements
                for link in soup.select("a[href*='/en/news/']"):
                    href = link.get("href", "")
                    if href and "/en/news/" in href and href != self.base_url:
                        if "/page/" not in href and not href.endswith("/news/"):
                            article_elements.append(link.parent or link)

            # Dedupe elements
            seen_elements = set()
            unique_elements = []
            for el in article_elements:
                el_id = str(el)[:200]  # Use first 200 chars as ID
                if el_id not in seen_elements:
                    seen_elements.add(el_id)
                    unique_elements.append(el)

            for article_el in unique_elements:
                # Find the article link
                link_el = article_el.select_one("a[href*='/en/news/']")
                if not link_el:
                    link_el = article_el if article_el.name == "a" else article_el.select_one("a[href]")
                if not link_el:
                    continue

                article_url = link_el.get("href", "")
                if not article_url:
                    continue

                # Make absolute URL if needed
                if article_url.startswith("/"):
                    article_url = f"https://militarnyi.com{article_url}"

                # Skip pagination and category links
                if "/page/" in article_url or article_url.endswith("/news/"):
                    continue
                if "/en/news/" not in article_url:
                    continue

                # Deduplicate
                if article_url in seen_urls:
                    continue
                seen_urls.add(article_url)

                # Get title
                title_el = article_el.select_one("h2, h3, h4, .title, .news_title")
                if title_el:
                    title = title_el.get_text(strip=True)
                else:
                    img_el = article_el.select_one("img[alt]")
                    if img_el and img_el.get("alt"):
                        title = img_el.get("alt")
                    else:
                        title = link_el.get_text(strip=True) or "No title"

                if not title or title == "No title" or len(title) < 5:
                    continue

                # Get date if available
                date_el = article_el.select_one("time, .data-card.time, [class*='date']")
                pub_date = None
                if date_el:
                    date_str = date_el.get("datetime") or date_el.get_text(strip=True)
                    pub_date = self._parse_date(date_str)

                # Check if we're past the cutoff
                if pub_date and pub_date < cutoff_date:
                    print(f"  Reached articles older than {days_back} days")
                    return

                articles_found += 1

                # Fetch full article text
                try:
                    text = self._fetch_article_content(article_url)
                    time.sleep(0.3)  # Be polite
                except Exception as e:
                    print(f"  Error fetching article: {e}")
                    text = ""

                yield Article(
                    url=article_url,
                    title=title,
                    published_date=pub_date,
                    text=text,
                    source_name=self.name,
                )

            if articles_found == 0:
                print(f"  No articles found on page {page}")
                break

            print(f"  Found {articles_found} articles on page {page}")
            page += 1
            time.sleep(0.5)  # Be polite between pages

    def _fetch_article_content(self, url: str) -> str:
        """Fetch the full article content."""
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # Find article content - try multiple selectors
        content_el = soup.select_one(
            ".news-content-copy .w-richtext, .news-content-copy, .entry-content, article .content, .post-content"
        )

        if not content_el:
            # Fallback to main content area
            content_el = soup.select_one("main, article, .content")

        if not content_el:
            return ""

        # Remove unwanted elements
        for el in content_el.select("script, style, nav, .sharedaddy, .jp-relatedposts, footer, header"):
            el.decompose()

        return content_el.get_text(separator="\n", strip=True)

    def _parse_date(self, date_str: str) -> datetime | None:
        """Parse various date formats."""
        if not date_str:
            return None

        # Try ISO format first
        try:
            return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        except ValueError:
            pass

        # Try common formats
        formats = [
            "%B %d, %Y",  # February 11, 2026
            "%d %B %Y",  # 11 February 2026
            "%Y-%m-%d",  # 2026-02-11
            "%d.%m.%Y",  # 11.02.2026
        ]

        for fmt in formats:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except ValueError:
                continue

        return None
