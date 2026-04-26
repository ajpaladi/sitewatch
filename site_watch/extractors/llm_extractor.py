"""
LLM-based extractor for site/location information from articles.
Supports Claude API (with async batching) and Ollama for local inference.
"""

import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator, Literal

try:
    import trafilatura
    HAS_TRAFILATURA = True
except ImportError:
    HAS_TRAFILATURA = False

from site_watch.scrapers.base import Article, ExtractedSite


EXTRACTION_PROMPT = """Extract locations where PHYSICAL CONSTRUCTION is happening (or has just finished) that would be VISIBLE from satellite imagery. This pipeline uses year-over-year Sentinel-2 imagery to detect ground-level change at the sites you extract.

ARTICLE TITLE: {title}
URL: {url}

ARTICLE TEXT:
{text}

---

EXTRACT locations matching any of these physical-construction patterns:
- Groundbreaking / broke ground / foundation stone laid / construction has begun
- Under construction / being built / being constructed / being developed / construction underway
- Expansion / being expanded / runway extension / terminal expansion / base expansion
- Large-scale construction / massive construction project / major construction project
- New airbase, runway, terminal, hangar, port, shipyard, factory, plant, missile site, radar installation, nuclear facility, etc. being built
- Satellite imagery directly reveals / shows / confirms new or expanded structures
- Facility that recently opened / inaugurated / became operational (construction just completed, still YoY-detectable)

DO NOT extract locations from articles about:
- Troop movements, weapons deliveries, convoys, military exercises, joint drills — no ground-level build activity
- Strikes, bombardment, damage, casualties, attacks — destruction, not construction
- Satellite imagery used for INTELLIGENCE / ESPIONAGE / TARGETING (e.g. "Iran used Chinese satellite to track US bases") — the article is ABOUT spying, not about construction visible in imagery
- Political announcements, speeches, meetings, ceremonies, retirements, personnel news
- Business openings inside existing buildings (new restaurant, lounge, store at an airport) — not detectable from space
- Cybersecurity, sanctions, diplomatic events
- Names of places mentioned only as context (e.g. "a meeting in Tehran") when no construction is described there
- Damage assessments of already-existing facilities

For EACH qualifying location, provide:
1. location_name: The specific named place from the article
2. address: Format as a geocodable address: "Facility/Place, City, Region, Country"
3. city: Nearest city or town (REQUIRED — skip the location if no city context is available)
4. country: Country name
5. facility_type: Specific type being built/expanded (airbase, runway, terminal, hangar, shipyard, port, factory, refinery, military base, naval base, missile site, radar installation, nuclear facility, launch pad, ammunition plant, etc.)
6. activity: Which construction phase — one of: groundbreaking, under_construction, expansion, recently_completed, operational
7. latitude: If article mentions exact coordinates, extract decimal degrees latitude
8. longitude: If article mentions exact coordinates, extract decimal degrees longitude

PRECISION RULES — these are hard filters, do not bend:
- COORDINATES ARE BEST: if exact lat/lon are in the article text, extract them.
- SPECIFIC NAMED FACILITIES ONLY. If the article says "a shipyard in India" with no specific name, DO NOT extract — that's not geocodable.
- REQUIRE CITY CONTEXT. "Shipyard, Canada" or "Air Base, Pakistan" is NOT enough. If you can't identify the city/town or a specific facility name that pinpoints within ~10km, skip the location.
- Skip vague qualifiers: "the region", "military bases", "various sites", "near the border", "somewhere in", "across the country".

Respond with JSON array. If no qualifying construction locations found, return [].

Example output:
[
  {{"location_name": "Mageshima Island Air Base", "address": "Mageshima Island, Kagoshima Prefecture, Japan", "city": "Nishinoomote", "country": "Japan", "facility_type": "military airbase", "activity": "under_construction", "latitude": null, "longitude": null}},
  {{"location_name": "Uralmash Plant No. 9", "address": "Uralmash, Yekaterinburg, Sverdlovsk Oblast, Russia", "city": "Yekaterinburg", "country": "Russia", "facility_type": "factory", "activity": "expansion", "latitude": null, "longitude": null}},
  {{"location_name": "New radar site", "address": "Coastal facility, Fuzhou, Fujian Province, China", "city": "Fuzhou", "country": "China", "facility_type": "radar installation", "activity": "groundbreaking", "latitude": 26.0745, "longitude": 119.2965}}
]

JSON response:"""


@dataclass
class ExtractionResult:
    """Result from LLM extraction."""

    article_url: str
    locations: list[dict]
    raw_response: str
    model: str
    tokens_used: int | None = None


class LLMExtractor:
    """Extract structured location/facility data from articles using LLMs."""

    def __init__(
        self,
        provider: Literal["claude", "ollama"] = "claude",
        model: str | None = None,
        workers: int = 10,
    ):
        self.provider = provider
        self.workers = workers

        if provider == "claude":
            self.model = model or "claude-sonnet-4-20250514"
            self._init_claude()
        elif provider == "ollama":
            self.model = model or "llama3.1:8b"
            self._init_ollama()
        else:
            raise ValueError(f"Unknown provider: {provider}")

    def _init_claude(self):
        """Initialize Claude sync + async clients."""
        try:
            import anthropic

            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError(
                    "ANTHROPIC_API_KEY environment variable not set. "
                    "Set it with: export ANTHROPIC_API_KEY=your_key"
                )
            self.client = anthropic.Anthropic(api_key=api_key)
            self.async_client = anthropic.AsyncAnthropic(api_key=api_key)
        except ImportError:
            raise ImportError("anthropic package not installed. Run: poetry install --extras llm")

    def _init_ollama(self):
        """Initialize Ollama client."""
        import requests

        # Test Ollama is running
        try:
            resp = requests.get("http://localhost:11434/api/tags", timeout=5)
            resp.raise_for_status()
        except Exception as e:
            raise ConnectionError(f"Cannot connect to Ollama at localhost:11434: {e}")

        self.ollama_url = "http://localhost:11434/api/generate"

    def fetch_full_text(self, url: str) -> str | None:
        """Fetch full article text using trafilatura."""
        if not HAS_TRAFILATURA:
            return None
        try:
            downloaded = trafilatura.fetch_url(url)
            if downloaded:
                return trafilatura.extract(downloaded)
        except Exception:
            pass
        return None

    def _prepare_prompt(self, article: Article, fetch_text: bool = False) -> str:
        """Prepare extraction prompt for an article, optionally fetching full text."""
        text = article.text or ""

        if fetch_text and (not text or len(text) < 200):
            full_text = self.fetch_full_text(article.url)
            if full_text:
                text = full_text

        text = text[:8000] if text else ""

        return EXTRACTION_PROMPT.format(
            title=article.title,
            url=article.url,
            text=text,
        )

    def extract_from_article(self, article: Article, fetch_text: bool = False) -> ExtractionResult:
        """Extract location/facility information from a single article."""
        prompt = self._prepare_prompt(article, fetch_text)

        if self.provider == "claude":
            return self._extract_claude(article.url, prompt)
        else:
            return self._extract_ollama(article.url, prompt)

    def _extract_claude(self, url: str, prompt: str) -> ExtractionResult:
        """Extract using Claude API."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )

        raw_text = response.content[0].text
        locations = self._parse_json_response(raw_text)

        return ExtractionResult(
            article_url=url,
            locations=locations,
            raw_response=raw_text,
            model=self.model,
            tokens_used=response.usage.input_tokens + response.usage.output_tokens,
        )

    async def _extract_claude_async(self, url: str, prompt: str) -> ExtractionResult:
        """Extract using Claude API (async)."""
        response = await self.async_client.messages.create(
            model=self.model,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )

        raw_text = response.content[0].text
        locations = self._parse_json_response(raw_text)

        return ExtractionResult(
            article_url=url,
            locations=locations,
            raw_response=raw_text,
            model=self.model,
            tokens_used=response.usage.input_tokens + response.usage.output_tokens,
        )

    def _extract_ollama(self, url: str, prompt: str) -> ExtractionResult:
        """Extract using Ollama local model."""
        import requests

        response = requests.post(
            self.ollama_url,
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()

        raw_text = result.get("response", "")
        locations = self._parse_json_response(raw_text)

        return ExtractionResult(
            article_url=url,
            locations=locations,
            raw_response=raw_text,
            model=self.model,
        )

    def _parse_json_response(self, text: str) -> list[dict]:
        """Parse JSON from LLM response, handling various formats."""
        text = text.strip()

        # Try direct parse
        try:
            result = json.loads(text)
            if isinstance(result, list):
                return result
            return []
        except json.JSONDecodeError:
            pass

        # Try to find JSON array in the response
        start_idx = text.find("[")
        end_idx = text.rfind("]")

        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            try:
                result = json.loads(text[start_idx : end_idx + 1])
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                pass

        return []

    def _result_to_sites(self, article: Article, result: ExtractionResult) -> list[ExtractedSite]:
        """Convert an ExtractionResult into a list of ExtractedSite objects."""
        sites = []
        for loc in result.locations:
            geocode_query = loc.get("address") or loc.get("location_name")
            lat = loc.get("latitude")
            lon = loc.get("longitude")

            sites.append(
                ExtractedSite(
                    source_url=article.url,
                    source_name=article.source_name,
                    title=article.title,
                    published_date=article.published_date,
                    location_name=geocode_query,
                    latitude=lat,
                    longitude=lon,
                    city=loc.get("city"),
                    country=loc.get("country"),
                    facility_type=loc.get("facility_type"),
                    actor=loc.get("actor"),
                    construction_stage=loc.get("activity"),
                    raw_text=loc.get("location_name"),
                    precision=5 if (lat and lon) else 4,
                    precision_reason=(
                        "LLM-extracted with coordinates"
                        if (lat and lon)
                        else "LLM-extracted address"
                    ),
                )
            )
        return sites

    async def _extract_batch_claude_async(
        self,
        articles: list[Article],
        fetch_text: bool = False,
        verbose: bool = True,
    ) -> list[ExtractedSite]:
        """Extract from all articles concurrently using Claude async API.

        Uses a semaphore to limit concurrent requests and a thread pool
        for text fetching (trafilatura is sync/blocking).
        """
        semaphore = asyncio.Semaphore(self.workers)
        total_tokens = 0
        total_locations = 0
        completed = 0
        errors = 0
        all_sites: list[ExtractedSite] = []
        lock = asyncio.Lock()
        start_time = time.monotonic()

        # Pre-fetch text in parallel using threads (trafilatura is sync)
        prompts: list[str] = []
        if fetch_text:
            if verbose:
                print(f"    Fetching full text for articles with short/missing text...")
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                prompts = list(pool.map(
                    lambda a: self._prepare_prompt(a, fetch_text=True),
                    articles,
                ))
            if verbose:
                print(f"    Text fetched. Starting extraction...\n")
        else:
            prompts = [self._prepare_prompt(a, fetch_text=False) for a in articles]

        async def process_one(idx: int, article: Article, prompt: str):
            nonlocal total_tokens, total_locations, completed, errors

            async with semaphore:
                try:
                    result = await self._extract_claude_async(article.url, prompt)
                except Exception as e:
                    async with lock:
                        errors += 1
                        completed += 1
                    if verbose:
                        print(f"  [{completed}/{len(articles)}] {article.title[:60]}... ERROR: {e}")
                    return

                sites = self._result_to_sites(article, result)

            async with lock:
                completed += 1
                all_sites.extend(sites)
                if result.tokens_used:
                    total_tokens += result.tokens_used
                total_locations += len(sites)

            if verbose:
                loc_strs = []
                for s in sites:
                    if s.latitude and s.longitude:
                        loc_strs.append(f"{s.location_name} [{s.latitude}, {s.longitude}]")
                    else:
                        loc_strs.append(str(s.location_name))

                elapsed = time.monotonic() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (len(articles) - completed) / rate if rate > 0 else 0

                status = f"  [{completed}/{len(articles)}] {article.title[:60]}..."
                if loc_strs:
                    print(status)
                    for loc_str in loc_strs:
                        print(f"      -> {loc_str}")
                else:
                    print(status)

                # Print progress stats every 50 articles
                if completed % 50 == 0:
                    print(
                        f"\n    --- Progress: {completed}/{len(articles)}"
                        f" | {rate:.1f} articles/sec"
                        f" | ETA: {eta:.0f}s"
                        f" | tokens: {total_tokens:,}"
                        f" | locations: {total_locations} ---\n"
                    )

        # Launch all tasks
        tasks = [
            asyncio.create_task(process_one(i, article, prompt))
            for i, (article, prompt) in enumerate(zip(articles, prompts))
        ]
        await asyncio.gather(*tasks)

        elapsed = time.monotonic() - start_time

        if verbose:
            print(f"\n>>> Extraction complete")
            print(f"    Articles processed: {len(articles)}")
            print(f"    Locations extracted: {total_locations}")
            print(f"    Errors: {errors}")
            print(f"    Total tokens: {total_tokens:,}")
            print(f"    Wall time: {elapsed:.1f}s ({len(articles)/elapsed:.1f} articles/sec)")
            print(f"    Concurrent workers: {self.workers}")

        return all_sites

    def extract_from_articles(
        self,
        articles: list[Article],
        verbose: bool = True,
        fetch_text: bool = False,
    ) -> Iterator[ExtractedSite]:
        """Extract sites from multiple articles.

        For Claude provider with workers > 1, uses async batching for speed.
        For Ollama or workers=1, falls back to sequential processing.

        Args:
            articles: List of articles to process
            verbose: Print progress
            fetch_text: Fetch full article text via trafilatura if RSS text is short
        """
        if verbose:
            print(f"\n>>> Extracting locations from {len(articles)} articles")
            if fetch_text:
                print(f"    (fetching full text when needed)")

        # Use async batching for Claude with multiple workers
        if self.provider == "claude" and self.workers > 1:
            if verbose:
                print(f"    Using async batching ({self.workers} concurrent workers)")

            sites = asyncio.run(
                self._extract_batch_claude_async(articles, fetch_text, verbose)
            )
            yield from sites
            return

        # Sequential fallback for Ollama or single-worker mode
        if verbose:
            print()

        total_tokens = 0
        total_locations = 0

        for i, article in enumerate(articles):
            if verbose:
                print(f"  [{i+1}/{len(articles)}] {article.title[:70]}...")

            try:
                result = self.extract_from_article(article, fetch_text=fetch_text)

                if result.tokens_used:
                    total_tokens += result.tokens_used

                for loc in result.locations:
                    geocode_query = loc.get("address") or loc.get("location_name")
                    lat = loc.get("latitude")
                    lon = loc.get("longitude")

                    if verbose:
                        if lat and lon:
                            print(f"      -> {geocode_query} [{lat}, {lon}]")
                        else:
                            print(f"      -> {geocode_query}")

                    total_locations += 1

                    yield ExtractedSite(
                        source_url=article.url,
                        source_name=article.source_name,
                        title=article.title,
                        published_date=article.published_date,
                        location_name=geocode_query,
                        latitude=lat,
                        longitude=lon,
                        city=loc.get("city"),
                        country=loc.get("country"),
                        facility_type=loc.get("facility_type"),
                        actor=loc.get("actor"),
                        construction_stage=loc.get("activity"),
                        raw_text=loc.get("location_name"),
                        precision=5 if (lat and lon) else 4,
                        precision_reason=(
                            "LLM-extracted with coordinates"
                            if (lat and lon)
                            else "LLM-extracted address"
                        ),
                    )

            except Exception as e:
                if verbose:
                    print(f"      Error: {e}")

        if verbose:
            print(f"\n>>> Summary:")
            print(f"    Total locations extracted: {total_locations}")
            if total_tokens:
                print(f"    Total tokens used: {total_tokens:,}")


def load_articles_from_jsonl(filepath: str) -> list[Article]:
    """Load articles from a JSONL file."""
    articles = []

    with open(filepath) as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            articles.append(
                Article(
                    url=data["url"],
                    title=data["title"],
                    published_date=(
                        datetime.fromisoformat(data["published_date"])
                        if data.get("published_date")
                        else None
                    ),
                    text=data.get("text", ""),
                    source_name=data.get("source", "unknown"),
                )
            )

    return articles
