"""
Region-based extractor for construction site monitoring.

Extracts geographic references at ANY level of specificity:
- Exact coordinates (best)
- Named facilities
- Villages/towns
- Cities
- Oblasts/regions
- Countries (least specific, but still useful for narrowing)

Designed to work with satellite imagery change detection pipeline.
"""

import re
import spacy
from datetime import datetime
from dataclasses import dataclass
from typing import Iterator

from site_watch.scrapers.base import Article, ExtractedSite


# Construction-related keywords that signal relevant articles
CONSTRUCTION_KEYWORDS = {
    # Building activity
    "construct", "construction", "building", "built", "build",
    "expand", "expanding", "expansion", "expanded",
    "develop", "developing", "development",
    "upgrade", "upgrading", "modernize", "modernizing",
    # Infrastructure
    "new base", "new facility", "new site", "new installation",
    "military base", "air base", "airbase", "naval base",
    "radar", "missile", "launch site", "test range",
    "runway", "hangar", "bunker", "fortification",
    # Status
    "under construction", "being built", "planned", "proposed",
    "satellite imagery", "satellite image", "shows",
}


@dataclass
class ExtractedRegion:
    """A geographic region extracted from an article."""
    location_name: str
    location_type: str  # "coordinates", "facility", "village", "city", "region", "country"
    latitude: float | None
    longitude: float | None
    bbox: tuple[float, float, float, float] | None  # (min_lon, min_lat, max_lon, max_lat)
    country: str | None
    context: str | None  # Sentence where location was mentioned
    construction_signal: bool  # True if construction keywords nearby
    source_url: str
    source_title: str


class RegionExtractor:
    """Extract geographic regions from articles for satellite imagery analysis."""

    def __init__(self, model: str = "en_core_web_sm"):
        print(f"  Loading spaCy model: {model}")
        self.nlp = spacy.load(model)

        # Coordinate patterns
        self.coord_patterns = [
            r'(\d{1,3}\.\d{4,})\s*[,\s]\s*(\d{1,3}\.\d{4,})',
            r'(\d{1,3}\.\d+)°?\s*[NS]\s*[,\s]\s*(\d{1,3}\.\d+)°?\s*[EW]',
        ]

        # Known regions for country inference
        self.russian_regions = {
            "moscow", "volgograd", "belgorod", "rostov", "krasnodar", "voronezh",
            "kursk", "bryansk", "smolensk", "pskov", "saratov", "samara",
            "kazan", "nizhny novgorod", "yekaterinburg", "chelyabinsk", "omsk",
            "novosibirsk", "krasnoyarsk", "irkutsk", "vladivostok", "murmansk",
            "arkhangelsk", "st. petersburg", "saint petersburg", "kaliningrad",
            "sevastopol", "simferopol", "astrakhan", "volzhsky", "engels",
            "akhtubinsk", "kapustin yar", "novorossiysk", "tuapse", "anapa",
            "siberia", "crimea", "krasnodar krai", "stavropol", "dagestan",
            "chechnya", "ingushetia", "north ossetia", "kabardino-balkaria",
            "tatarstan", "bashkortostan", "perm", "orenburg", "tyumen",
        }

        self.ukrainian_regions = {
            "kyiv", "kiev", "kharkiv", "odesa", "odessa", "dnipro", "zaporizhzhia",
            "lviv", "donetsk", "luhansk", "mariupol", "kherson", "mykolaiv",
            "poltava", "chernihiv", "sumy", "zhytomyr", "rivne", "lutsk",
            "ivano-frankivsk", "ternopil", "khmelnytskyi", "vinnytsia", "cherkasy",
            "kropyvnytskyi", "bakhmut", "kramatorsk", "sloviansk", "severodonetsk",
            "crimea", "donbas", "donbass",
        }

        # Blocklist - things that look like locations but aren't
        self.blocklist = {
            # Organizations
            "nato", "eu", "un", "osce", "cis", "iaea", "icbm",
            # Social media / news sources
            "telegram", "twitter", "facebook", "reuters", "associated press",
            "militarnyi", "meduza", "rfe/rl", "rferl", "kyiv independent",
            "bbc", "cnn", "guardian", "nyt", "new york times", "washington post",
            # Days/months
            "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
            "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november", "december",
            # Nationalities (not locations)
            "russian", "ukrainian", "american", "chinese", "iranian", "israeli",
            "british", "french", "german", "polish", "turkish",
            # Weapon/equipment names that get misclassified
            "patriot", "himars", "atacms", "javelin", "stinger", "abrams", "leopard",
            "bayraktar", "shahed", "geran", "lancet", "kinzhal", "kalibr", "iskander",
            "oreshnik", "sarmat", "yars", "topol", "bulava", "zircon", "onyx",
            "s-300", "s-400", "s-500", "pantsir", "tor", "buk",
            "su-57", "su-35", "su-34", "mig-29", "mig-31", "f-16", "f-35",
            "deep strike", "destinus", "panavia", "lockheed", "martin", "boeing",
            "raytheon", "northrop", "grumman", "rheinmetall", "bae systems",
            # Generic terms
            "the west", "the east", "the kremlin", "kremlin", "pentagon", "white house",
            "ministry", "defense ministry", "foreign ministry",
            # Countries (too broad - handle separately)
            "ukraine", "russia", "united states", "u.s.", "usa", "china", "iran",
            "belarus", "poland", "germany", "france", "uk", "britain", "israel",
            "europe", "asia", "middle east", "nato countries", "the united states",
            "japan", "finland", "sweden", "norway", "netherlands", "belgium",
            "saudi arabia", "turkey", "india", "pakistan", "north korea", "south korea",
            "brazil", "canada", "australia", "italy", "spain", "greece", "romania",
            "hungary", "czech republic", "slovakia", "bulgaria", "serbia", "croatia",
            "oman", "qatar", "uae", "egypt", "iraq", "syria", "jordan", "lebanon",
            # Regions too broad
            "earth", "atlantic", "pacific", "arctic", "baltic", "black sea",
            "mediterranean", "caspian", "the west", "the east", "western", "eastern",
            # Common false positives
            "photo", "video", "image", "source", "report", "news", "update",
            "world", "global", "international", "region", "area", "zone",
        }

    def _has_construction_signal(self, text: str) -> bool:
        """Check if text contains construction-related keywords."""
        text_lower = text.lower()
        return any(kw in text_lower for kw in CONSTRUCTION_KEYWORDS)

    def _extract_coordinates(self, text: str) -> list[tuple[float, float]]:
        """Extract coordinate pairs from text."""
        coords = []
        for pattern in self.coord_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                try:
                    lat = float(match[0])
                    lon = float(match[1])
                    if -90 <= lat <= 90 and -180 <= lon <= 180:
                        coords.append((lat, lon))
                except (ValueError, IndexError):
                    continue
        return coords

    def _infer_country(self, location: str, text: str) -> str | None:
        """Infer country from location name or article context."""
        loc_lower = location.lower()
        text_lower = text.lower()

        # Check if location is a known Russian region
        if loc_lower in self.russian_regions:
            return "Russia"

        # Check if location is a known Ukrainian region
        if loc_lower in self.ukrainian_regions:
            return "Ukraine"

        # Check article context for country mentions
        if "russia" in text_lower or "russian" in text_lower:
            return "Russia"
        if "ukraine" in text_lower or "ukrainian" in text_lower:
            return "Ukraine"
        if "china" in text_lower or "chinese" in text_lower:
            return "China"
        if "iran" in text_lower or "iranian" in text_lower:
            return "Iran"
        if "north korea" in text_lower:
            return "North Korea"
        if "belarus" in text_lower:
            return "Belarus"

        return None

    def _classify_location_type(self, entity_label: str, name: str) -> str:
        """Classify location specificity."""
        name_lower = name.lower()

        # Check for facility indicators
        facility_words = ["base", "facility", "plant", "refinery", "airport", "port",
                         "site", "installation", "complex", "center", "station"]
        if any(w in name_lower for w in facility_words):
            return "facility"

        # Check for region/oblast indicators
        region_words = ["oblast", "region", "krai", "republic", "district", "raion"]
        if any(w in name_lower for w in region_words):
            return "region"

        # GPE could be city or country
        if entity_label == "GPE":
            # Known countries
            countries = {"russia", "ukraine", "china", "iran", "belarus", "syria",
                        "turkey", "poland", "germany", "united states", "usa"}
            if name_lower in countries:
                return "country"
            return "city"  # Default GPE to city

        if entity_label == "FAC":
            return "facility"

        if entity_label == "LOC":
            return "region"

        return "city"  # Default

    def _get_sentence_context(self, text: str, entity_text: str) -> str | None:
        """Get the sentence containing the entity."""
        sentences = text.split('.')
        for sent in sentences:
            if entity_text in sent:
                return sent.strip()[:200]  # Limit length
        return None

    def extract_from_article(self, article: Article) -> list[dict]:
        """Extract all geographic references from an article."""
        text = article.text or ""
        title = article.title or ""
        full_text = title + " " + text

        # Check if article has construction signals
        has_construction = self._has_construction_signal(full_text)

        entities = []
        seen = set()

        # Priority 1: Extract exact coordinates
        coords = self._extract_coordinates(full_text)
        for lat, lon in coords:
            coord_name = f"{lat:.4f}, {lon:.4f}"
            if coord_name not in seen:
                seen.add(coord_name)
                entities.append({
                    "location_name": coord_name,
                    "location_type": "coordinates",
                    "latitude": lat,
                    "longitude": lon,
                    "country": self._infer_country("", full_text),
                    "context": None,
                    "construction_signal": has_construction,
                })

        # Priority 2: Extract all named locations with spaCy
        doc = self.nlp(full_text[:100000])

        for ent in doc.ents:
            if ent.label_ not in {"GPE", "FAC", "LOC"}:
                continue

            name = ent.text.strip()
            name_lower = name.lower()

            # Skip blocklisted terms
            if name_lower in self.blocklist:
                continue

            # Skip very short names
            if len(name) < 3:
                continue

            # Skip if already seen
            if name_lower in seen:
                continue

            seen.add(name_lower)

            # Classify location type
            loc_type = self._classify_location_type(ent.label_, name)

            # Skip country-level for now (too broad)
            if loc_type == "country":
                continue

            # Get context
            context = self._get_sentence_context(full_text, name)

            entities.append({
                "location_name": name,
                "location_type": loc_type,
                "latitude": None,
                "longitude": None,
                "country": self._infer_country(name, full_text),
                "context": context,
                "construction_signal": has_construction,
            })

        return entities

    def extract_from_articles(
        self,
        articles: list[Article],
        construction_only: bool = True,
        verbose: bool = True,
    ) -> Iterator[ExtractedSite]:
        """Extract regions from multiple articles.

        Args:
            articles: List of articles to process
            construction_only: If True, only extract from articles with construction keywords
            verbose: Print progress
        """
        all_entities = []
        articles_with_construction = 0

        if verbose:
            print(f"\n>>> Extracting geographic references from {len(articles)} articles")

        for i, article in enumerate(articles):
            if verbose and (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(articles)} articles...")

            entities = self.extract_from_article(article)

            # Track construction articles
            if entities and entities[0].get("construction_signal"):
                articles_with_construction += 1

            for ent in entities:
                # Filter to construction-related only if requested
                if construction_only and not ent.get("construction_signal"):
                    continue

                all_entities.append({
                    "article": article,
                    "entity": ent,
                })

        if verbose:
            print(f"  Articles with construction signals: {articles_with_construction}")
            print(f"  Total locations extracted: {len(all_entities)}")

            # Count by type
            type_counts = {}
            for e in all_entities:
                t = e["entity"]["location_type"]
                type_counts[t] = type_counts.get(t, 0) + 1
            print(f"  By type: {type_counts}")

        # Yield ExtractedSite objects
        for ent_data in all_entities:
            article = ent_data["article"]
            ent = ent_data["entity"]

            yield ExtractedSite(
                source_url=article.url,
                source_name=article.source_name,
                title=article.title,
                published_date=article.published_date,
                location_name=ent["location_name"],
                latitude=ent.get("latitude"),
                longitude=ent.get("longitude"),
                country=ent.get("country"),
                facility_type=ent["location_type"],
                actor=None,
                construction_stage="unknown",
                raw_text=ent.get("context"),
            )
