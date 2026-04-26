"""
NER-based extractor using spaCy for entity extraction.
No LLM required - uses spaCy NER + sentence transformers for filtering.
"""

import re
import spacy
from datetime import datetime
from typing import Iterator

from site_watch.scrapers.base import Article, ExtractedSite
from site_watch.classifiers import PrecisionClassifier


# Blocklist of military equipment, weapons, and non-location terms
EQUIPMENT_BLOCKLIST = {
    # Drones/UAVs
    "avt-1", "avt-2", "fpv", "shahed", "geran", "lancet", "orlan", "mavic",
    "bayraktar", "tb2", "mohajer", "ababil",
    # Vehicles
    "baz-69092", "mt-lb", "bmp", "btr", "bmd", "t-72", "t-80", "t-90",
    "leopard", "abrams", "challenger", "bradley", "stryker", "humvee",
    # Missiles/Weapons
    "kalibr", "iskander", "kinzhal", "kh-101", "kh-555", "onyx", "zircon",
    "himars", "atacms", "javelin", "stinger", "patriot", "nasams", "iris-t",
    "s-300", "s-400", "s-500", "tor", "buk", "pantsir", "tunguska",
    "oreshnik", "sarmat", "yars", "topol", "bulava", "sineva",
    # Systems/Equipment
    "himera", "sunray", "starlink", "cicada", "reb", "ew", "adiz",
    # Aircraft
    "su-57", "su-35", "su-34", "su-30", "su-25", "mig-29", "mig-31",
    "f-16", "f-35", "f-22", "a-10", "b-52", "b-2", "b-1",
    "tu-95", "tu-160", "tu-22m", "il-76", "an-124",
    # Ships
    "moskva", "admiral", "frigate", "corvette", "submarine",
    # Generic terms
    "nato", "rfe/rl", "osint", "naftogaz", "gazprom", "lukoil",
    "telegram", "twitter", "facebook",
    # Common false positives
    "plant no", "plant no.", "the", "region", "oblast", "raion",
    # Generic/vague terms
    "prisons", "prison", "airport", "airbase", "base", "facility", "plant",
    "warehouse", "depot", "factory", "refinery", "port", "harbor",
    # Military units/organizations
    "akhmat", "wagner", "azov", "kraken", "aidar", "sparta",
    "vostok", "dnepr", "zapad", "tsentr", "sever", "yug",
}


class NERExtractor:
    """Extract locations from articles using spaCy NER + sentence transformer filtering."""

    def __init__(self, model: str = "en_core_web_sm", use_precision_filter: bool = True):
        """
        Initialize the NER extractor.

        Args:
            model: spaCy model to use (en_core_web_sm, en_core_web_md, en_core_web_lg, en_core_web_trf)
            use_precision_filter: Whether to filter with sentence transformers
        """
        print(f"  Loading spaCy model: {model}")
        self.nlp = spacy.load(model)

        # Entity types we care about - ONLY locations and facilities
        # FAC = facilities (buildings, airports, etc.)
        # LOC = locations (mountains, rivers, etc.)
        # GPE = geopolitical entities (countries, cities, states) - keep for now, filter later
        self.relevant_entity_types = {"FAC", "LOC", "GPE"}

        self.use_precision_filter = use_precision_filter
        if use_precision_filter:
            self.classifier = PrecisionClassifier()
        else:
            self.classifier = None

        # Regex for extracting coordinates from text
        self.coord_patterns = [
            # Decimal degrees: 46.930529, 35.417587
            r'(\d{1,3}\.\d{4,})\s*[,\s]\s*(\d{1,3}\.\d{4,})',
            # With N/S/E/W: 46.93°N, 35.42°E
            r'(\d{1,3}\.\d+)°?\s*[NS]\s*[,\s]\s*(\d{1,3}\.\d+)°?\s*[EW]',
        ]

    def extract_from_article(self, article: Article) -> list[dict]:
        """
        Extract location entities from a single article.

        Returns list of dicts with location info.
        """
        text = article.text or ""
        title = article.title or ""

        # Extract relevant entities
        entities = []
        seen = set()  # Deduplicate

        # First, extract geographic context (cities, regions, countries) from the full text
        geo_context = self._extract_geo_context(title + " " + text)

        # PRIORITY 1: Extract facility names from title (more precise)
        title_facilities = self._extract_facilities_from_title(title)
        for facility in title_facilities:
            name_lower = facility["location_name"].lower()
            if name_lower not in seen and len(facility["location_name"]) >= 5:
                seen.add(name_lower)
                # Enrich with geographic context
                facility["city"] = geo_context.get("city")
                facility["region"] = geo_context.get("region")
                facility["country"] = geo_context.get("country")
                entities.append(facility)

        # PRIORITY 2: Process article text with spaCy NER
        # BUT only keep FAC (facilities), not GPE (cities/countries)
        if not text:
            return entities

        doc = self.nlp(text[:100000])  # Limit text length

        # Only extract FAC entities from body (skip GPE/LOC - we want named facilities, not cities/regions)
        body_entity_types = {"FAC"}  # Only facilities from article body

        for ent in doc.ents:
            if ent.label_ not in body_entity_types:
                continue

            # Normalize and dedupe
            name = ent.text.strip()
            name_lower = name.lower()

            if len(name) < 3 or name_lower in seen:
                continue

            # Skip equipment/weapons from blocklist
            if name_lower in EQUIPMENT_BLOCKLIST:
                continue

            # Skip if any blocklist term is contained in the name
            if any(blocked in name_lower for blocked in EQUIPMENT_BLOCKLIST):
                continue

            # Skip purely numeric or alphanumeric codes (e.g., "T-72", "S-300")
            if re.match(r'^[A-Za-z]{1,3}[-/]?\d+', name):
                continue

            seen.add(name_lower)

            # Determine facility type hint from entity label
            if ent.label_ == "FAC":
                facility_type = self._guess_facility_type(name)
            elif ent.label_ == "GPE":
                facility_type = "settlement"  # Could be city, country, etc.
            else:
                facility_type = "other"

            entities.append({
                "location_name": name,
                "entity_type": ent.label_,
                "facility_type": facility_type,
                "country": None,  # NER doesn't give us this directly
                "actor": None,
                "construction_stage": "unknown",
                "summary": None,
            })

        # Also extract coordinates directly from text
        coords = self._extract_coordinates(text)
        for lat, lon in coords:
            coord_name = f"{lat:.4f}, {lon:.4f}"
            if coord_name not in seen:
                seen.add(coord_name)
                entities.append({
                    "location_name": coord_name,
                    "entity_type": "COORD",
                    "facility_type": "coordinates",
                    "city": geo_context.get("city"),
                    "country": geo_context.get("country"),
                    "actor": None,
                    "construction_stage": "unknown",
                    "summary": None,
                    "latitude": lat,
                    "longitude": lon,
                })

        return entities

    def _extract_geo_context(self, text: str) -> dict:
        """Extract city, region, and country context from article text using NER."""
        # Known countries to look for
        countries = {
            "russia", "russian", "ukraine", "ukrainian", "belarus", "belarusian",
            "china", "chinese", "iran", "iranian", "north korea", "syria", "syrian",
            "turkey", "turkish", "poland", "polish", "germany", "german",
        }
        country_map = {
            "russia": "Russia", "russian": "Russia",
            "ukraine": "Ukraine", "ukrainian": "Ukraine",
            "belarus": "Belarus", "belarusian": "Belarus",
            "china": "China", "chinese": "China",
            "iran": "Iran", "iranian": "Iran",
            "north korea": "North Korea",
            "syria": "Syria", "syrian": "Syria",
            "turkey": "Turkey", "turkish": "Turkey",
            "poland": "Poland", "polish": "Poland",
            "germany": "Germany", "german": "Germany",
        }

        # Known Russian cities/regions (common in these articles)
        russian_cities = {
            "moscow", "volgograd", "belgorod", "rostov", "krasnodar", "voronezh",
            "kursk", "bryansk", "smolensk", "pskov", "saratov", "samara",
            "kazan", "nizhny novgorod", "yekaterinburg", "chelyabinsk", "omsk",
            "novosibirsk", "krasnoyarsk", "irkutsk", "vladivostok", "murmansk",
            "arkhangelsk", "st. petersburg", "saint petersburg", "kaliningrad",
            "sevastopol", "simferopol", "astrakhan", "volzhsky", "engels",
            "akhtubinsk", "kapustin yar", "novorossiysk", "tuapse", "anapa",
        }

        # Known Ukrainian cities
        ukrainian_cities = {
            "kyiv", "kiev", "kharkiv", "odesa", "odessa", "dnipro", "zaporizhzhia",
            "lviv", "donetsk", "luhansk", "mariupol", "kherson", "mykolaiv",
            "poltava", "chernihiv", "sumy", "zhytomyr", "rivne", "lutsk",
            "ivano-frankivsk", "ternopil", "khmelnytskyi", "vinnytsia", "cherkasy",
            "kropyvnytskyi", "bakhmut", "kramatorsk", "sloviansk", "severodonetsk",
        }

        text_lower = text.lower()

        # Find country
        found_country = None
        for term, country in country_map.items():
            if term in text_lower:
                found_country = country
                break

        # Find city (and infer country from it if not found)
        found_city = None

        # Check Russian cities first
        for city in russian_cities:
            if city in text_lower:
                found_city = city.title()
                if not found_country:
                    found_country = "Russia"  # Infer country from city
                break

        # Then check Ukrainian cities
        if not found_city:
            for city in ukrainian_cities:
                if city in text_lower:
                    found_city = city.title()
                    if not found_country:
                        found_country = "Ukraine"  # Infer country from city
                    break

        # Also use spaCy to find GPE entities we might have missed
        doc = self.nlp(text[:50000])  # Limit for speed
        for ent in doc.ents:
            if ent.label_ == "GPE":
                ent_lower = ent.text.lower().strip()
                # Check if it's a city we know
                if not found_city:
                    if ent_lower in russian_cities or ent_lower in ukrainian_cities:
                        found_city = ent.text.strip().title()
                # Check if it's a country
                if not found_country and ent_lower in country_map:
                    found_country = country_map[ent_lower]

        return {
            "city": found_city,
            "region": None,  # Could be enhanced later
            "country": found_country,
        }

    def _extract_facilities_from_title(self, title: str) -> list[dict]:
        """Extract specific facility names from article titles."""
        facilities = []

        # More precise patterns - look for proper noun (1-3 words) + facility type
        # Use word boundary and limit to proper nouns only
        # Action verbs to exclude from start of location names
        action_verbs = {'strike', 'attack', 'hit', 'bomb', 'destroy', 'target', 'damage',
                        'blast', 'shell', 'raid', 'burn', 'fire', 'explode'}

        facility_patterns = [
            # Oil/Gas facilities - "Volgograd Oil Refinery", "Lukoil Refinery"
            # Use negative lookbehind to avoid matching verbs before location
            (r'(?<![A-Za-z])([A-Z][a-z]+)\s+Oil\s+Refinery\b', 'refinery'),
            (r'(?<![A-Za-z])([A-Z][a-z]+)\s+Refinery\b', 'refinery'),
            (r'(?<![A-Za-z])([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+Oil\s+Depot\b', 'refinery'),
            # Military bases - "Akhtubinsk airbase", "Engels Air Base"
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Aa]ir\s*[Bb]ase\b', 'airfield'),
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Aa]irfield\b', 'airfield'),
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Mm]ilitary\s+[Bb]ase\b', 'military_base'),
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Nn]aval\s+[Bb]ase\b', 'naval_base'),
            # Power/Industrial
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Pp]ower\s+[Pp]lant\b', 'power_plant'),
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Nn]uclear\s+[Pp]lant\b', 'nuclear_facility'),
            # Missile/Launch sites - "Kapustin Yar", "Oreshnik launch site"
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Ll]aunch\s+[Ss]ite\b', 'missile_site'),
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Mm]issile\s+[Ss]ite\b', 'missile_site'),
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Tt]est\s+[Rr]ange\b', 'missile_site'),
            # Airport
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Ii]nternational\s+[Aa]irport\b', 'airport'),
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Aa]irport\b', 'airport'),
            # Shipyard/Port
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Ss]hipyard\b', 'shipyard'),
            (r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+[Ss]ea\s*[Pp]ort\b', 'port'),
        ]

        for pattern, fac_type in facility_patterns:
            matches = re.finditer(pattern, title)
            for match in matches:
                location = match.group(1).strip()
                full_match = match.group(0).strip()

                # Skip if location is a generic word or action verb, not a proper noun
                skip_words = {'the', 'a', 'an', 'russian', 'ukrainian', 'russia', 'ukraine',
                              'single', 'first', 'new', 'secret', 'remote', 'main', 'key',
                              'military', 'nuclear', 'drone', 'missile',
                              'ballistic', 'cruise', 'hypersonic', 'major', 'critical'}

                # Skip if location name itself is/contains an action verb
                location_words = location.lower().split()
                if any(word in action_verbs for word in location_words):
                    continue

                if location.lower() in skip_words:
                    continue

                # Must be at least 4 chars
                if len(location) < 4:
                    continue

                facilities.append({
                    "location_name": full_match,
                    "entity_type": "FACILITY",
                    "facility_type": fac_type,
                    "country": None,
                    "actor": None,
                    "construction_stage": "unknown",
                    "summary": None,
                })

        return facilities

    def _extract_coordinates(self, text: str) -> list[tuple[float, float]]:
        """Extract coordinate pairs from text."""
        coords = []

        for pattern in self.coord_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                try:
                    lat = float(match[0])
                    lon = float(match[1])
                    # Basic validation - reasonable lat/lon ranges
                    if -90 <= lat <= 90 and -180 <= lon <= 180:
                        coords.append((lat, lon))
                except (ValueError, IndexError):
                    continue

        return coords

    def _guess_facility_type(self, name: str) -> str:
        """Guess facility type from name patterns."""
        name_lower = name.lower()

        if any(x in name_lower for x in ["airbase", "airfield", "air base", "air force base", "afb"]):
            return "airfield"
        elif any(x in name_lower for x in ["naval", "navy", "port", "harbor", "harbour"]):
            return "naval_base"
        elif any(x in name_lower for x in ["refinery", "oil", "gas", "petroleum"]):
            return "refinery"
        elif any(x in name_lower for x in ["nuclear", "reactor", "atomic"]):
            return "nuclear_facility"
        elif any(x in name_lower for x in ["missile", "rocket", "launch"]):
            return "missile_site"
        elif any(x in name_lower for x in ["factory", "plant", "manufacturing"]):
            return "factory"
        elif any(x in name_lower for x in ["airport", "international airport"]):
            return "airport"
        elif any(x in name_lower for x in ["base", "military", "army", "barracks"]):
            return "military_base"
        elif any(x in name_lower for x in ["prison", "jail", "detention"]):
            return "prison"
        elif any(x in name_lower for x in ["hospital", "medical"]):
            return "hospital"
        elif any(x in name_lower for x in ["power", "energy", "electric", "substation"]):
            return "power_plant"
        else:
            return "facility"

    def extract_from_articles(
        self,
        articles: list[Article],
        verbose: bool = True,
    ) -> Iterator[ExtractedSite]:
        """Extract locations from multiple articles."""
        all_entities = []

        # Step 1: Extract entities with NER
        if verbose:
            print(f"\n>>> Step 1: Extracting entities with spaCy NER")

        for i, article in enumerate(articles):
            if verbose and (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(articles)} articles...")

            entities = self.extract_from_article(article)

            for ent in entities:
                all_entities.append({
                    "article": article,
                    "entity": ent,
                })

        if verbose:
            print(f"  Extracted {len(all_entities)} raw entities from {len(articles)} articles")

        # Step 2: Filter with sentence transformers
        if self.use_precision_filter and self.classifier:
            if verbose:
                print(f"\n>>> Step 2: Filtering with sentence transformers")

            location_names = [e["entity"]["location_name"] for e in all_entities]
            results = self.classifier.classify_batch(location_names)

            # Filter to high precision only (but always keep coordinates)
            filtered_entities = []
            for ent_data, result in zip(all_entities, results):
                # Always keep coordinates - they're already precise
                if ent_data["entity"].get("entity_type") == "COORD":
                    filtered_entities.append(ent_data)
                elif result["is_high_precision"]:
                    filtered_entities.append(ent_data)

            if verbose:
                print(f"  High precision: {len(filtered_entities)}")
                print(f"  Filtered out: {len(all_entities) - len(filtered_entities)}")

            all_entities = filtered_entities

        # Step 3: Yield ExtractedSite objects
        if verbose:
            print(f"\n>>> Step 3: Creating {len(all_entities)} ExtractedSite objects")

        for ent_data in all_entities:
            article = ent_data["article"]
            ent = ent_data["entity"]

            yield ExtractedSite(
                source_url=article.url,
                source_name=article.source_name,
                title=article.title,
                published_date=article.published_date,
                location_name=ent["location_name"],
                latitude=ent.get("latitude"),  # Use coords if extracted from text
                longitude=ent.get("longitude"),
                city=ent.get("city"),  # City context for geocoding
                country=ent.get("country"),
                facility_type=ent["facility_type"],
                actor=ent.get("actor"),
                construction_stage=ent.get("construction_stage", "unknown"),
                raw_text=ent.get("summary"),
            )
