"""
Construction-focused extractor.

Extracts locations that are THE SUBJECT OF construction/expansion activity.
Not just any location mentioned in an article about construction.

Uses spaCy dependency parsing to find:
- "New base being BUILT in [LOCATION]"
- "Russia EXPANDING airfield at [LOCATION]"
- "CONSTRUCTION of facility near [LOCATION]"
"""

import re
import spacy
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator

from site_watch.scrapers.base import Article, ExtractedSite


# Construction verbs and their lemmas
CONSTRUCTION_VERBS = {
    "build", "construct", "expand", "develop", "erect", "establish",
    "install", "deploy", "upgrade", "modernize", "fortify", "reinforce",
    "create", "set up", "put up", "assemble", "extend", "enlarge",
    "renovate", "rebuild", "restore", "convert", "transform", "repurpose",
    "commission", "inaugurate", "open", "launch", "activate", "operationalize",
}

# Construction nouns (when used as subject)
CONSTRUCTION_NOUNS = {
    "construction", "expansion", "development", "installation", "deployment",
    "building", "upgrade", "modernization", "fortification", "extension",
    "renovation", "rebuild", "restoration", "conversion", "transformation",
    "groundbreaking", "inauguration", "commissioning", "activation",
    "buildout", "build-out", "buildup", "build-up",
}

# Indicators that something is being built (passive/progressive)
CONSTRUCTION_INDICATORS = {
    # Active construction
    "under construction", "being built", "being constructed", "being developed",
    "being expanded", "under development", "in development", "being installed",
    "being deployed", "under expansion", "newly built", "newly constructed",
    "recently built", "recently constructed", "planned construction",
    "construction of", "expansion of", "development of", "building of",
    # Groundbreaking / start of construction
    "broke ground", "groundbreaking", "ground-breaking", "laying foundation",
    "work has begun", "work began", "work started", "construction began",
    "construction started", "construction has begun", "site preparation",
    # Planning / announced
    "plans to build", "will build", "to be built", "to be constructed",
    "announced construction", "announced expansion", "facility announced",
    "plant announced", "base announced", "new facility", "new plant", "new base",
    "opening new", "establish new", "establishing new", "setting up new",
    # Completion
    "nearing completion", "nearly complete", "almost finished", "set to open",
    "scheduled to open", "will open", "expected to open", "due to open",
    # Satellite imagery specific
    "satellite image", "satellite imagery", "imagery shows", "imagery reveals",
    "visible in satellite", "seen in satellite", "construction visible",
    "expansion visible", "new structures", "new buildings",
}

# Facility types we care about
FACILITY_KEYWORDS = {
    "base", "airbase", "air base", "airfield", "runway", "hangar",
    "facility", "installation", "complex", "compound", "site",
    "radar", "missile", "launch", "bunker", "fortification", "trench",
    "port", "naval", "shipyard", "dock", "pier", "harbor", "harbour",
    "factory", "plant", "refinery", "depot", "warehouse", "storage",
    "headquarters", "command", "barracks", "camp", "outpost", "garrison",
    "nuclear", "reactor", "power station", "substation", "enrichment",
    "airport", "terminal", "infrastructure", "hub",
    # Additional military/defense
    "arsenal", "armory", "ammunition", "munitions", "weapons",
    "training", "range", "testing", "test site", "proving ground",
    "satellite", "space", "cosmodrome", "launchpad", "launch pad",
    "drone", "uav", "unmanned", "autonomous",
    # Industrial
    "assembly", "manufacturing", "production", "processing",
    "research", "laboratory", "lab", "center", "centre",
    # Defensive
    "fortified", "defensive", "defense line", "dragon teeth", "anti-tank",
    "checkpoint", "observation", "surveillance", "monitoring",
}

# NEGATIVE keywords - these indicate destruction/attacks/analysis, NOT physical construction
NEGATIVE_KEYWORDS = {
    # Attack/destruction verbs
    "attack", "attacked", "strike", "struck", "hit", "bomb", "bombed",
    "destroy", "destroyed", "destroys", "damage", "damaged", "demolish", "demolished",
    "blast", "blasted", "shell", "shelled", "target", "targeted",
    "intercept", "intercepted", "shoot", "shot", "down", "downed",
    # Destruction nouns
    "explosion", "debris", "rubble", "crater", "ruins", "wreckage",
    "casualty", "casualties", "victim", "victims", "death", "deaths",
    "fire", "blaze", "inferno", "burning",
    # Combat/conflict (active fighting, not construction)
    "battle", "fighting", "combat", "assault", "raid",
    "invasion", "retreat", "troops advance", "soldiers",
    # Impact/damage assessment
    "impact", "impacts", "fell", "collapse", "collapsed",
    "assessment", "toll", "aftermath",
    # Analysis/investigation context (not physical construction)
    "chains of command", "reconstruction of the chains",
    # Events/conferences (not construction sites)
    "world defense show", "defense show 2026", "exhibition",
}


# Blocklist - things that look like locations but aren't
LOCATION_BLOCKLIST = {
    # Publications/media
    "atlantic", "the atlantic", "reuters", "bbc", "cnn", "meduza", "militarnyi",
    # Companies
    "destinus", "kawasaki", "lockheed", "boeing", "rheinmetall", "frankenburg",
    "ubm", "raytheon", "northrop", "grumman", "bae",
    # Weapons/equipment names
    "deep strike", "sunray", "oreshnik", "insignia", "patriot", "himars",
    "shahed", "geran", "lancet", "kinzhal", "kalibr", "iskander",
    # Countries (too broad for satellite monitoring)
    "japan", "turkey", "taiwan", "europe", "italy", "germany", "united kingdom",
    "the united kingdom", "saudi arabia", "united states", "the united states",
    "russia", "ukraine", "ukrainian", "belarus", "the russian federation",
    "china", "iran", "france", "poland", "nato", "romania", "sweden", "finland",
    # Major world cities (too broad for satellite monitoring)
    "london", "paris", "washington", "new york", "tokyo", "beijing",
    "moscow", "st. petersburg", "kyiv", "minsk", "riyadh", "dubai",
    "yekaterinburg", "ekaterinburg", "tehran", "baghdad", "kabul",
    "melitopol", "zaporizhzhia", "kharkiv", "odesa", "dnipro", "mariupol",
    "donetsk", "luhansk", "kherson", "sevastopol", "simferopol",
    # Misc noise
    "nc", "united kingdom intends", "background", "us",
    # Tech companies (not locations)
    "ai", "openai", "google", "microsoft", "amazon", "meta",
    # Partial/possessive country references
    "south korea", "south korea's", "north korea", "north korea's",
    "north", "south", "norway", "pyongyang",  # Focus on Russia/Ukraine/Europe for now
    # Weapons (not locations)
    "icbms", "icbm", "slbm", "mirv",
}


@dataclass
class ConstructionSite:
    """A location where construction/expansion is happening."""
    location_name: str
    construction_type: str  # "new", "expansion", "upgrade", etc.
    facility_type: str | None
    context_sentence: str
    confidence: float  # 0-1
    source_url: str
    source_title: str


class ConstructionExtractor:
    """Extract locations where construction/expansion is actively happening."""

    def __init__(self, model: str = "en_core_web_sm"):
        print(f"  Loading spaCy model: {model}")
        self.nlp = spacy.load(model)

        # Coordinate patterns
        self.coord_pattern = re.compile(r'(\d{1,3}\.\d{4,})\s*[,\s]\s*(\d{1,3}\.\d{4,})')

    def _has_construction_indicator(self, text: str) -> bool:
        """Check if text contains construction indicators."""
        text_lower = text.lower()
        return any(ind in text_lower for ind in CONSTRUCTION_INDICATORS)

    def _get_construction_type(self, text: str) -> str:
        """Determine the type of construction activity."""
        text_lower = text.lower()

        if any(w in text_lower for w in ["new", "newly", "establish", "create"]):
            return "new_construction"
        elif any(w in text_lower for w in ["expand", "extension", "enlarge", "extend"]):
            return "expansion"
        elif any(w in text_lower for w in ["upgrade", "modernize", "improve", "renovate"]):
            return "upgrade"
        elif any(w in text_lower for w in ["fortif", "reinforce", "strengthen"]):
            return "fortification"
        elif any(w in text_lower for w in ["deploy", "install"]):
            return "deployment"
        else:
            return "construction"

    def _get_facility_type(self, text: str) -> str | None:
        """Extract facility type from text."""
        text_lower = text.lower()

        for facility in FACILITY_KEYWORDS:
            if facility in text_lower:
                return facility
        return None

    def _extract_construction_sentences(self, text: str) -> list[str]:
        """Extract sentences that mention construction activity (not destruction)."""
        doc = self.nlp(text)
        construction_sentences = []

        for sent in doc.sents:
            sent_text = sent.text.strip()
            sent_lower = sent_text.lower()

            # FIRST: Skip if sentence contains negative keywords (attacks, destruction)
            has_negative = any(neg in sent_lower for neg in NEGATIVE_KEYWORDS)
            if has_negative:
                continue

            # Check for construction indicators
            has_indicator = any(ind in sent_lower for ind in CONSTRUCTION_INDICATORS)

            # Check for construction verbs
            has_verb = any(token.lemma_.lower() in CONSTRUCTION_VERBS
                          for token in sent if token.pos_ == "VERB")

            # Check for construction nouns
            has_noun = any(noun in sent_lower for noun in CONSTRUCTION_NOUNS)

            if has_indicator or has_verb or has_noun:
                construction_sentences.append(sent_text)

        return construction_sentences

    def _normalize_text(self, text: str) -> str:
        """Normalize text by replacing Unicode apostrophes with ASCII."""
        # Replace various Unicode apostrophes/quotes with ASCII
        # U+2019 = RIGHT SINGLE QUOTATION MARK (')
        # U+2018 = LEFT SINGLE QUOTATION MARK (')
        # U+0060 = GRAVE ACCENT (`)
        return text.replace("\u2019", "'").replace("\u2018", "'").replace("\u0060", "'")

    def _extract_locations_from_sentence(self, sentence: str) -> list[dict]:
        """Extract locations from a construction sentence using dependency parsing."""
        doc = self.nlp(sentence)
        locations = []

        for ent in doc.ents:
            if ent.label_ in {"GPE", "LOC", "FAC"}:
                # Skip blocklisted terms (normalize apostrophes for comparison)
                normalized_name = self._normalize_text(ent.text.lower())
                if normalized_name in LOCATION_BLOCKLIST:
                    continue

                # Get the dependency relationship
                # We want locations that are objects of construction verbs
                # or are in prepositional phrases (in, at, near) after construction words

                root_token = ent.root

                # Check if this location is meaningful in context
                # Look at surrounding tokens for prepositions and verbs
                confidence = 0.5  # Base confidence

                # Higher confidence if preceded by location prepositions
                prev_tokens = [t.text.lower() for t in doc if t.i < ent.start][-3:]
                if any(p in prev_tokens for p in ["in", "at", "near", "outside", "around"]):
                    confidence += 0.3

                # Higher confidence if sentence has facility keywords
                if self._get_facility_type(sentence):
                    confidence += 0.2

                # MUCH higher confidence for specific location indicators
                if any(w in sentence.lower() for w in ["satellite image", "imagery shows", "located in", "located at", "located near"]):
                    confidence += 0.3

                locations.append({
                    "name": ent.text,
                    "label": ent.label_,
                    "confidence": min(confidence, 1.0),
                })

        # Also check for coordinates in the sentence
        coord_match = self.coord_pattern.search(sentence)
        if coord_match:
            lat, lon = float(coord_match.group(1)), float(coord_match.group(2))
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                locations.append({
                    "name": f"{lat:.4f}, {lon:.4f}",
                    "label": "COORD",
                    "confidence": 0.95,  # Coordinates are high confidence
                    "latitude": lat,
                    "longitude": lon,
                })

        return locations

    def extract_from_article(self, article: Article) -> list[ConstructionSite]:
        """Extract construction sites from a single article."""
        text = article.text or ""
        title = article.title or ""
        full_text = title + ". " + text

        # First, check if article mentions construction at all
        if not self._has_construction_indicator(full_text):
            # Also check for construction verbs in title
            title_lower = title.lower()
            if not any(v in title_lower for v in CONSTRUCTION_VERBS):
                if not any(n in title_lower for n in CONSTRUCTION_NOUNS):
                    return []

        sites = []
        seen_locations = set()

        # Extract construction-related sentences
        construction_sentences = self._extract_construction_sentences(full_text)

        # Also check the title (but filter negative keywords)
        title_lower = title.lower()
        has_negative_in_title = any(neg in title_lower for neg in NEGATIVE_KEYWORDS)
        if title not in construction_sentences and not has_negative_in_title:
            construction_sentences.insert(0, title)

        for sentence in construction_sentences:
            locations = self._extract_locations_from_sentence(sentence)
            construction_type = self._get_construction_type(sentence)
            facility_type = self._get_facility_type(sentence)

            for loc in locations:
                loc_key = loc["name"].lower()

                # Skip if already seen
                if loc_key in seen_locations:
                    continue
                seen_locations.add(loc_key)

                # Skip low confidence
                if loc["confidence"] < 0.4:
                    continue

                sites.append(ConstructionSite(
                    location_name=loc["name"],
                    construction_type=construction_type,
                    facility_type=facility_type,
                    context_sentence=sentence[:300],
                    confidence=loc["confidence"],
                    source_url=article.url,
                    source_title=title,
                ))

        return sites

    def extract_from_articles(
        self,
        articles: list[Article],
        min_confidence: float = 0.5,
        verbose: bool = True,
    ) -> Iterator[ExtractedSite]:
        """Extract construction sites from multiple articles."""
        all_sites = []
        articles_with_construction = 0

        if verbose:
            print(f"\n>>> Scanning {len(articles)} articles for construction activity")

        for i, article in enumerate(articles):
            if verbose and (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(articles)} articles...")

            sites = self.extract_from_article(article)

            if sites:
                articles_with_construction += 1
                all_sites.extend(sites)

        # Filter by confidence
        filtered_sites = [s for s in all_sites if s.confidence >= min_confidence]

        if verbose:
            print(f"  Articles with construction mentions: {articles_with_construction}")
            print(f"  Total construction sites found: {len(all_sites)}")
            print(f"  After confidence filter (>={min_confidence}): {len(filtered_sites)}")

            # Count by construction type
            type_counts = {}
            for s in filtered_sites:
                type_counts[s.construction_type] = type_counts.get(s.construction_type, 0) + 1
            print(f"  By type: {type_counts}")

        # Deduplicate by location name
        seen = set()
        for site in filtered_sites:
            loc_key = site.location_name.lower()
            if loc_key in seen:
                continue
            seen.add(loc_key)

            # Convert to ExtractedSite
            # Precision: 5=coords, 4=named facility/village, 3=town, 2=city, 1=region
            has_coords = getattr(site, 'latitude', None) is not None
            precision = 5 if has_coords else 4  # Construction sites are specific by design

            yield ExtractedSite(
                source_url=site.source_url,
                source_name="construction_extractor",
                title=site.source_title,
                published_date=None,
                location_name=site.location_name,
                latitude=getattr(site, 'latitude', None),
                longitude=getattr(site, 'longitude', None),
                country=None,  # Will be inferred during geocoding
                facility_type=site.facility_type or site.construction_type,
                actor=None,
                construction_stage=site.construction_type,
                raw_text=site.context_sentence,
                precision=precision,
                precision_reason="construction_extractor: specific facility/location",
            )
