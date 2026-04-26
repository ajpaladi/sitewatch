"""
Precision classifier using sentence transformers + rule-based filters.
Classifies location names as high or low precision based on semantic similarity
and vague qualifier detection.

High precision = specific, geocodable facility names (e.g. "Dyess Air Force Base, Abilene, Texas")
Low precision = vague, generic, or ambiguous locations (e.g. "Near Gaza", "military bases in Turkey")
"""

import re

import numpy as np
from sentence_transformers import SentenceTransformer

# High precision examples - specific named facilities with geocodable addresses
HIGH_PRECISION_EXAMPLES = [
    "Dzyomgi airbase",
    "Incirlik Air Base",
    "Volgograd Oil Refinery",
    "Krichev-6 airfield",
    "Kapustin Yar test range",
    "Hmeimim airbase",
    "Novorossiysk naval base",
    "Sevastopol shipyard",
    "Savasleyka airfield",
    "Akhtubinsk airbase",
    "Gagarin Aircraft Plant",
    "Plant No. 9 in Yekaterinburg",
    "Babruysk prison",
    "Pyongyang International Airport",
    "Hill Air Force Base",
    "Novokuybyshevsk refinery",
    "Tiyas airbase",
    "Andøya Space Center",
    "Belbek airfield",
    "Engels-2 airbase",
    "Mozdok airbase",
    "Olenya airbase",
    "Shaykovka airbase",
    "Dyess Air Force Base, Abilene, Texas, USA",
    "Kadena Air Base, Okinawa, Japan",
    "Burnham Military Camp, Christchurch, New Zealand",
    "Natanz Nuclear Facility, Isfahan, Iran",
    "Bandar Abbas Naval Base, Iran",
    "Tartus Naval Facility, Syria",
    "Ream Naval Base, Cambodia",
    "Zaporizhzhia Nuclear Power Plant, Ukraine",
    "Chabahar Port, Iran",
    "Hambantota Port, Sri Lanka",
    "Djibouti Naval Base, Djibouti",
    "Port of Piraeus, Greece",
    "Zawia Airport, Zawiya, Libya",
    "Donetsk Airport, Donetsk, Ukraine",
    # Non-military specific places — civilian airports, government, universities,
    # ports, hospitals, cultural landmarks. Construction pipelines must monitor
    # these too; previously they scored too low against military-heavy examples.
    "White House, Washington, District of Columbia, United States",
    "Heathrow Airport, London, England, United Kingdom",
    "O'Hare International Airport, Chicago, Illinois, United States",
    "Nashville International Airport, Nashville, Tennessee, United States",
    "Vijayawada Airport, Vijayawada, Andhra Pradesh, India",
    "Port of Rotterdam, Rotterdam, South Holland, Netherlands",
    "Port of Hedland, Port Hedland, Western Australia, Australia",
    "Stanford University, Stanford, California, United States",
    "Harvard University, Cambridge, Massachusetts, United States",
    "Louvre Museum, Paris, Île-de-France, France",
    "Wembley Stadium, London, England, United Kingdom",
    "Kennedy Space Center, Merritt Island, Florida, United States",
    "Mount Sinai Hospital, New York, New York, United States",
    "Apple Park, Cupertino, California, United States",
    "Cox's Bazar Airport, Cox's Bazar, Chittagong Division, Bangladesh",
    "Navi Mumbai International Airport, Navi Mumbai, Maharashtra, India",
    "Vung Ang II thermal power plant, Ha Tinh, Ha Tinh Province, Vietnam",
    "Tata-Airbus Assembly Line, Karnataka, India",
    "Korea Aerospace Industries facility, Sacheon, South Gyeongsang Province, South Korea",
    "Redstone Arsenal, Huntsville, Alabama, United States",
    "Fort Knox, Radcliff, Kentucky, United States",
    "Yuma Proving Ground, Yuma, Arizona, United States",
    "Wright-Patterson Air Force Base, Dayton, Ohio, United States",
    "Minot Air Force Base, Minot, North Dakota, United States",
    "Naval Base Kitsap, Bremerton, Washington, United States",
    "Canadian Forces Base 5 Wing Goose Bay, Goose Bay, Newfoundland and Labrador, Canada",
    "Pulkovo Airport, Saint Petersburg, Leningrad Oblast, Russia",
    "Futenma Air Station, Ginowan, Okinawa Prefecture, Japan",
    "Tuapse refinery, Tuapse, Krasnodar Krai, Russia",
    "Chernobyl Nuclear Power Plant, Pripyat, Kiev Oblast, Ukraine",
]

# Low precision examples - vague, generic, or category-level descriptions
LOW_PRECISION_EXAMPLES = [
    "military bases",
    "oil refineries",
    "Russian facilities",
    "infrastructure",
    "pipelines",
    "military infrastructure",
    "energy facilities",
    "Russian bases",
    "airbases",
    "naval bases",
    "military equipment",
    "oil tankers",
    "Maritime infrastructure",
    "Russian energy facilities",
    "Royal Air Force of Great Britain",
    "Russian Navy",
    "Ukrainian military",
    "Russian forces",
    "military targets",
    "strategic facilities",
    "critical infrastructure",
    "defense facilities",
    "weapons systems",
    "air defense systems",
    "missile systems",
    "radar installations",
    "command centers",
    "logistics hubs",
    "supply depots",
    "training grounds",
    "Ukraine",
    "Russia",
    "Donetsk region",
    "Zaporizhzhia region",
    "Kharkiv region",
    "eastern Ukraine",
    "southern Russia",
    "northern Norway",
    "the border",
    "front lines",
    "occupied territories",
    # Vague "near" / directional patterns
    "Near Gaza, Gaza Strip, Palestine",
    "close to the Finnish border",
    "around Kharkiv",
    "northern Syria region",
    "offshore Taiwan",
    "Israel-Gaza border, Israel",
    "near the coast of Yemen",
    "the outskirts of Donetsk",
    "between Kherson and Zaporizhzhia",
    "vicinity of Mariupol",
    "surrounding areas of Bakhmut",
    "along the frontline",
    # Generic plural / category patterns
    "Nuclear power plants in Turkey",
    "Chinese military bases",
    "Russian oil facilities",
    "Iranian nuclear sites",
    "military installations across Syria",
    "ports in the South China Sea",
    "bases throughout the region",
    # Generic facility + country-only patterns (missing city context)
    "Shipyard, Canada",
    "Shipyard, China",
    "Shipyard, India",
    "Port, Iran",
    "Port, Russia",
    "Base, China",
    "Base, Russia",
    "Air Base, Pakistan",
    "Air Base, India",
    "Airbase, Russia",
    "Facility, North Korea",
    "Facility, Iran",
    "Facility, China",
    "Military base, Syria",
    "Military facility, Russia",
    "Naval base, China",
    "Naval facility, Iran",
    "Missile site, Russia",
    "Missile base, North Korea",
    "Nuclear facility, Iran",
    "Nuclear site, North Korea",
    "Uranium enrichment facility, North Korea",
    "Iranian ports, Iran",
    "Chinese bases, China",
    "Russian facilities, Russia",
    "Military site, Russia",
    "Radar installation, China",
    "Training ground, Russia",
    "Building, Russia",
    "Building, Poland",
    "Installation, Iran",
]

# Rule-based vague qualifiers - if location name contains these, it's likely imprecise
VAGUE_QUALIFIERS = re.compile(
    r"\b("
    r"near|around|close to|border|region|area|vicinity|outskirts|"
    r"surrounding|between|along|throughout|across|"
    r"northern|southern|eastern|western|central|"
    r"coast of|offshore|implied|undisclosed|unspecified|unknown|"
    r"somewhere|various|multiple|several|"
    r"plants in|bases in|facilities in|installations in|sites in|ports in"
    r")\b",
    re.IGNORECASE,
)

# Names that start with these are almost always vague
VAGUE_PREFIXES = re.compile(
    r"^(near |close to |around |between |along |offshore |vicinity of )",
    re.IGNORECASE,
)

# Generic facility nouns — when a location_name starts with one of these and
# is only followed by a country/region (no city context), it's too vague to
# geocode reliably. Catches: "Shipyard, Canada" / "Air Base, Pakistan" /
# "Iranian ports, Iran" / "Uranium enrichment facility, North Korea".
#
# Does NOT match: "Freire Shipyard, Vigo, Galicia, Spain" (leading proper noun)
# or "Chabahar Port, Iran" (leading proper noun).
GENERIC_FACILITY_ONLY = re.compile(
    r"^\s*(?:(?:the|an?|new|old)\s+)?"                     # optional article/qualifier
    r"(?:"
    r"\w+\s+ports?|\w+\s+bases?|\w+\s+facilities|"          # "Iranian ports", "Chinese bases"
    r"shipyard|port|base|airbase|air\s+base|facility|"
    r"installation|plant|factory|depot|warehouse|"
    r"airport|airfield|runway|hangar|terminal|"
    r"naval\s+base|naval\s+facility|military\s+base|military\s+facility|"
    r"missile\s+site|missile\s+base|nuclear\s+facility|nuclear\s+site|"
    r"uranium\s+enrichment\s+facility|uranium\s+facility|"
    r"radar\s+installation|radar\s+site|"
    r"command\s+center|logistics\s+hub|supply\s+depot|training\s+ground|"
    r"research\s+facility|refinery|enrichment\s+facility"
    r")s?\s*,\s*[^,]+$",  # generic noun (optionally plural), then comma, then SINGLE trailing segment (country-only)
    re.IGNORECASE,
)


def _has_vague_qualifier(name: str) -> str | None:
    """Check if location name contains vague qualifiers.

    Returns:
        The matched qualifier, or None if no match.
    """
    if not name:
        return None

    # Check prefixes first (strongest signal)
    prefix_match = VAGUE_PREFIXES.search(name)
    if prefix_match:
        return f"starts with '{prefix_match.group().strip()}'"

    # Check for "X in Y" pattern where X is a plural/generic noun
    qualifier_match = VAGUE_QUALIFIERS.search(name)
    if qualifier_match:
        return f"contains '{qualifier_match.group()}'"

    # Generic facility + country-only — e.g. "Shipyard, Canada"
    if GENERIC_FACILITY_ONLY.match(name):
        return "generic facility noun + country only (no city/region context)"

    return None


class PrecisionClassifier:
    """Classify location precision using sentence transformer embeddings + rules."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the classifier.

        Args:
            model_name: Sentence transformer model to use.
                       "all-MiniLM-L6-v2" is fast and good for short texts.
        """
        print(f"  Loading sentence transformer model: {model_name}")
        self.model = SentenceTransformer(model_name)

        # Pre-compute embeddings for examples
        print("  Computing reference embeddings...")
        self.high_precision_embeddings = self.model.encode(
            HIGH_PRECISION_EXAMPLES,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        self.low_precision_embeddings = self.model.encode(
            LOW_PRECISION_EXAMPLES,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        print(
            f"  Ready ({len(HIGH_PRECISION_EXAMPLES)} high, "
            f"{len(LOW_PRECISION_EXAMPLES)} low examples)"
        )

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def _avg_similarity(
        self, embedding: np.ndarray, reference_embeddings: np.ndarray
    ) -> float:
        """Compute average similarity to a set of reference embeddings."""
        similarities = [
            self._cosine_similarity(embedding, ref) for ref in reference_embeddings
        ]
        return np.mean(similarities)

    def _max_similarity(
        self, embedding: np.ndarray, reference_embeddings: np.ndarray
    ) -> float:
        """Compute max similarity to a set of reference embeddings."""
        similarities = [
            self._cosine_similarity(embedding, ref) for ref in reference_embeddings
        ]
        return np.max(similarities)

    def classify(self, location_name: str) -> dict:
        """
        Classify a location name's precision.

        Uses rule-based vague qualifier detection first (fast, catches obvious cases),
        then falls back to embedding similarity for ambiguous cases.

        Returns:
            dict with:
                - is_high_precision: bool
                - confidence: float (0-1)
                - high_similarity: float (similarity to high precision examples)
                - low_similarity: float (similarity to low precision examples)
                - reason: str
        """
        if not location_name or len(location_name.strip()) < 3:
            return {
                "is_high_precision": False,
                "confidence": 1.0,
                "high_similarity": 0.0,
                "low_similarity": 1.0,
                "reason": "Too short or empty",
            }

        # Rule-based check first (fast path)
        vague_match = _has_vague_qualifier(location_name)
        if vague_match:
            return {
                "is_high_precision": False,
                "confidence": 0.9,
                "high_similarity": 0.0,
                "low_similarity": 0.0,
                "reason": f"Vague qualifier: {vague_match}",
            }

        # Encode the location name
        embedding = self.model.encode(location_name, convert_to_numpy=True)

        # Compare to high and low precision examples
        high_sim = self._max_similarity(embedding, self.high_precision_embeddings)
        low_sim = self._max_similarity(embedding, self.low_precision_embeddings)

        # Decision: high precision if more similar to high examples than low
        # With a margin to favor precision (we'd rather miss some than include garbage)
        margin = 0.05  # Require high_sim to be notably higher
        is_high_precision = high_sim > (low_sim + margin)

        # Confidence based on the gap
        gap = abs(high_sim - low_sim)
        confidence = min(gap * 2, 1.0)  # Scale gap to 0-1

        return {
            "is_high_precision": is_high_precision,
            "confidence": round(confidence, 3),
            "high_similarity": round(high_sim, 3),
            "low_similarity": round(low_sim, 3),
            "reason": "Similar to specific facilities"
            if is_high_precision
            else "Similar to vague/generic terms",
        }

    def classify_batch(self, location_names: list[str]) -> list[dict]:
        """Classify multiple location names efficiently."""
        results = []

        # First pass: rule-based filtering (no model needed)
        needs_embedding = []
        needs_embedding_indices = []

        for i, name in enumerate(location_names):
            if not name or len(name.strip()) < 3:
                results.append(
                    {
                        "location_name": name,
                        "is_high_precision": False,
                        "confidence": 1.0,
                        "high_similarity": 0.0,
                        "low_similarity": 1.0,
                        "reason": "Too short or empty",
                    }
                )
            else:
                vague_match = _has_vague_qualifier(name)
                if vague_match:
                    results.append(
                        {
                            "location_name": name,
                            "is_high_precision": False,
                            "confidence": 0.9,
                            "high_similarity": 0.0,
                            "low_similarity": 0.0,
                            "reason": f"Vague qualifier: {vague_match}",
                        }
                    )
                else:
                    # Needs embedding-based classification
                    results.append(None)  # placeholder
                    needs_embedding.append(name)
                    needs_embedding_indices.append(i)

        # Second pass: embedding-based classification for remaining
        if needs_embedding:
            embeddings = self.model.encode(
                needs_embedding, convert_to_numpy=True, show_progress_bar=False
            )

            for idx, (name, embedding) in enumerate(
                zip(needs_embedding, embeddings)
            ):
                high_sim = self._max_similarity(
                    embedding, self.high_precision_embeddings
                )
                low_sim = self._max_similarity(
                    embedding, self.low_precision_embeddings
                )

                margin = 0.05
                is_high_precision = high_sim > (low_sim + margin)
                gap = abs(high_sim - low_sim)
                confidence = min(gap * 2, 1.0)

                results[needs_embedding_indices[idx]] = {
                    "location_name": name,
                    "is_high_precision": is_high_precision,
                    "confidence": round(confidence, 3),
                    "high_similarity": round(high_sim, 3),
                    "low_similarity": round(low_sim, 3),
                    "reason": "Similar to specific facilities"
                    if is_high_precision
                    else "Similar to vague/generic terms",
                }

        return results


def filter_high_precision(sites: list, verbose: bool = True) -> list:
    """
    Filter a list of ExtractedSite objects to only high-precision locations.

    Args:
        sites: List of ExtractedSite objects
        verbose: Print progress

    Returns:
        Filtered list of high-precision sites
    """
    if verbose:
        print(
            f"\n>>> Filtering {len(sites)} sites by precision "
            f"(rules + sentence transformers)"
        )

    # Pass 1: Structural fast-paths that bypass the embedding model entirely.
    # The embedding was calibrated on military-heavy examples and under-scores
    # civilian / government / research / university sites. These rules keep
    # high-confidence sites from being nuked by a miscalibrated model:
    #   (a) Site already has exact coords (LLM wouldn't extract lat/lon for vague places).
    #   (b) Name has >=2 commas (structural address = Facility, City, Region, Country).
    # The rule-based filter below still catches obviously vague names (the
    # "Shipyard, Canada" / "near Gaza" class) regardless of these bypasses.
    sites_to_classify: list = []
    bypassed_coords = 0
    bypassed_structure = 0
    rule_dropped_pre = 0

    pre_filtered: list[tuple[int, object]] = []  # (original_idx, site) for bypasses

    for i, site in enumerate(sites):
        name = site.location_name or ""

        # Hard-stop on unambiguously vague patterns even if structural (catches
        # "near Gaza, Gaza Strip, Palestine" which has commas but is still vague)
        vague_match = _has_vague_qualifier(name)
        if vague_match:
            rule_dropped_pre += 1
            continue

        has_coords = bool(site.latitude and site.longitude)
        comma_count = name.count(",")

        if has_coords:
            bypassed_coords += 1
            pre_filtered.append((i, site))
        elif comma_count >= 2:
            bypassed_structure += 1
            pre_filtered.append((i, site))
        else:
            # Needs embedding classification
            sites_to_classify.append((i, site))

    if verbose:
        print(f"  Bypassed embedding (has coords):     {bypassed_coords}")
        print(f"  Bypassed embedding (>=2 commas):     {bypassed_structure}")
        print(f"  Rule-dropped pre-embedding (vague):  {rule_dropped_pre}")
        print(f"  Sending to embedding classifier:     {len(sites_to_classify)}")

    high_precision_sites = [s for _, s in pre_filtered]

    # Pass 2: run the embedding classifier only on the uncertain remainder
    # (usually single-phrase names like "Incirlik Air Base" with no commas).
    rule_filtered = rule_dropped_pre
    embedding_filtered = 0

    if sites_to_classify:
        classifier = PrecisionClassifier()
        location_names = [s.location_name or "" for _, s in sites_to_classify]
        if verbose:
            print(f"  Classifying {len(location_names)} locations with embeddings...")
        results = classifier.classify_batch(location_names)

        for (_, site), result in zip(sites_to_classify, results):
            if result["is_high_precision"]:
                high_precision_sites.append(site)
            else:
                if "Vague qualifier" in result.get("reason", ""):
                    rule_filtered += 1
                else:
                    embedding_filtered += 1

    low_precision_count = rule_filtered + embedding_filtered

    if verbose:
        print(f"  High precision: {len(high_precision_sites)}")
        print(f"  Low precision (filtered out): {low_precision_count}")
        print(f"    - Rule-based (vague qualifiers): {rule_filtered}")
        print(f"    - Embedding-based (generic terms): {embedding_filtered}")

    return high_precision_sites
