"""
Geocoder using Nominatim (OpenStreetMap) to convert location names to coordinates.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from geopy.geocoders import Nominatim, Photon
from geopy.exc import GeocoderTimedOut, GeocoderServiceError

from site_watch.scrapers.base import ExtractedSite


@dataclass
class GeocodingResult:
    """Result from geocoding attempt."""

    location_name: str
    latitude: float | None
    longitude: float | None
    display_name: str | None
    confidence: str  # "exact", "partial", "country_only", "failed"


class SiteGeocoder:
    """Geocode extracted sites using Nominatim."""

    def __init__(
        self,
        user_agent: str = "site-watch-osint/1.0 (construction monitoring research)",
        use_photon: bool = True,
    ):
        # Photon is more lenient than Nominatim's public server
        if use_photon:
            self.geolocator = Photon(user_agent=user_agent, timeout=10)
        else:
            self.geolocator = Nominatim(user_agent=user_agent, timeout=10)
        self.cache: dict[str, GeocodingResult] = {}
        self.request_delay = 1.5  # Rate limiting

    def geocode_location(
        self,
        location_name: str,
        country: str | None = None,
    ) -> GeocodingResult:
        """Geocode a single location name."""
        # Check cache first
        cache_key = f"{location_name}|{country}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        # Build query with country context
        query = location_name
        if country and country not in location_name:
            query = f"{location_name}, {country}"

        result = self._try_geocode(query, location_name)

        # If failed, try without country
        if result.confidence == "failed" and country:
            result = self._try_geocode(location_name, location_name)

        # If still failed, try just country
        if result.confidence == "failed" and country:
            country_result = self._try_geocode(country, location_name)
            if country_result.latitude:
                result = GeocodingResult(
                    location_name=location_name,
                    latitude=country_result.latitude,
                    longitude=country_result.longitude,
                    display_name=country_result.display_name,
                    confidence="country_only",
                )

        self.cache[cache_key] = result
        return result

    def _try_geocode(self, query: str, original_name: str) -> GeocodingResult:
        """Attempt to geocode a query."""
        time.sleep(self.request_delay)  # Rate limiting

        try:
            location = self.geolocator.geocode(query, exactly_one=True)

            if location:
                # Determine confidence based on match quality
                display_lower = location.address.lower()
                query_lower = query.lower()

                if query_lower in display_lower or original_name.lower() in display_lower:
                    confidence = "exact"
                else:
                    confidence = "partial"

                return GeocodingResult(
                    location_name=original_name,
                    latitude=location.latitude,
                    longitude=location.longitude,
                    display_name=location.address,
                    confidence=confidence,
                )

        except GeocoderTimedOut:
            print(f"    Timeout geocoding: {query}")
        except GeocoderServiceError as e:
            print(f"    Service error geocoding {query}: {e}")
        except Exception as e:
            print(f"    Error geocoding {query}: {e}")

        return GeocodingResult(
            location_name=original_name,
            latitude=None,
            longitude=None,
            display_name=None,
            confidence="failed",
        )

    def geocode_sites(
        self,
        sites: list[ExtractedSite],
        verbose: bool = True,
        force: bool = False,
    ) -> list[ExtractedSite]:
        """Geocode a list of extracted sites, updating coordinates in place."""
        geocoded = []
        stats = {"exact": 0, "partial": 0, "country_only": 0, "failed": 0, "skipped": 0}

        for i, site in enumerate(sites):
            # Skip if already has coordinates (unless force=True)
            if site.latitude and site.longitude and not force:
                stats["skipped"] += 1
                geocoded.append(site)
                continue

            # Skip generic/vague locations
            if not site.location_name or site.location_name.lower() in {
                "unknown",
                "various",
                "multiple",
                "undisclosed",
            }:
                stats["skipped"] += 1
                geocoded.append(site)
                continue

            if verbose:
                print(f"  [{i+1}/{len(sites)}] Geocoding: {site.location_name[:50]}...")

            result = self.geocode_location(site.location_name, site.country)
            stats[result.confidence] += 1

            if result.latitude and result.longitude:
                site.latitude = result.latitude
                site.longitude = result.longitude
                if verbose:
                    print(f"    -> {result.confidence}: ({result.latitude:.4f}, {result.longitude:.4f})")
            elif verbose:
                print(f"    -> {result.confidence}")

            geocoded.append(site)

        if verbose:
            print(f"\n  Geocoding stats:")
            print(f"    Exact matches: {stats['exact']}")
            print(f"    Partial matches: {stats['partial']}")
            print(f"    Country-level only: {stats['country_only']}")
            print(f"    Failed: {stats['failed']}")
            print(f"    Skipped: {stats['skipped']}")

        return geocoded


def load_sites_from_jsonl(filepath: str) -> list[ExtractedSite]:
    """Load extracted sites from JSONL file."""
    from datetime import datetime

    sites = []
    with open(filepath) as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            sites.append(
                ExtractedSite(
                    source_url=data["source_url"],
                    source_name=data["source_name"],
                    title=data["title"],
                    published_date=(
                        datetime.fromisoformat(data["published_date"])
                        if data.get("published_date")
                        else None
                    ),
                    location_name=data.get("location_name"),
                    latitude=data.get("latitude"),
                    longitude=data.get("longitude"),
                    country=data.get("country"),
                    facility_type=data.get("facility_type"),
                    actor=data.get("actor"),
                    construction_stage=data.get("construction_stage"),
                    raw_text=data.get("raw_text"),
                    precision=data.get("precision"),
                    precision_reason=data.get("precision_reason"),
                )
            )
    return sites
