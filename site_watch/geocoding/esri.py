"""
Geocoder using ESRI ArcGIS World Geocoding Service.
More accurate than Nominatim/Photon, especially for infrastructure and military sites.
"""

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import requests

from site_watch.scrapers.base import ExtractedSite


@dataclass
class GeocodingResult:
    """Result from geocoding attempt."""
    location_name: str
    latitude: float | None
    longitude: float | None
    display_name: str | None
    score: float  # ESRI confidence score (0-100)
    confidence: str  # "high", "medium", "low", "failed"


class ESRIGeocoder:
    """Geocode locations using ESRI ArcGIS World Geocoding Service."""

    def __init__(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
    ):
        self.client_id = client_id or os.getenv("ESRI_CLIENT_ID")
        self.client_secret = client_secret or os.getenv("ESRI_CLIENT_SECRET")

        if not self.client_id or not self.client_secret:
            raise ValueError(
                "ESRI credentials required. Set ESRI_CLIENT_ID and ESRI_CLIENT_SECRET "
                "environment variables or pass them to the constructor."
            )

        self.token_url = "https://www.arcgis.com/sharing/rest/oauth2/token"
        self.geocode_url = "https://geocode-api.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates"

        self._token: str | None = None
        self._token_expires: datetime | None = None
        self.cache: dict[str, GeocodingResult] = {}
        self.request_delay = 0.1  # ESRI is fast, minimal delay needed

    def _get_token(self) -> str:
        """Get or refresh OAuth token."""
        if self._token and self._token_expires and datetime.now() < self._token_expires:
            return self._token

        response = requests.post(
            self.token_url,
            data={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "grant_type": "client_credentials",
            },
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()

        self._token = data["access_token"]
        # Token expires_in is in seconds, subtract 60 for safety margin
        self._token_expires = datetime.now() + timedelta(seconds=data["expires_in"] - 60)

        return self._token

    def geocode_location(
        self,
        location_name: str,
        country: str | None = None,
    ) -> GeocodingResult:
        """Geocode a single location name."""
        # Check cache
        cache_key = f"{location_name}|{country}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        time.sleep(self.request_delay)

        # Build search text with country context
        search_text = location_name
        # Handle country being a list
        if country:
            if isinstance(country, list):
                country = country[0] if country else None
            if country and country.lower() not in location_name.lower():
                search_text = f"{location_name}, {country}"

        try:
            token = self._get_token()

            response = requests.get(
                self.geocode_url,
                params={
                    "singleLine": search_text,
                    "f": "json",
                    "outFields": "Match_addr,Addr_type,Type,PlaceName",
                    "maxLocations": 1,
                    "token": token,
                },
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()

            candidates = data.get("candidates", [])

            if candidates:
                best = candidates[0]
                score = best.get("score", 0)
                location = best.get("location", {})

                # Determine confidence based on score
                if score >= 90:
                    confidence = "high"
                elif score >= 70:
                    confidence = "medium"
                elif score >= 50:
                    confidence = "low"
                else:
                    confidence = "low"

                result = GeocodingResult(
                    location_name=location_name,
                    latitude=location.get("y"),
                    longitude=location.get("x"),
                    display_name=best.get("address"),
                    score=score,
                    confidence=confidence,
                )
            else:
                result = GeocodingResult(
                    location_name=location_name,
                    latitude=None,
                    longitude=None,
                    display_name=None,
                    score=0,
                    confidence="failed",
                )

        except Exception as e:
            print(f"    Error geocoding {location_name}: {e}")
            result = GeocodingResult(
                location_name=location_name,
                latitude=None,
                longitude=None,
                display_name=None,
                score=0,
                confidence="failed",
            )

        self.cache[cache_key] = result
        return result

    def geocode_sites(
        self,
        sites: list[ExtractedSite],
        verbose: bool = True,
        force: bool = False,
    ) -> list[ExtractedSite]:
        """Geocode a list of extracted sites.

        Args:
            sites: List of extracted sites to geocode
            verbose: Print progress
            force: Re-geocode even if coordinates already exist
        """
        geocoded = []
        stats = {"high": 0, "medium": 0, "low": 0, "failed": 0, "skipped": 0}

        for i, site in enumerate(sites):
            # Skip if already has coordinates (unless force=True)
            if site.latitude and site.longitude and not force:
                stats["skipped"] += 1
                geocoded.append(site)
                continue

            # Skip generic locations
            if not site.location_name or site.location_name.lower() in {
                "unknown", "various", "multiple", "undisclosed",
            }:
                stats["skipped"] += 1
                geocoded.append(site)
                continue

            # Build full address query with city + country context
            query_parts = [site.location_name]
            # Add city if not already in location name
            if site.city and site.city.lower() not in site.location_name.lower():
                query_parts.append(site.city)
            # Add country if not already in location name
            if site.country and site.country.lower() not in site.location_name.lower():
                query_parts.append(site.country)

            full_query = ", ".join(query_parts)

            if verbose:
                print(f"  [{i+1}/{len(sites)}] Geocoding: {full_query[:60]}...")

            result = self.geocode_location(full_query)
            stats[result.confidence] += 1

            if result.latitude and result.longitude:
                site.latitude = result.latitude
                site.longitude = result.longitude
                site.geocode_score = result.score
                site.geocode_confidence = result.confidence
                if verbose:
                    print(f"    -> {result.confidence} (score={result.score:.0f}): ({result.latitude:.4f}, {result.longitude:.4f})")
            else:
                site.geocode_score = result.score
                site.geocode_confidence = result.confidence
                if verbose:
                    print(f"    -> {result.confidence}")

            geocoded.append(site)

        if verbose:
            print(f"\n  Geocoding stats:")
            print(f"    High confidence (90+): {stats['high']}")
            print(f"    Medium confidence (70-89): {stats['medium']}")
            print(f"    Low confidence (50-69): {stats['low']}")
            print(f"    Failed: {stats['failed']}")
            print(f"    Skipped (already had coords): {stats['skipped']}")

        return geocoded
