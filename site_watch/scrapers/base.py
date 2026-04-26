"""
Base scraper class for Site-Watch OSINT sources.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterator
import hashlib
import json
import re

import requests
from bs4 import BeautifulSoup


@dataclass
class ExtractedSite:
    """A construction/military site extracted from an article."""
    source_url: str
    source_name: str
    title: str
    published_date: datetime | None
    location_name: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    city: str | None = None  # City context for geocoding
    country: str | None = None
    facility_type: str | None = None  # base, airfield, radar, port, etc.
    actor: str | None = None  # Who's building it (Russia, China, etc.)
    construction_stage: str | None = None  # planned, under_construction, operational
    raw_text: str | None = None
    precision: int | None = None  # 1-5 location precision score
    precision_reason: str | None = None  # Why this precision was assigned
    geocode_score: float | None = None  # Geocoding confidence score (0-100)
    geocode_confidence: str | None = None  # "high", "medium", "low", "failed"
    extracted_at: datetime = field(default_factory=datetime.utcnow)

    @property
    def id(self) -> str:
        """Generate unique ID from source URL."""
        return hashlib.md5(self.source_url.encode()).hexdigest()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source_url": self.source_url,
            "source_name": self.source_name,
            "title": self.title,
            "published_date": self.published_date.isoformat() if self.published_date else None,
            "location_name": self.location_name,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "city": self.city,
            "country": self.country,
            "facility_type": self.facility_type,
            "actor": self.actor,
            "construction_stage": self.construction_stage,
            "precision": self.precision,
            "precision_reason": self.precision_reason,
            "geocode_score": self.geocode_score,
            "geocode_confidence": self.geocode_confidence,
            "extracted_at": self.extracted_at.isoformat(),
        }

    def to_geojson_feature(self, buffer_m: int = 500) -> dict | None:
        """Convert to GeoJSON feature if coordinates exist.

        Args:
            buffer_m: Buffer around point in meters for bbox (default: 500m)
        """
        if self.latitude is None or self.longitude is None:
            return None

        # Calculate bbox with buffer
        bbox = self._calculate_bbox(self.latitude, self.longitude, buffer_m)

        return {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [self.longitude, self.latitude]
            },
            "properties": {
                "id": self.id,
                "source_url": self.source_url,
                "source_name": self.source_name,
                "title": self.title,
                "published_date": self.published_date.isoformat() if self.published_date else None,
                "location_name": self.location_name,
                "city": self.city,
                "country": self.country,
                "facility_type": self.facility_type,
                "actor": self.actor,
                "construction_stage": self.construction_stage,
                "precision": self.precision,
                "precision_reason": self.precision_reason,
                "geocode_score": self.geocode_score,
                "geocode_confidence": self.geocode_confidence,
                "bbox": bbox,
                "buffer_m": buffer_m,
            }
        }

    @staticmethod
    def _calculate_bbox(lat: float, lon: float, buffer_m: int) -> list[float]:
        """Calculate bounding box around a point.

        Args:
            lat: Latitude in degrees
            lon: Longitude in degrees
            buffer_m: Buffer distance in meters

        Returns:
            [min_lon, min_lat, max_lon, max_lat]
        """
        import math

        # Earth's radius in meters
        R = 6371000

        # Convert buffer to degrees
        # Latitude: 1 degree ≈ 111km
        lat_offset = buffer_m / 111000

        # Longitude: varies by latitude (smaller near poles)
        lon_offset = buffer_m / (111000 * math.cos(math.radians(lat)))

        min_lat = lat - lat_offset
        max_lat = lat + lat_offset
        min_lon = lon - lon_offset
        max_lon = lon + lon_offset

        return [round(min_lon, 6), round(min_lat, 6), round(max_lon, 6), round(max_lat, 6)]


@dataclass
class Article:
    """Raw article before extraction."""
    url: str
    title: str
    published_date: datetime | None
    text: str
    source_name: str


class BaseScraper(ABC):
    """Base class for OSINT source scrapers."""

    name: str = "base"
    base_url: str = ""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
        })

    @abstractmethod
    def fetch_articles(self, days_back: int = 7) -> Iterator[Article]:
        """Fetch recent articles from the source."""
        pass

    def fetch_article_text(self, url: str) -> str:
        """Fetch full text of an article."""
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # Remove script and style elements
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()

        # Get text
        text = soup.get_text(separator="\n", strip=True)
        return text

    def extract_coordinates_from_text(self, text: str) -> tuple[float, float] | None:
        """Try to extract lat/lon coordinates from text using regex."""
        # Pattern for decimal degrees: 46.8489, 35.3675 or 46.8489°N, 35.3675°E
        patterns = [
            r'(\d{1,3}\.\d+)[°]?\s*[NS]?,?\s*(\d{1,3}\.\d+)[°]?\s*[EW]?',
            r'latitude[:\s]+(\d{1,3}\.\d+).*longitude[:\s]+(\d{1,3}\.\d+)',
            r'lat[:\s]+(\d{1,3}\.\d+).*lon[:\s]+(\d{1,3}\.\d+)',
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                lat, lon = float(match.group(1)), float(match.group(2))
                # Basic validation
                if -90 <= lat <= 90 and -180 <= lon <= 180:
                    return (lat, lon)

        return None


def save_to_geojson(sites: list[ExtractedSite], output_path: str, buffer_m: int = 500) -> None:
    """Save extracted sites to GeoJSON file.

    Args:
        sites: List of extracted sites
        output_path: Path to output GeoJSON file
        buffer_m: Buffer around each point in meters for bbox (default: 500m)
    """
    features = []
    for site in sites:
        feature = site.to_geojson_feature(buffer_m=buffer_m)
        if feature:
            features.append(feature)

    geojson = {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "generated": datetime.utcnow().isoformat(),
            "source": "site-watch",
            "count": len(features)
        }
    }

    with open(output_path, "w") as f:
        json.dump(geojson, f, indent=2)

    print(f"Saved {len(features)} sites to {output_path}")


def save_to_jsonl(sites: list[ExtractedSite], output_path: str) -> None:
    """Save extracted sites to JSONL file (all sites, even without coords)."""
    with open(output_path, "w") as f:
        for site in sites:
            f.write(json.dumps(site.to_dict()) + "\n")

    print(f"Saved {len(sites)} sites to {output_path}")
