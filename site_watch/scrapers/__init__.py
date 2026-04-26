"""
Site-Watch scrapers for OSINT sources.
"""

from site_watch.scrapers.base import (
    Article,
    BaseScraper,
    ExtractedSite,
    save_to_geojson,
    save_to_jsonl,
)
from site_watch.scrapers.militarnyi import MilitarnyiScraper
from site_watch.scrapers.thirty_eight_north import ThirtyEightNorthScraper
from site_watch.scrapers.warzone import WarZoneScraper
from site_watch.scrapers.united24 import United24Scraper
from site_watch.scrapers.rbc_ukraine import RBCUkraineScraper
from site_watch.scrapers.rferl import RFERLScraper
from site_watch.scrapers.meduza import MeduzaScraper
from site_watch.scrapers.isw import ISWScraper
from site_watch.scrapers.defense_news import DefenseNewsScraper
from site_watch.scrapers.naval_news import NavalNewsScraper
from site_watch.scrapers.bellingcat import BellingcatScraper
from site_watch.scrapers.csis import CSISScraper
from site_watch.scrapers.google_news import GoogleNewsScraper
from site_watch.scrapers.google_news_completion import GoogleNewsCompletionScraper
from site_watch.scrapers.google_news_construction import GoogleNewsConstructionScraper
from site_watch.scrapers.gdelt import GDELTScraper

# Registry of available scrapers
SCRAPERS: dict[str, type[BaseScraper]] = {
    "militarnyi": MilitarnyiScraper,
    "38north": ThirtyEightNorthScraper,
    "warzone": WarZoneScraper,
    "united24": United24Scraper,
    "rbc_ukraine": RBCUkraineScraper,
    "rferl": RFERLScraper,
    "meduza": MeduzaScraper,
    "isw": ISWScraper,
    "defense_news": DefenseNewsScraper,
    "naval_news": NavalNewsScraper,
    "bellingcat": BellingcatScraper,
    "csis": CSISScraper,
    "google_news": GoogleNewsScraper,
    "google_news_completion": GoogleNewsCompletionScraper,
    "google_news_construction": GoogleNewsConstructionScraper,
    "gdelt": GDELTScraper,
}

__all__ = [
    "Article",
    "BaseScraper",
    "ExtractedSite",
    "MilitarnyiScraper",
    "ThirtyEightNorthScraper",
    "WarZoneScraper",
    "United24Scraper",
    "RBCUkraineScraper",
    "RFERLScraper",
    "MeduzaScraper",
    "ISWScraper",
    "DefenseNewsScraper",
    "NavalNewsScraper",
    "BellingcatScraper",
    "CSISScraper",
    "GoogleNewsScraper",
    "GoogleNewsCompletionScraper",
    "GoogleNewsConstructionScraper",
    "GDELTScraper",
    "SCRAPERS",
    "save_to_geojson",
    "save_to_jsonl",
]
