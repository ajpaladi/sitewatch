"""
Site-Watch classifiers for precision filtering.
"""

from site_watch.classifiers.precision_classifier import (
    PrecisionClassifier,
    filter_high_precision,
    HIGH_PRECISION_EXAMPLES,
    LOW_PRECISION_EXAMPLES,
)

__all__ = [
    "PrecisionClassifier",
    "filter_high_precision",
    "HIGH_PRECISION_EXAMPLES",
    "LOW_PRECISION_EXAMPLES",
]
