"""CompactRaman estimators for spectra arranged as samples by channels."""

from .estimators import CompactRamanClassifier, CompactRamanRegressor

CompactRaman = CompactRamanClassifier

__all__ = ["CompactRaman", "CompactRamanClassifier", "CompactRamanRegressor"]
