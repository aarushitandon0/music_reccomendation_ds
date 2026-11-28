"""Spotify audio-feature based music recommendation project."""

from .recommender import MusicRecommender
from .train import main

__all__ = ["MusicRecommender", "main"]
__version__ = "0.1.0"
