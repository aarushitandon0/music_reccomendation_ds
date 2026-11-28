"""Dataset loading helpers for the Spotify music recommendation project."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "src" / "data"
DEFAULT_ARTIFACT = PROJECT_ROOT / "artifacts" / "music_recommender.pkl.gz"


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Return the directory containing the five Spotify CSV files.

    The lookup order is: explicit argument, ``SPOTIFY_DATA_DIR`` environment
    variable, then the repository's ``src/data`` directory.
    """

    if data_dir is not None:
        return Path(data_dir).expanduser().resolve()
    env_dir = os.environ.get("SPOTIFY_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return DEFAULT_DATA_DIR


def read_dataset(filename: str, data_dir: str | Path | None = None) -> pd.DataFrame:
    """Read one CSV from the project's data directory."""

    path = resolve_data_dir(data_dir) / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Set SPOTIFY_DATA_DIR or pass --data-dir."
        )
    return pd.read_csv(path)


def load_tracks(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the track-level dataset (one row per Spotify track)."""

    return read_dataset("data.csv", data_dir)


def load_artist_genres(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load artist-level genre tags used as weak labels for evaluation."""

    genres = read_dataset("data_w_genres.csv", data_dir)
    return genres[["artists", "genres"]]


def load_genre_summary(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load audio-feature averages aggregated by genre."""

    return read_dataset("data_by_genres.csv", data_dir)


def load_year_summary(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load audio-feature averages aggregated by release year."""

    return read_dataset("data_by_year.csv", data_dir)


def load_artist_summary(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load audio-feature averages aggregated by artist."""

    return read_dataset("data_by_artist.csv", data_dir)


def load_all(data_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Load all five datasets and return them in a named dictionary."""

    return {
        "tracks": load_tracks(data_dir),
        "artist_genres": load_artist_genres(data_dir),
        "genre_summary": load_genre_summary(data_dir),
        "year_summary": load_year_summary(data_dir),
        "artist_summary": load_artist_summary(data_dir),
    }
