"""Shared feature preparation for exploration, training and evaluation."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Audio descriptors are continuous and scale-dependent, so they are standardized.
AUDIO_FEATURES = [
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
]

# Duration and explicit flag describe the track but are not audio descriptors.
CONTEXT_FEATURES = ["duration_ms", "explicit"]

# Key and mode are nominal labels, not quantities on a meaningful linear scale.
CATEGORICAL_FEATURES = ["key", "mode"]

FEATURE_COLUMNS = AUDIO_FEATURES + CONTEXT_FEATURES + CATEGORICAL_FEATURES

STORED_COLUMNS = [
    "id",
    "name",
    "artists",
    "primary_artist",
    "year",
    "decade",
    "duration_min",
    "genres",
    "primary_genre",
    "popularity",
    *FEATURE_COLUMNS,
]


def parse_artist_list(value: object) -> list[str]:
    """Parse the stringified Python lists used in the ``artists``/``genres`` columns."""

    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []

    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        parsed = text
    if isinstance(parsed, (list, tuple, set)):
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [text] if text else []


def _clean_name(value: object) -> str:
    """Remove wrapping quotes that appear in the artist-level CSV."""

    name = str(value).strip()
    if len(name) >= 2 and name[0] == name[-1] and name[0] in {'"', "'"}:
        name = name[1:-1].strip()
    return name


def primary_artist(value: object) -> str:
    """Return the first credited artist, cleaned for joining across datasets."""

    artists = parse_artist_list(value)
    return _clean_name(artists[0]) if artists else "unknown"


def artist_genre_lookup(artist_genres: pd.DataFrame) -> dict[str, list[str]]:
    """Build a primary-artist -> genre-list lookup from ``data_w_genres.csv``."""

    lookup: dict[str, list[str]] = {}
    for artist, genres in artist_genres[["artists", "genres"]].itertuples(index=False):
        lookup[_clean_name(artist)] = parse_artist_list(genres)
    return lookup


def prepare_tracks(
    tracks: pd.DataFrame, artist_genres: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Clean track data and add artist, decade, duration and genre columns.

    Track IDs are unique in the source data, so duplicate IDs are dropped while
    different recordings that happen to share a title are kept.
    """

    missing = [column for column in FEATURE_COLUMNS if column not in tracks.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    prepared = tracks.drop_duplicates(subset="id", keep="first").copy().reset_index(drop=True)
    prepared["primary_artist"] = prepared["artists"].map(primary_artist)
    prepared["decade"] = (prepared["year"].astype(int) // 10 * 10).astype(str) + "s"
    prepared["duration_min"] = prepared["duration_ms"] / 60_000

    if artist_genres is not None:
        lookup = artist_genre_lookup(artist_genres)
        prepared["genres"] = prepared["primary_artist"].map(
            lambda artist: list(lookup.get(artist, []))
        )
        prepared["primary_genre"] = prepared["genres"].map(
            lambda genres: genres[0] if genres else "unknown"
        )
    else:
        prepared["genres"] = [[] for _ in range(len(prepared))]
        prepared["primary_genre"] = "unknown"

    return prepared


def build_preprocessor() -> ColumnTransformer:
    """Return the feature transformer shared by training and evaluation."""

    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, AUDIO_FEATURES + CONTEXT_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def feature_matrix(prepared: pd.DataFrame, preprocessor: ColumnTransformer | None = None):
    """Fit (or reuse) the preprocessor and transform the prepared track table."""

    if preprocessor is None:
        transformer = build_preprocessor()
        matrix = transformer.fit_transform(prepared[FEATURE_COLUMNS])
    else:
        transformer = preprocessor
        matrix = transformer.transform(prepared[FEATURE_COLUMNS])
    return np.asarray(matrix, dtype=np.float64), transformer


def genre_overlap(first: Iterable[str] | Sequence[str], second: Iterable[str] | Sequence[str]) -> bool:
    """True when two genre lists have at least one tag in common."""

    return bool(set(first) & set(second))


def summarize_features(prepared: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for the model's feature columns."""

    return prepared[FEATURE_COLUMNS].describe().T
