"""Content-based music recommender built on Spotify audio features."""

from __future__ import annotations

import difflib
import gzip
import pickle
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors

from .data import DEFAULT_ARTIFACT
from .features import FEATURE_COLUMNS, STORED_COLUMNS, prepare_tracks

ARTIFACT_VERSION = 1

RESULT_COLUMNS = [
    "id",
    "name",
    "primary_artist",
    "year",
    "decade",
    "primary_genre",
    "genres",
    "popularity",
]


class MusicRecommender:
    """Recommend tracks that are close in standardized audio-feature space.

    The dataset has no user ratings, so this is a content-based model rather
    than a collaborative-filtering model. Genre tags are never used to fit the
    model; they are attached only for reporting and evaluation.
    """

    def __init__(self, n_neighbors: int = 21, metric: str = "cosine") -> None:
        if n_neighbors < 2:
            raise ValueError("n_neighbors must be at least 2")
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.tracks_: pd.DataFrame | None = None
        self.preprocessor_: ColumnTransformer | None = None
        self.model_: NearestNeighbors | None = None

    def fit(
        self,
        tracks: pd.DataFrame,
        artist_genres: pd.DataFrame | None = None,
        preprocessor: ColumnTransformer | None = None,
    ) -> "MusicRecommender":
        """Prepare tracks, fit the shared preprocessor and build the KNN index."""

        from .features import build_preprocessor

        self.tracks_ = prepare_tracks(tracks, artist_genres)[STORED_COLUMNS]
        transformer = build_preprocessor() if preprocessor is None else preprocessor
        matrix = transformer.fit_transform(self.tracks_[FEATURE_COLUMNS])
        self.preprocessor_ = transformer
        self.model_ = NearestNeighbors(
            n_neighbors=min(self.n_neighbors, len(self.tracks_)),
            metric=self.metric,
            algorithm="brute",
        )
        self.model_.fit(np.asarray(matrix, dtype=np.float64))
        return self

    def _require_fitted(self) -> None:
        if self.model_ is None or self.preprocessor_ is None or self.tracks_ is None:
            raise RuntimeError("Model is not fitted. Call fit() or load() first.")

    def neighbors_for_indices(
        self, indices: Sequence[int], k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (distances, positions) for the nearest neighbours of given rows."""

        self._require_fitted()
        assert self.model_ is not None and self.preprocessor_ is not None
        assert self.tracks_ is not None

        positions = np.asarray(indices, dtype=int)
        if positions.size == 0:
            return np.empty((0, 0)), np.empty((0, 0), dtype=int)
        if positions.min() < 0 or positions.max() >= len(self.tracks_):
            raise IndexError("Track position is outside the fitted catalogue.")

        matrix = self.preprocessor_.transform(self.tracks_.iloc[positions][FEATURE_COLUMNS])
        n_neighbors = min(k + 1, self.model_.n_neighbors)
        distances, neighbor_positions = self.model_.kneighbors(
            np.asarray(matrix, dtype=np.float64), n_neighbors=n_neighbors
        )
        return distances, neighbor_positions

    def _result_frame(self, positions: np.ndarray, distances: np.ndarray) -> pd.DataFrame:
        assert self.tracks_ is not None
        result = self.tracks_.iloc[positions][RESULT_COLUMNS].copy()
        result.insert(0, "rank", np.arange(1, len(positions) + 1))
        result["distance"] = distances
        result["similarity"] = 1.0 - distances
        return result.reset_index(drop=True)

    def recommend_by_index(self, index: int, k: int = 10) -> pd.DataFrame:
        """Recommend tracks similar to the track at a positional index."""

        if k < 1:
            raise ValueError("k must be at least 1")
        index = int(index)
        distances, neighbors = self.neighbors_for_indices([index], k + 1)
        pairs = [
            (int(position), float(distance))
            for position, distance in zip(neighbors[0], distances[0])
            if int(position) != index
        ][:k]
        if not pairs:
            return self._result_frame(np.array([], dtype=int), np.array([]))
        positions, scores = zip(*pairs)
        return self._result_frame(np.asarray(positions), np.asarray(scores))

    def recommend_by_id(self, song_id: str, k: int = 10) -> pd.DataFrame:
        """Recommend tracks similar to a Spotify track ID."""

        self._require_fitted()
        assert self.tracks_ is not None
        matches = self.tracks_.index[self.tracks_["id"].astype(str) == str(song_id).strip()]
        if matches.empty:
            raise ValueError(f"Track ID {song_id!r} was not found in the catalogue.")
        return self.recommend_by_index(int(matches[0]), k)

    def recommend_from_spotify_track(
        self, track: Mapping[str, object], k: int = 10
    ) -> pd.DataFrame:
        """Recommend catalogue tracks from metadata for an out-of-catalogue Spotify track.

        Spotify's supported track endpoint does not expose audio features, so the
        fitted preprocessor imputes those unavailable values from the catalogue.
        """

        if k < 1:
            raise ValueError("k must be at least 1")
        self._require_fitted()
        assert self.preprocessor_ is not None and self.model_ is not None
        assert self.tracks_ is not None

        features: dict[str, object] = {column: np.nan for column in FEATURE_COLUMNS}
        features["duration_ms"] = track.get("duration_ms", np.nan)
        features["explicit"] = track.get("explicit", np.nan)
        matrix = self.preprocessor_.transform(pd.DataFrame([features], columns=FEATURE_COLUMNS))
        distances, positions = self.model_.kneighbors(
            np.asarray(matrix, dtype=np.float64),
            n_neighbors=min(k + 1, self.model_.n_neighbors),
        )

        track_id = str(track.get("id", ""))
        pairs = [
            (int(position), float(distance))
            for position, distance in zip(positions[0], distances[0])
            if str(self.tracks_.iloc[int(position)]["id"]) != track_id
        ][:k]
        if not pairs:
            return self._result_frame(np.array([], dtype=int), np.array([]))
        result_positions, scores = zip(*pairs)
        return self._result_frame(
            np.asarray(result_positions), np.asarray(scores, dtype=np.float64)
        )

    def find_track_index(self, name: str, artist: str | None = None) -> int:
        """Resolve a track title (optionally with artist) to a catalogue position."""

        self._require_fitted()
        assert self.tracks_ is not None

        query = str(name).strip()
        titles = self.tracks_["name"].astype(str).str.casefold()
        mask = titles == query.casefold()
        if artist:
            artist_query = str(artist).strip().casefold()
            mask &= self.tracks_["primary_artist"].astype(str).str.casefold().str.contains(
                artist_query, regex=False
            )
        matches = self.tracks_.index[mask]
        if not matches.empty:
            return int(matches[0])

        unique_titles = titles.drop_duplicates().tolist()
        suggestions = difflib.get_close_matches(query.casefold(), unique_titles, n=5, cutoff=0.6)
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        raise ValueError(f"No track named {name!r} was found.{hint}")

    def recommend(self, name: str, k: int = 10, artist: str | None = None) -> pd.DataFrame:
        """Recommend tracks similar to a track title."""

        return self.recommend_by_index(self.find_track_index(name, artist), k)

    def save(self, path: str | Path = DEFAULT_ARTIFACT) -> Path:
        """Write a compressed model artifact containing the index and catalogue."""

        self._require_fitted()
        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": ARTIFACT_VERSION,
            "config": {"n_neighbors": self.n_neighbors, "metric": self.metric},
            "tracks": self.tracks_,
            "preprocessor": self.preprocessor_,
            "model": self.model_,
            "feature_columns": FEATURE_COLUMNS,
        }
        with gzip.open(destination, "wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return destination

    @classmethod
    def load(cls, path: str | Path = DEFAULT_ARTIFACT) -> "MusicRecommender":
        """Load a model artifact written by :meth:`save`."""

        source = Path(path).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(
                f"Model artifact {source} does not exist. Run `ds-music-train` first."
            )
        with gzip.open(source, "rb") as handle:
            payload = pickle.load(handle)
        if payload.get("version") != ARTIFACT_VERSION:
            raise ValueError(
                f"Unsupported artifact version {payload.get('version')!r}; retrain the model."
            )

        config = payload["config"]
        model = cls(n_neighbors=config["n_neighbors"], metric=config["metric"])
        model.tracks_ = payload["tracks"]
        model.preprocessor_ = payload["preprocessor"]
        model.model_ = payload["model"]
        return model
