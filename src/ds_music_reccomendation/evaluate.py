"""Proxy evaluation for the content-based recommender.

There are no user-item ratings in this dataset, so precision/recall against
real listening behaviour cannot be computed. Instead we measure whether the
nearest neighbours agree with independent artist/genre metadata.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEFAULT_ARTIFACT, load_artist_genres, load_tracks
from .features import artist_genre_lookup
from .recommender import MusicRecommender


def _ensure_genres(model: MusicRecommender, data_dir: str | Path | None) -> pd.DataFrame:
    """Attach genre tags to an in-memory catalogue if they are missing."""

    tracks = model.tracks_
    if tracks is None:
        raise RuntimeError("Model is not fitted.")
    if "genres" not in tracks.columns:
        tracks["genres"] = [[] for _ in range(len(tracks))]
    if tracks["genres"].map(len).sum() == 0:
        lookup = artist_genre_lookup(load_artist_genres(data_dir))
        tracks["genres"] = tracks["primary_artist"].map(
            lambda artist: list(lookup.get(artist, []))
        )
    return tracks


def evaluate_model(
    model: MusicRecommender,
    k: int = 10,
    sample_size: int = 500,
    random_state: int = 42,
    data_dir: str | Path | None = None,
) -> dict[str, float | int]:
    """Compare KNN recommendations with genre/artist metadata and a random baseline."""

    if k < 1 or sample_size < 1:
        raise ValueError("k and sample_size must be positive")

    tracks = _ensure_genres(model, data_dir)
    rng = np.random.default_rng(random_state)

    genre_lists = tracks["genres"].tolist()
    artists = tracks["primary_artist"].astype(str).tolist()
    tagged = np.flatnonzero([len(genres) > 0 for genres in genre_lists])
    if tagged.size == 0:
        raise ValueError("No genre tags are available for evaluation.")

    n_queries = min(sample_size, tagged.size)
    query_positions = rng.choice(tagged, size=n_queries, replace=False)
    distances, neighbors = model.neighbors_for_indices(query_positions, k + 1)

    genre_hits: list[bool] = []
    artist_hits: list[bool] = []
    similarities: list[float] = []
    baseline_hits: list[bool] = []

    for row, position in enumerate(query_positions):
        position = int(position)
        query_genres = set(genre_lists[position])
        query_artist = artists[position]

        keep = np.where(neighbors[row] != position)[0][:k]
        for offset in keep:
            neighbor = int(neighbors[row, offset])
            genre_hits.append(bool(query_genres & set(genre_lists[neighbor])))
            artist_hits.append(artists[neighbor] == query_artist)
            similarities.append(float(1.0 - distances[row, offset]))

        random_positions = rng.choice(len(tracks), size=k, replace=False)
        random_positions = random_positions[random_positions != position]
        baseline_hits.extend(
            bool(query_genres & set(genre_lists[int(random_position)]))
            for random_position in random_positions
        )

    genre_rate = float(np.mean(genre_hits)) if genre_hits else 0.0
    random_rate = float(np.mean(baseline_hits)) if baseline_hits else 0.0

    return {
        "queries": n_queries,
        "k": k,
        "genre_overlap_at_k": round(genre_rate, 4),
        "random_genre_overlap_at_k": round(random_rate, 4),
        "lift_over_random": round(genre_rate / random_rate, 2) if random_rate else 0.0,
        "same_primary_artist_at_k": round(float(np.mean(artist_hits)), 4) if artist_hits else 0.0,
        "mean_cosine_similarity": round(float(np.mean(similarities)), 4) if similarities else 0.0,
        "genre_tag_coverage": round(tagged.size / len(tracks), 4),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_ARTIFACT, help="Model artifact to evaluate.")
    parser.add_argument("--data-dir", type=Path, help="Directory containing the Spotify CSV files.")
    parser.add_argument("--k", type=int, default=10, help="Number of recommendations to inspect.")
    parser.add_argument("--sample-size", type=int, default=500, help="Number of query tracks to sample.")
    parser.add_argument("--random-state", type=int, default=42, help="Sampling seed.")
    parser.add_argument("--output", type=Path, help="Optional JSON path for the metrics.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.model.exists():
        model = MusicRecommender.load(args.model)
        source = str(args.model)
    else:
        model = MusicRecommender().fit(load_tracks(args.data_dir), load_artist_genres(args.data_dir))
        source = "freshly trained model"

    metrics = evaluate_model(
        model,
        k=args.k,
        sample_size=args.sample_size,
        random_state=args.random_state,
        data_dir=args.data_dir,
    )
    print(f"Evaluation of {source}")
    for name, value in metrics.items():
        print(f"  {name}: {value}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Metrics written to {args.output}")


if __name__ == "__main__":
    main()
