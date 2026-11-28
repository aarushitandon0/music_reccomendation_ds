"""Train and persist the Spotify content-based recommender."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import DEFAULT_ARTIFACT, load_artist_genres, load_tracks
from .recommender import MusicRecommender


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory containing the Spotify CSV files.")
    parser.add_argument("--output", type=Path, default=DEFAULT_ARTIFACT, help="Where to save the model artifact.")
    parser.add_argument("--neighbors", type=int, default=21, help="KNN index size (recommendations + 1).")
    parser.add_argument("--metric", default="cosine", help="Distance metric used by KNN.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    tracks = load_tracks(args.data_dir)
    artist_genres = load_artist_genres(args.data_dir)

    model = MusicRecommender(n_neighbors=args.neighbors, metric=args.metric)
    model.fit(tracks, artist_genres=artist_genres)
    destination = model.save(args.output)

    print(f"Trained on {len(model.tracks_):,} tracks using {len(model.tracks_.columns)} retained columns.")
    print(f"Model saved to {destination}")
    print("Try it: ds-music-recommend 'Blinding Lights' -k 5")


if __name__ == "__main__":
    main()
