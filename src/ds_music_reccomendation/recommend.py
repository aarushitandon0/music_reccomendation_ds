"""Command-line interface for getting recommendations from a trained model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .data import DEFAULT_ARTIFACT
from .recommender import MusicRecommender
from .spotify import SpotifyAPIError, SpotifyClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("song", nargs="?", help="Track title to use as the recommendation seed.")
    parser.add_argument("--song-id", help="Spotify track ID to use instead of a title.")
    parser.add_argument("--artist", help="Disambiguate a title by primary artist.")
    parser.add_argument("-k", "--count", type=int, default=10, help="Number of recommendations.")
    parser.add_argument("--model", type=Path, default=DEFAULT_ARTIFACT, help="Path to the model artifact.")
    parser.add_argument("--json", action="store_true", help="Print full results as JSON.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.song and not args.song_id:
        parser.error("provide a song title or --song-id")
    if args.count < 1:
        parser.error("--count must be at least 1")

    try:
        model = MusicRecommender.load(args.model)
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error

    try:
        if args.song_id:
            matches = model.tracks_.index[
                model.tracks_["id"].astype(str) == args.song_id.strip()
            ]
            if matches.empty:
                track = SpotifyClient().get_track(args.song_id.strip())
                recommendations = model.recommend_from_spotify_track(
                    track, k=args.count
                )
                seed = f"{track['name']} - {', '.join(a['name'] for a in track['artists'])}"
            else:
                recommendations = model.recommend_by_index(int(matches[0]), k=args.count)
                seed = args.song_id
        else:
            try:
                seed_index = model.find_track_index(args.song, artist=args.artist)
            except ValueError:
                track = SpotifyClient().search_track(args.song, artist=args.artist)
                recommendations = model.recommend_from_spotify_track(
                    track, k=args.count
                )
                seed = f"{track['name']} - {', '.join(a['name'] for a in track['artists'])}"
            else:
                recommendations = model.recommend_by_index(
                    seed_index, k=args.count
                )
                seed = args.song
    except (SpotifyAPIError, ValueError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error

    if args.json:
        print(recommendations.to_json(orient="records", indent=2))
        return

    print(f"Tracks similar to {seed!r}:")
    columns = ["rank", "name", "primary_artist", "year", "primary_genre", "similarity"]
    print(recommendations[columns].to_string(index=False))


if __name__ == "__main__":
    main()
