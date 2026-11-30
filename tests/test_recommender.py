import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

import pandas as pd

from ds_music_reccomendation import recommend
from ds_music_reccomendation.recommender import MusicRecommender
from ds_music_reccomendation.spotify import SpotifyAPIError, SpotifyClient


def sample_tracks() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": f"track-{index}",
                "name": f"Song {index}",
                "artists": [f"Artist {index}"],
                "year": 2020,
                "popularity": 50,
                "acousticness": 0.1 * index,
                "danceability": 0.2 * index,
                "energy": 0.3 * index,
                "instrumentalness": 0.05 * index,
                "liveness": 0.1 * index,
                "loudness": -10.0 + index,
                "speechiness": 0.02 * index,
                "tempo": 80.0 + 10 * index,
                "valence": 0.15 * index,
                "duration_ms": 180_000 + 20_000 * index,
                "explicit": index % 2 == 0,
                "key": index,
                "mode": index % 2,
            }
            for index in range(4)
        ]
    )


class SpotifyFallbackTests(unittest.TestCase):
    def test_external_track_uses_available_metadata_and_excludes_same_id(self) -> None:
        model = MusicRecommender().fit(sample_tracks())

        results = model.recommend_from_spotify_track(
            {
                "id": "external-track",
                "duration_ms": 200_000,
                "explicit": False,
            },
            k=2,
        )

        self.assertEqual(len(results), 2)
        self.assertNotIn("external-track", results["id"].tolist())
        self.assertEqual(results["rank"].tolist(), [1, 2])

    def test_search_uses_title_and_optional_artist(self) -> None:
        client = SpotifyClient.__new__(SpotifyClient)
        track = {"id": "0VjIjW4GlUZAMYd2vXMi3b"}
        with patch.object(
            client,
            "_api_get",
            return_value={"tracks": {"items": [track]}},
        ) as api_get:
            self.assertEqual(client.search_track("A song", "An artist"), track)

        api_get.assert_called_once_with(
            "search",
            {"q": "track:A song artist:An artist", "type": "track", "limit": "1"},
        )

    def test_track_lookup_rejects_invalid_id(self) -> None:
        client = SpotifyClient.__new__(SpotifyClient)
        with self.assertRaises(SpotifyAPIError):
            client.get_track("../not-a-track")

    def test_cli_falls_back_to_spotify_for_unknown_title(self) -> None:
        model = Mock()
        model.find_track_index.side_effect = ValueError("not in catalogue")
        model.recommend_from_spotify_track.return_value = pd.DataFrame(
            [
                {
                    "rank": 1,
                    "name": "Similar song",
                    "primary_artist": "An artist",
                    "year": 2020,
                    "primary_genre": "unknown",
                    "similarity": 0.8,
                }
            ]
        )
        track = {
            "id": "0VjIjW4GlUZAMYd2vXMi3b",
            "name": "New song",
            "artists": [{"name": "New artist"}],
        }

        with (
            patch.object(recommend.MusicRecommender, "load", return_value=model),
            patch.object(recommend, "SpotifyClient") as spotify_client,
            redirect_stdout(StringIO()) as output,
        ):
            spotify_client.return_value.search_track.return_value = track
            recommend.main(["New song", "--count", "1"])

        spotify_client.return_value.search_track.assert_called_once_with(
            "New song", artist=None
        )
        model.recommend_from_spotify_track.assert_called_once_with(track, k=1)
        self.assertIn("Tracks similar to 'New song - New artist'", output.getvalue())


if __name__ == "__main__":
    unittest.main()
