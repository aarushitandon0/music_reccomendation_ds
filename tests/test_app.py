import unittest

from ds_music_reccomendation.app import album_artwork_url, parse_spotify_track_id


class ParseSpotifyTrackIdTests(unittest.TestCase):
    def test_extracts_id_from_track_url_with_query(self) -> None:
        track_id = "0VjIjW4GlUZAMYd2vXMi3b"
        self.assertEqual(
            parse_spotify_track_id(
                f"https://open.spotify.com/track/{track_id}?si=example"
            ),
            track_id,
        )

    def test_accepts_spotify_uri_and_raw_id(self) -> None:
        track_id = "0VjIjW4GlUZAMYd2vXMi3b"
        self.assertEqual(parse_spotify_track_id(f"spotify:track:{track_id}"), track_id)
        self.assertEqual(parse_spotify_track_id(track_id), track_id)

    def test_rejects_non_track_links(self) -> None:
        with self.assertRaises(ValueError):
            parse_spotify_track_id("https://open.spotify.com/playlist/abc")

    def test_reads_album_artwork_from_spotify_metadata(self) -> None:
        track = {
            "album": {
                "images": [
                    {"url": "https://images.example/album.jpg"},
                    {"url": "https://images.example/thumbnail.jpg"},
                ]
            }
        }
        self.assertEqual(
            album_artwork_url(track), "https://images.example/album.jpg"
        )

    def test_returns_no_artwork_for_missing_album_images(self) -> None:
        self.assertIsNone(album_artwork_url({"album": {"images": []}}))


if __name__ == "__main__":
    unittest.main()
