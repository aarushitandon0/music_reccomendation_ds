import unittest
from unittest.mock import patch

from ds_music_reccomendation.spotify import SpotifyAPIError, SpotifyClient


class SpotifyClientBatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = SpotifyClient(client_id="client-id", client_secret="client-secret")

    @patch.object(SpotifyClient, "_api_get")
    def test_get_tracks_fetches_unique_ids_in_one_request(self, api_get) -> None:
        first_id = "0VjIjW4GlUZAMYd2vXMi3b"
        second_id = "4uLU6hMCjMI75M1A2tKUQC"
        api_get.return_value = {"tracks": [{"id": first_id}, None, {"id": second_id}]}

        tracks = self.client.get_tracks([first_id, second_id, first_id])

        self.assertEqual(tracks, [{"id": first_id}, {"id": second_id}])
        api_get.assert_called_once_with("tracks", {"ids": f"{first_id},{second_id}"})

    @patch.object(SpotifyClient, "_api_get")
    def test_get_tracks_rejects_invalid_ids_without_calling_api(self, api_get) -> None:
        with self.assertRaises(SpotifyAPIError):
            self.client.get_tracks(["not-a-track-id"])
        api_get.assert_not_called()

    @patch.object(SpotifyClient, "_api_get")
    def test_get_tracks_rejects_more_than_fifty_unique_ids(self, api_get) -> None:
        track_ids = [f"{index:022d}" for index in range(51)]

        with self.assertRaises(SpotifyAPIError):
            self.client.get_tracks(track_ids)
        api_get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
