"""Streamlit interface for the Spotify music recommender."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from ds_music_reccomendation.data import DEFAULT_ARTIFACT
from ds_music_reccomendation.recommender import MusicRecommender
from ds_music_reccomendation.spotify import SpotifyAPIError, SpotifyClient

_TRACK_ID_PATTERN = re.compile(r"^[A-Za-z0-9]{22}$")
_RANDOM_PICK_COUNT = 8
_LOGO_PATH = Path(__file__).with_name("assets") / "tune_finder_logo.svg"


def parse_spotify_track_id(value: str) -> str:
    """Extract a Spotify track ID from a track URL, URI, or raw ID."""

    value = value.strip()
    if _TRACK_ID_PATTERN.fullmatch(value):
        return value

    if value.startswith("spotify:"):
        parts = value.split(":")
        if len(parts) == 3 and parts[1] == "track" and _TRACK_ID_PATTERN.fullmatch(parts[2]):
            return parts[2]
        raise ValueError("Enter a Spotify track link, track URI, or 22-character track ID.")

    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"} and parsed.netloc.lower() == "open.spotify.com":
        match = re.fullmatch(r"/track/([A-Za-z0-9]{22})/?", parsed.path)
        if match:
            return match.group(1)

    raise ValueError("Enter a Spotify track link, track URI, or 22-character track ID.")


@st.cache_resource(show_spinner="Loading the recommendation model...")
def load_model() -> MusicRecommender:
    """Load the trained model once per Streamlit process."""

    return MusicRecommender.load(DEFAULT_ARTIFACT)


def _read_secret(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        value = None
    return str(value) if value else None


@st.cache_resource
def load_spotify_client() -> SpotifyClient | None:
    """Create one reusable Spotify client from Streamlit secrets or environment."""

    client_id = _read_secret("SPOTIFY_CLIENT_ID") or os.getenv("SPOTIFY_CLIENT_ID")
    client_secret = _read_secret("SPOTIFY_CLIENT_SECRET") or os.getenv(
        "SPOTIFY_CLIENT_SECRET"
    )
    if not client_id or not client_secret:
        return None
    return SpotifyClient(client_id=client_id, client_secret=client_secret)


@st.cache_data(ttl="1h", max_entries=128, show_spinner=False)
def fetch_spotify_tracks(track_ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Fetch and cache Spotify metadata used for album artwork."""

    client = load_spotify_client()
    if client is None:
        raise SpotifyAPIError(
            "Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET to load album artwork."
        )
    tracks = client.get_tracks(track_ids)
    return {str(track["id"]): track for track in tracks if track.get("id")}


def album_artwork_url(track: Mapping[str, Any] | None) -> str | None:
    """Return the first available album image URL for a Spotify track."""

    if track is None:
        return None
    album = track.get("album")
    if not isinstance(album, Mapping):
        return None
    images = album.get("images")
    if not isinstance(images, list):
        return None
    for image in images:
        if isinstance(image, Mapping) and isinstance(image.get("url"), str):
            return image["url"]
    return None


def render_track_card(
    *,
    name: str,
    artist: str,
    year: str,
    track_id: str,
    artwork_url: str | None,
    similarity: float | None = None,
    genre: str | None = None,
) -> None:
    """Render a track with album art, useful metadata, and a Spotify link."""

    with st.container(border=True):
        if artwork_url:
            st.image(
                artwork_url,
                width="stretch",
                alt=f"Album cover for {name} by {artist}",
            )
        else:
            st.markdown(":material/album:")
        st.subheader(name)
        details = [artist, year]
        if genre and genre != "unknown":
            details.append(genre)
        st.caption(" · ".join(details))
        if similarity is not None:
            st.metric("Similarity", f"{similarity:.3f}")
        st.link_button(
            "Open in Spotify",
            f"https://open.spotify.com/track/{track_id}",
            icon=":material/open_in_new:",
            width="stretch",
        )


def main() -> None:
    st.title("Tune finder", icon=":material/graphic_eq:")
    st.subheader("Find your next favorite song")
    st.caption(
        "Discover tracks that match your taste, one great song at a time."
    )

    with st.sidebar:
        st.caption("Explore your Spotify catalogue and find your next repeat-worthy track.")
        st.link_button(
            "Open Spotify",
            "https://open.spotify.com",
            icon=":material/open_in_new:",
            width="stretch",
        )
        st.subheader("Pick a random track", icon=":material/shuffle:")

    try:
        model = load_model()
    except (FileNotFoundError, ValueError) as error:
        model = None
        st.sidebar.warning(str(error), icon=":material/warning:")
        st.sidebar.caption("Train the model with `uv run ds-music-train` to get started.")

    random_submitted = False
    random_track_id: str | None = None
    if model is not None and model.tracks_ is not None and not model.tracks_.empty:
        if "random_track_labels" not in st.session_state:
            sample_count = min(_RANDOM_PICK_COUNT, len(model.tracks_))
            sample = model.tracks_.sample(n=sample_count)
            st.session_state["random_track_labels"] = {
                str(track["id"]): (
                    f"{track['name']} — {track['primary_artist']} ({track['year']})"
                )
                for _, track in sample.iterrows()
            }
        labels = st.session_state["random_track_labels"]
        random_track_ids = list(labels)
        random_track_id = st.sidebar.selectbox(
            "Random songs",
            options=random_track_ids,
            format_func=labels.__getitem__,
            key="random_track_choice",
        )
        random_submitted = st.sidebar.button(
            "Find similar songs",
            key="recommend_random_track",
            type="primary",
            icon=":material/queue_music:",
            width="stretch",
        )
    elif model is not None:
        st.sidebar.info("The catalogue is empty, so there are no random tracks to show.")

    st.sidebar.caption(
        "Spotify API credentials enable album covers and searching outside the local catalogue."
    )
    if load_spotify_client() is None:
        st.sidebar.caption(
            "Add `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` as environment variables "
            "or Streamlit secrets."
        )

    st.subheader("Choose a starting track", icon=":material/search:")
    with st.form("recommendation_form"):
        spotify_input = st.text_input(
            "Spotify track link or ID",
            placeholder="https://open.spotify.com/track/…",
        )
        st.markdown("**Or search by song details**")
        title_input = st.text_input("Song title", placeholder="Blinding Lights")
        artist_input = st.text_input("Artist (optional)", placeholder="The Weeknd")
        count = st.slider("Number of recommendations", min_value=1, max_value=20, value=6)
        submitted = st.form_submit_button(
            "Find similar songs",
            type="primary",
            icon=":material/queue_music:",
            width="stretch",
        )

    if not submitted and not random_submitted:
        return
    if model is None or model.tracks_ is None:
        st.error("The recommendation model is unavailable.")
        st.info("Train the model first with `uv run ds-music-train`.")
        return

    if random_submitted:
        spotify_input = random_track_id or ""
        title_input = ""
        artist_input = ""
    elif spotify_input.strip() and title_input.strip():
        st.error("Enter a Spotify link/ID or song details, not both.")
        return
    elif not spotify_input.strip() and not title_input.strip():
        st.error("Enter a Spotify track link/ID or a song title.")
        return

    try:
        is_external_track = False
        if spotify_input.strip():
            track_id = parse_spotify_track_id(spotify_input)
            matches = model.tracks_.index[
                model.tracks_["id"].astype(str) == track_id
            ]
            if not matches.empty:
                seed = model.tracks_.iloc[int(matches[0])]
                recommendations = model.recommend_by_index(int(matches[0]), k=count)
            else:
                client = load_spotify_client()
                if client is None:
                    raise SpotifyAPIError(
                        "Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET to search Spotify."
                    )
                seed = client.get_track(track_id)
                recommendations = model.recommend_from_spotify_track(seed, k=count)
                is_external_track = True
        else:
            try:
                seed_index = model.find_track_index(
                    title_input, artist=artist_input.strip() or None
                )
                seed = model.tracks_.iloc[seed_index]
                recommendations = model.recommend_by_index(seed_index, k=count)
            except ValueError:
                client = load_spotify_client()
                if client is None:
                    raise SpotifyAPIError(
                        "Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET to search Spotify."
                    )
                seed = client.search_track(
                    title_input, artist=artist_input.strip() or None
                )
                recommendations = model.recommend_from_spotify_track(seed, k=count)
                is_external_track = True
    except (SpotifyAPIError, ValueError) as error:
        st.error(str(error))
        return

    if is_external_track:
        seed_id = str(seed["id"])
        seed_artists = seed.get("artists", [])
        if not isinstance(seed_artists, list):
            seed_artists = []
        seed_artist = ", ".join(
            str(artist["name"])
            for artist in seed_artists
            if isinstance(artist, Mapping) and artist.get("name")
        )
        seed_album = seed.get("album") or {}
        release_date = (
            seed_album.get("release_date", "unknown")
            if isinstance(seed_album, Mapping)
            else "unknown"
        )
        seed_year = str(release_date)[:4] if release_date != "unknown" else "Unknown year"
        seed_name = str(seed["name"])
    else:
        seed_id = str(seed["id"])
        seed_artist = str(seed["primary_artist"])
        seed_year = str(seed["year"])
        seed_name = str(seed["name"])

    artwork_by_id: dict[str, dict[str, Any]] = {}
    client = load_spotify_client()
    if client is not None:
        artwork_ids = tuple(
            dict.fromkeys([seed_id, *recommendations["id"].astype(str).tolist()])
        )
        try:
            artwork_by_id = fetch_spotify_tracks(artwork_ids)
        except SpotifyAPIError as error:
            st.warning(
                f"Album artwork could not be loaded: {error}",
                icon=":material/image_not_supported:",
            )

    st.header("Your starting track", icon=":material/headphones:")
    render_track_card(
        name=seed_name,
        artist=seed_artist or "Unknown artist",
        year=seed_year,
        track_id=seed_id,
        artwork_url=album_artwork_url(
            artwork_by_id.get(seed_id)
            or (seed if is_external_track and isinstance(seed, Mapping) else None)
        ),
    )

    st.header("Recommended for you", icon=":material/queue_music:")
    if is_external_track:
        st.caption(
            "The seed track is outside the local catalogue. Similarity is approximate because "
            "Spotify does not provide audio features through its supported API."
        )
    if recommendations.empty:
        st.info("No similar songs were found for this track.")
        return

    cards_per_row = 3
    for start in range(0, len(recommendations), cards_per_row):
        row = recommendations.iloc[start : start + cards_per_row]
        columns = st.columns(cards_per_row)
        for column, (_, track) in zip(columns, row.iterrows()):
            track_id = str(track["id"])
            with column:
                render_track_card(
                    name=str(track["name"]),
                    artist=str(track["primary_artist"]),
                    year=str(track["year"]),
                    track_id=track_id,
                    artwork_url=album_artwork_url(artwork_by_id.get(track_id)),
                    similarity=float(track["similarity"]),
                    genre=str(track["primary_genre"]),
                )


def run_app() -> None:
    st.set_page_config(
        page_title="Tune finder",
        page_icon=":material/graphic_eq:",
        layout="wide",
    )
    st.logo(str(_LOGO_PATH), size="large", link="https://open.spotify.com")
    data_page = Path("app_pages") / "data_story.py"
    page = st.navigation(
        [
            st.Page(
                main,
                title="Tune finder",
                icon=":material/graphic_eq:",
                default=True,
                help="Search the local music catalogue or pick a random track to get similar songs.",
            ),
            st.Page(
                data_page,
                title="Data and process",
                icon=":material/account_tree:",
                help="Explore the source datasets, feature trends, clustering diagrams, and recommendation workflow.",
            ),
        ]
    )
    page.run()


if __name__ == "__main__":
    run_app()
