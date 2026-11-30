"""Explore the Spotify data and the recommendation workflow."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from ds_music_reccomendation.data import read_dataset

_SOUND_FEATURES = [
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "valence",
]
_GENRE_FEATURES = ["valence", "energy", "danceability", "acousticness"]
_SONG_SAMPLE_SIZE = 20_000


@st.cache_data(max_entries=5, show_spinner="Loading the Spotify datasets...")
def load_analysis_dataset(filename: str) -> pd.DataFrame:
    """Load a source dataset once for the analysis page."""

    return read_dataset(filename)


@st.cache_data(max_entries=1, show_spinner=False)
def build_genre_projection() -> pd.DataFrame:
    """Cluster genre aggregates and project them to two dimensions with t-SNE."""

    genre_data = load_analysis_dataset("data_by_genres.csv")
    numeric = genre_data.select_dtypes(include=np.number)
    numeric = numeric.fillna(numeric.median())
    scaled = StandardScaler().fit_transform(numeric)
    clusters = KMeans(n_clusters=10, n_init=10, random_state=42).fit_predict(scaled)
    coordinates = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        random_state=42,
    ).fit_transform(scaled)
    return pd.DataFrame(
        {
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
            "genre": genre_data["genres"].astype(str),
            "cluster": clusters.astype(str),
        }
    )


@st.cache_data(max_entries=1, show_spinner=False)
def build_song_projection() -> pd.DataFrame:
    """Cluster a deterministic track sample and project it with PCA."""

    tracks = load_analysis_dataset("data.csv")
    sample = tracks.sample(
        n=min(_SONG_SAMPLE_SIZE, len(tracks)),
        random_state=42,
    )
    numeric = sample.select_dtypes(include=np.number)
    numeric = numeric.fillna(numeric.median())
    scaled = StandardScaler().fit_transform(numeric)
    clusters = KMeans(n_clusters=20, n_init=10, random_state=42).fit_predict(scaled)
    coordinates = PCA(n_components=2).fit_transform(scaled)
    return pd.DataFrame(
        {
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
            "title": sample["name"].astype(str).to_numpy(),
            "cluster": clusters.astype(str),
        }
    )


st.title("The data behind the recommendations", icon=":material/account_tree:")
st.caption(
    "Explore the Spotify catalogue, its audio features, and the steps that turn "
    "track data into similar-song suggestions."
)

try:
    tracks = load_analysis_dataset("data.csv")
    artist_genres = load_analysis_dataset("data_w_genres.csv")
    artist_summary = load_analysis_dataset("data_by_artist.csv")
    genre_data = load_analysis_dataset("data_by_genres.csv")
    year_data = load_analysis_dataset("data_by_year.csv")
except FileNotFoundError as error:
    st.error(str(error), icon=":material/error:")
    st.info("Download the required CSV files into `src/data/` as described in the README.")
    st.stop()

metric_columns = st.columns(3)
metric_columns[0].metric("Tracks", f"{len(tracks):,}", border=True)
metric_columns[1].metric(
    "Release years",
    f"{int(tracks['year'].min())}–{int(tracks['year'].max())}",
    border=True,
)
metric_columns[2].metric("Track fields", str(len(tracks.columns)), border=True)

st.header("Data processing workflow")
st.markdown(
    "The notebook explores the catalogue and its aggregates. The recommender "
    "then prepares a feature matrix and searches for close tracks."
)
st.mermaid_chart(
    """
    flowchart LR
        A["Spotify CSV datasets"] --> B["Clean track IDs and parse artists"]
        B --> C["Derive duration and decade"]
        C --> D["Impute and standardize numeric features"]
        D --> E["One-hot encode key and mode"]
        E --> F["Cosine nearest-neighbor index"]
        F --> G["Rank similar tracks"]
        B --> H["Explore year, decade and genre aggregates"]
        H --> I["K-means clusters"]
        I --> J["t-SNE genre map and PCA track map"]
    """,
    alt="Workflow from Spotify CSVs through feature preparation to nearest-neighbor recommendations and exploratory cluster diagrams",
)

st.header("Source datasets")
dataset_summary = pd.DataFrame(
    [
        {
            "Dataset": "Track catalogue",
            "File": "data.csv",
            "Rows": len(tracks),
            "Purpose": "Track metadata and audio features",
        },
        {
            "Dataset": "Artist genres",
            "File": "data_w_genres.csv",
            "Rows": len(artist_genres),
            "Purpose": "Artist-level genre labels",
        },
        {
            "Dataset": "Artist summary",
            "File": "data_by_artist.csv",
            "Rows": len(artist_summary),
            "Purpose": "Audio-feature averages by artist",
        },
        {
            "Dataset": "Genre summary",
            "File": "data_by_genres.csv",
            "Rows": len(genre_data),
            "Purpose": "Audio-feature averages by genre",
        },
        {
            "Dataset": "Year summary",
            "File": "data_by_year.csv",
            "Rows": len(year_data),
            "Purpose": "Audio-feature averages by release year",
        },
    ]
)
st.dataframe(
    dataset_summary,
    hide_index=True,
    alt="The five Spotify source files, row counts, and their roles in the project",
)

st.subheader("What the model uses")
feature_groups = pd.DataFrame(
    [
        {
            "Feature group": "Audio characteristics",
            "Examples": "Energy, danceability, tempo, valence",
            "Role": "Standardized numeric similarity features",
        },
        {
            "Feature group": "Track context",
            "Examples": "Duration and explicit flag",
            "Role": "Imputed and standardized numeric features",
        },
        {
            "Feature group": "Musical labels",
            "Examples": "Key and mode",
            "Role": "One-hot encoded categorical features",
        },
        {
            "Feature group": "Track identity",
            "Examples": "Title, artist, year, popularity and genre",
            "Role": "Display and evaluation only; not used in distance",
        },
    ]
)
st.dataframe(
    feature_groups,
    hide_index=True,
    alt="Feature groups and how each participates in model recommendations",
)
st.caption(
    "The catalogue has no listener ratings or listening histories, so recommendations "
    "are content-based rather than personalized."
)

st.header("Catalogue diagrams")
decades = (
    (tracks["year"].astype(int) // 10 * 10)
    .astype(str)
    .add("s")
    .value_counts()
    .sort_index()
    .rename_axis("decade")
    .reset_index(name="tracks")
)
st.bar_chart(
    decades,
    x="decade",
    y="tracks",
    alt="Track counts by decade, showing the distribution of recordings across the catalogue",
)

st.subheader("Audio features over time")
st.line_chart(
    year_data,
    x="year",
    y=_SOUND_FEATURES,
    alt="Average acousticness, danceability, energy, instrumentalness, liveness, and valence by year",
)

st.subheader("Audio profile of the most popular genres")
top_genres = genre_data.nlargest(10, "popularity")
st.bar_chart(
    top_genres,
    x="genres",
    y=_GENRE_FEATURES,
    alt="Average valence, energy, danceability, and acousticness for the ten most popular genres",
)

st.header("Cluster diagrams")
genre_column, song_column = st.columns(2)
with genre_column:
    st.subheader("Genre clusters (t-SNE)")
    st.caption(
        "Each point is a genre aggregate; colors show ten K-means groups. Nearby points "
        "have similar standardized feature profiles."
    )
    with st.spinner("Building the genre projection..."):
        genre_projection = build_genre_projection()
    st.scatter_chart(
        genre_projection,
        x="x",
        y="y",
        color="cluster",
        height=420,
        alt="t-SNE projection of genre aggregates colored by their K-means cluster",
    )

with song_column:
    st.subheader("Track clusters (PCA)")
    st.caption(
        f"K-means and PCA are shown for a deterministic sample of up to "
        f"{_SONG_SAMPLE_SIZE:,} tracks to keep the diagram responsive."
    )
    with st.spinner("Building the track projection..."):
        song_projection = build_song_projection()
    st.scatter_chart(
        song_projection,
        x="x",
        y="y",
        color="cluster",
        height=420,
        alt="PCA projection of sampled tracks colored by their K-means cluster",
    )
