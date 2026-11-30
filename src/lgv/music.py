"""Descărcarea și încărcarea datelor muzicale: DEAM și MTG-Jamendo (subsetul de stări/teme)."""
import glob
import io
import os
import tarfile
import zipfile

import pandas as pd
import requests

DEAM_URLS = {
    "audio": "https://cvml.unige.ch/databases/DEAM/DEAM_audio.zip",          # ~1,3 GB
    "annotations": "https://cvml.unige.ch/databases/DEAM/DEAM_Annotations.zip",  # ~5 MB
}
JAMENDO_TAGS_URL = "https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/autotagging_moodtheme.tsv"
JAMENDO_TAR_URL = "https://cdn.freesound.org/mtg-jamendo/autotagging_moodtheme/audio-low/autotagging_moodtheme_audio-low-{part:02d}.tar"


def _download(url, path):
    if os.path.exists(path):
        return path
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    return path


# ---------------- DEAM ----------------

def download_deam(data_dir="data/deam"):
    os.makedirs(data_dir, exist_ok=True)
    for name, url in DEAM_URLS.items():
        zip_path = _download(url, os.path.join(data_dir, f"{name}.zip"))
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(data_dir)
        os.remove(zip_path)
    return data_dir


def load_deam(data_dir="data/deam"):
    """Tabel cu song_id, valence, arousal (media notelor pe toată melodia, scara 1–9) și calea audio."""
    files = sorted(glob.glob(os.path.join(data_dir, "**", "static_annotations_averaged_songs_*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError("Nu găsesc fișierele static_annotations_averaged_songs_*.csv în " + data_dir)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"valence_mean": "valence", "arousal_mean": "arousal"})[["song_id", "valence", "arousal"]]
    audio = {int(os.path.splitext(os.path.basename(p))[0]): p
             for p in glob.glob(os.path.join(data_dir, "**", "*.mp3"), recursive=True)}
    df["path"] = df.song_id.map(audio)
    return df.dropna(subset=["path"]).reset_index(drop=True)


# ---------------- MTG-Jamendo ----------------

def load_jamendo_tags(url=JAMENDO_TAGS_URL):
    """Tabel cu path (de forma '48/948.mp3') și tags (mulțime de stări, de ex. {'dark', 'epic'})."""
    text = requests.get(url, timeout=60).text.replace("\r", "")
    rows = []
    for line in text.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) < 6:
            continue
        tags = {t.split("---")[-1] for t in cols[5:] if t}
        rows.append({"track_id": cols[0], "path": cols[3], "tags": tags})
    return pd.DataFrame(rows)


def download_jamendo_parts(parts=(0, 1, 2), data_dir="data/jamendo"):
    """Descarcă și dezarhivează doar câteva din cele 100 de arhive (~460 MB fiecare, ~185 de melodii)."""
    os.makedirs(data_dir, exist_ok=True)
    for part in parts:
        tar_path = _download(JAMENDO_TAR_URL.format(part=part), os.path.join(data_dir, f"part-{part:02d}.tar"))
        with tarfile.open(tar_path) as tar:
            tar.extractall(data_dir)
        os.remove(tar_path)
    return data_dir


def load_jamendo(data_dir="data/jamendo"):
    """Etichetele, doar pentru melodiile descărcate. Arhivele 'audio-low' conțin fișiere '.low.mp3'."""
    tags = load_jamendo_tags()
    available = {}
    for p in glob.glob(os.path.join(data_dir, "**", "*.mp3"), recursive=True):
        rel = os.path.relpath(p, data_dir).replace(".low.mp3", ".mp3")
        available[rel] = p
    tags["file"] = tags.path.map(available)
    return tags.dropna(subset=["file"]).reset_index(drop=True)
