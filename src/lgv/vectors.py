"""Vectorii de gen, vectorii de stare și profilurile (Capitolul 4.2–4.3)."""
import numpy as np

from .embeddings import normalize


def direction(E, member_mask, base_mask=None):
    """d = media rândurilor din member_mask − media rândurilor din base_mask, normalizat."""
    member_mask = np.asarray(member_mask, dtype=bool)
    base_mask = np.ones(len(E), dtype=bool) if base_mask is None else np.asarray(base_mask, dtype=bool)
    if not member_mask.any():
        raise ValueError("Nicio intrare pentru această categorie.")
    return normalize(E[member_mask].mean(0) - E[base_mask].mean(0))


def genre_vectors(E_text, genres, split, genre_names):
    """Câte un vector pentru fiecare gen, folosind doar fragmentele de construcție."""
    genres, build = np.asarray(genres), np.asarray(split) == "constructie"
    return {g: direction(E_text, build & (genres == g), build) for g in genre_names}


def mood_vectors(E_music, tag_sets, mood_names):
    """Câte un vector pentru fiecare stare muzicală (o melodie poate avea mai multe stări)."""
    return {k: direction(E_music, [k in t for t in tag_sets]) for k in mood_names}


def profiles(E, mu, directions, names):
    """P(x) = (cos(e(x) − μ, d_g))_g pentru fiecare rând din E."""
    centered = normalize(E - mu)
    D = np.stack([directions[n] for n in names], axis=1)
    return centered @ D
