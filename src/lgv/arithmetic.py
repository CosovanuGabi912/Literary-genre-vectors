"""Aritmetica vectorială (E2): „împingerea” unei melodii spre un gen și căutarea vecinilor."""
import numpy as np

from .embeddings import normalize


def shift_neighbors(E_centered, direction, alphas, k=10):
    """Pentru fiecare melodie de pornire m0 și fiecare α, calculează x_α = ẽ(m0) + α·direction
    și întoarce indicii celor k melodii cele mai apropiate (cos), fără melodia de pornire.
    Rezultat: dict α -> matrice (număr de melodii × k)."""
    E_n = normalize(E_centered)
    out = {}
    for alpha in alphas:
        X = normalize(E_centered + alpha * direction)
        S = X @ E_n.T
        np.fill_diagonal(S, -np.inf)  # nu ne întoarcem la melodia de pornire
        out[alpha] = np.argsort(-S, axis=1)[:, :k]
    return out


def random_directions(like, n=20, seed=0):
    """n direcții aleatoare cu aceeași lungime ca vectorul `like` (pentru condiția de control)."""
    rng = np.random.default_rng(seed)
    R = normalize(rng.normal(size=(n, len(like))))
    return R * np.linalg.norm(like)
