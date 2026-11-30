"""Metricile și testele statistice (Capitolul 4.5)."""
import numpy as np

from .vectors import mood_vectors


def relevance(text_genres, tag_sets, phi):
    """rel[i, j] = 1 dacă melodia j are o etichetă care corespunde genului fragmentului i."""
    return np.array([[any((g, k) in phi for k in tags) for tags in tag_sets] for g in text_genres], dtype=float)


def precision_at_k(scores, rel, k=5):
    """P@k pentru fiecare fragment."""
    top = np.argsort(-scores, axis=1)[:, :k]
    return np.take_along_axis(rel, top, axis=1).mean(1)


def reciprocal_rank(scores, rel):
    """1 / poziția primei melodii relevante, pentru fiecare fragment (0 dacă nu există)."""
    ranked = np.take_along_axis(rel, np.argsort(-scores, axis=1), axis=1)
    first = ranked.argmax(1)
    return np.where(ranked.max(1) > 0, 1.0 / (first + 1), 0.0)


def alignment_matrix(genre_vecs, mood_vecs, genre_names, mood_names):
    """C[g, k] = cos(d_g, s_k)."""
    return np.array([[genre_vecs[g] @ mood_vecs[k] for k in mood_names] for g in genre_names])


def delta(C, genre_names, mood_names, phi):
    """Δ = media celulelor potrivite − media celulelor nepotrivite."""
    mask = np.array([[(g, k) in phi for k in mood_names] for g in genre_names])
    return C[mask].mean() - C[~mask].mean()


def permutation_test(E_music, tag_sets, genre_vecs, genre_names, mood_names, phi, n=1000, seed=0):
    """Amestecă etichetele între melodii de n ori și compară Δ real cu Δ obținut la întâmplare."""
    rng = np.random.default_rng(seed)
    tag_sets = list(tag_sets)
    real = delta(alignment_matrix(genre_vecs, mood_vectors(E_music, tag_sets, mood_names), genre_names, mood_names),
                 genre_names, mood_names, phi)
    null = []
    for _ in range(n):
        shuffled = [tag_sets[i] for i in rng.permutation(len(tag_sets))]
        C = alignment_matrix(genre_vecs, mood_vectors(E_music, shuffled, mood_names), genre_names, mood_names)
        null.append(delta(C, genre_names, mood_names, phi))
    null = np.array(null)
    p = (1 + (null >= real).sum()) / (n + 1)
    return real, p, null


def coherence(P_text, true_genres, genre_names):
    """Proporția fragmentelor pentru care genul cu proiecția cea mai mare este genul corect."""
    predicted = np.asarray(genre_names)[P_text.argmax(1)]
    return (predicted == np.asarray(true_genres)).mean()
