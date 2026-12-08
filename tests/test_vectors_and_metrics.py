"""Teste pe date sintetice: verifică formulele fără model și fără date reale."""
import numpy as np

from lgv.books import make_fragments, strip_gutenberg
from lgv.embeddings import normalize
from lgv.methods import score_profile, score_va, text_va
from lgv.metrics import (alignment_matrix, coherence, delta, permutation_test,
                         precision_at_k, reciprocal_rank, relevance)
from lgv.vectors import genre_vectors, mood_vectors, profiles

GENRES = ["gotic", "aventura"]
MOODS = ["dark", "epic"]
PHI = {("gotic", "dark"), ("aventura", "epic")}


def synthetic(seed=0, n=200, dim=16):
    """Text și muzică în care 'gotic' și 'dark' împart aceeași direcție, la fel 'aventura' și 'epic'."""
    rng = np.random.default_rng(seed)
    axes = normalize(rng.normal(size=(2, dim)))
    genres = np.array(["gotic", "aventura"] * (n // 2))
    E_text = normalize(rng.normal(size=(n, dim)) * 0.5 + np.where(genres[:, None] == "gotic", axes[0], axes[1]))
    split = np.where(np.arange(n) < int(0.8 * n), "constructie", "test")
    tags = [{"dark"} if i % 2 == 0 else {"epic"} for i in range(n)]
    E_music = normalize(rng.normal(size=(n, dim)) * 0.5 + np.array([axes[0] if "dark" in t else axes[1] for t in tags]))
    return E_text, genres, split, E_music, tags


def test_fragments_and_header():
    raw = "header\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\nCHAPTER I\n" + "word " * 1000 + "\n*** END OF THE PROJECT"
    text = strip_gutenberg(raw)
    assert "CHAPTER" not in text and "header" not in text
    frags = make_fragments(text, n_words=55)
    assert all(len(f.split()) == 55 for f in frags)


def test_alignment_and_permutation():
    E_text, genres, split, E_music, tags = synthetic()
    d = genre_vectors(E_text, genres, split, GENRES)
    s = mood_vectors(E_music, tags, MOODS)
    C = alignment_matrix(d, s, GENRES, MOODS)
    assert C[0, 0] > C[0, 1] and C[1, 1] > C[1, 0]
    real, p, _ = permutation_test(E_music, tags, d, GENRES, MOODS, PHI, n=200)
    assert real == delta(C, GENRES, MOODS, PHI) and real > 0 and p < 0.05


def test_coherence_and_retrieval():
    E_text, genres, split, E_music, tags = synthetic()
    build = split == "constructie"
    d = genre_vectors(E_text, genres, split, GENRES)
    P_text = profiles(E_text, E_text[build].mean(0), d, GENRES)
    P_music = profiles(E_music, E_music.mean(0), d, GENRES)
    test = ~build
    assert coherence(P_text[test], genres[test], GENRES) > 0.9
    rel = relevance(genres[test], tags, PHI)
    scores = score_profile(P_text[test], P_music)
    assert precision_at_k(scores, rel).mean() > 0.7  # la întâmplare: 0,5
    assert reciprocal_rank(scores, rel).mean() > 0.7


def test_metrics_by_hand():
    scores = np.array([[0.9, 0.1, 0.5]])
    rel = np.array([[0.0, 1.0, 1.0]])
    assert np.isclose(precision_at_k(scores, rel, k=2)[0], 0.5)  # ordinea: 0, 2 → relevante: 0, 1
    assert np.isclose(reciprocal_rank(scores, rel)[0], 0.5)      # prima relevantă e pe locul 2


def test_method_a():
    lexicon = {"dark": (0.1, 0.7), "happy": (0.9, 0.6), "calm": (0.8, 0.1)}
    va = text_va(["the dark night", "a happy calm day"], lexicon)
    assert np.allclose(va[0], [0.1, 0.7])
    music = np.array([[0.1, 0.7], [0.85, 0.35]])
    scores = score_va(va, music)
    assert scores[0].argmax() == 0 and scores[1].argmax() == 1


def test_arithmetic_moves_towards_direction():
    from lgv.arithmetic import random_directions, shift_neighbors
    E_text, genres, split, E_music, tags = synthetic()
    d = genre_vectors(E_text, genres, split, GENRES)
    Ec = E_music - E_music.mean(0)
    push = d["gotic"] - d["aventura"]
    neigh = shift_neighbors(Ec, push, alphas=[0, 2], k=10)
    dark = np.array(["dark" in t for t in tags], dtype=float)
    assert dark[neigh[2]].mean() > dark[neigh[0]].mean()  # mai multe melodii „dark” după împingere
    R = random_directions(push, n=3)
    assert np.allclose(np.linalg.norm(R, axis=1), np.linalg.norm(push))


def test_check_title():
    from lgv.books import check_title
    assert check_title("Title: Around the World in Eighty Days\n", "Around the World in Eighty Days")[0]
    assert check_title("Title: The prisoner of Zenda\n", "The Prisoner of Zenda")[0]
    assert check_title("Title: Frankenstein; or, The modern Prometheus\n", "Frankenstein")[0]
    assert not check_title("Title: Emma\n", "Dracula")[0]


def test_text_long_averages_chunks():
    from lgv.embeddings import ClapEncoder

    class Fake(ClapEncoder):
        def __init__(self):
            pass

        def text(self, texts, batch_size=64):
            return normalize(np.array([[len(t.split()), 1.0] for t in texts]))

    E = Fake().text_long(["a " * 110, "b " * 55], n_words=55)
    assert E.shape == (2, 2)
    assert np.allclose(E[0], normalize(np.array([[55.0, 1.0]]))[0])  # media a două bucăți identice
