"""Scorurile metodelor de recomandare (Capitolul 4.4). Fiecare funcție întoarce o matrice
(număr de fragmente × număr de melodii) cu scorul σ(t, m)."""
import re

import numpy as np
import pandas as pd

from .embeddings import normalize


def score_profile(P_text, P_music):
    """Metoda B: cos între profilurile de gen."""
    return normalize(P_text) @ normalize(P_music).T


def score_direct(E_text, E_music):
    """Metoda D (control): cos între vectorii CLAP."""
    return normalize(E_text) @ normalize(E_music).T


def score_description(E_descriptions, E_music):
    """Metoda C: cos între vectorul descrierii scrise de LLM și melodie."""
    return normalize(E_descriptions) @ normalize(E_music).T


# ---------- Metoda A: valență și arousal ----------

def load_nrc_vad(path):
    """Citește lexiconul NRC VAD (v1 sau v2, separat prin tab). Întoarce {cuvânt: (valență, arousal)}."""
    df = pd.read_csv(path, sep="\t", header=0, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    word_col = df.columns[0]
    return {str(w).lower(): (float(v), float(a)) for w, v, a in zip(df[word_col], df["valence"], df["arousal"])}


def text_va(texts, lexicon):
    """VA(t): media valenței și arousalului cuvintelor din fragment care apar în lexicon."""
    out = []
    for t in texts:
        values = [lexicon[w] for w in re.findall(r"[a-z']+", t.lower()) if w in lexicon]
        out.append(np.mean(values, axis=0) if values else (np.nan, np.nan))
    return np.asarray(out, dtype=float)


def fit_va_regressor(E_deam, va_deam, cv=5):
    """Regresie ridge care estimează (valență, arousal) din vectorul audio CLAP.
    Întoarce modelul și corelația Pearson obținută prin validare încrucișată, pentru fiecare dimensiune."""
    from scipy.stats import pearsonr
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import cross_val_predict

    model = RidgeCV(alphas=np.logspace(-3, 3, 13))
    predicted = cross_val_predict(model, E_deam, va_deam, cv=cv)
    r = [pearsonr(predicted[:, j], va_deam[:, j])[0] for j in range(va_deam.shape[1])]
    return model.fit(E_deam, va_deam), r


def standardize(X, reference=None):
    reference = X if reference is None else reference
    return (X - np.nanmean(reference, 0)) / np.nanstd(reference, 0)


def score_va(va_text, va_music):
    """Metoda A: −distanța euclidiană în spațiul (valență, arousal), după standardizare."""
    a, b = standardize(va_text), standardize(va_music)
    return -np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
