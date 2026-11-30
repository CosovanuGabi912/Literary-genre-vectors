"""Descărcarea cărților de pe Project Gutenberg și împărțirea lor în fragmente."""
import re
import random

import pandas as pd
import requests

# Cinci cărți pe gen, toate de autori diferiți. Ultimele două din fiecare gen sunt folosite la test.
BOOKS = {
    "gotic": [
        (345, "Dracula"),
        (84, "Frankenstein"),
        (696, "The Castle of Otranto"),
        (601, "The Monk"),
        (10007, "Carmilla"),
    ],
    "aventura": [
        (120, "Treasure Island"),
        (103, "Around the World in Eighty Days"),
        (2166, "King Solomon's Mines"),
        (95, "The Prisoner of Zenda"),
        (139, "The Lost World"),
    ],
    "romantic": [
        (1342, "Pride and Prejudice"),
        (4276, "North and South"),
        (2641, "A Room with a View"),
        (16389, "The Enchanted April"),
        (107, "Far from the Madding Crowd"),
    ],
}
N_TEST_BOOKS = 2

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"


def download_book(book_id):
    """Descarcă textul brut al unei cărți."""
    response = requests.get(GUTENBERG_URL.format(id=book_id), timeout=60)
    response.raise_for_status()
    return response.text


def check_title(raw_text, expected_title):
    """Verifică dacă titlul din antetul Gutenberg conține titlul așteptat."""
    match = re.search(r"^Title:\s*(.+)$", raw_text, flags=re.MULTILINE)
    found = match.group(1).strip() if match else ""
    key = expected_title.lower().replace("the ", "")[:12]
    return key in found.lower(), found


def strip_gutenberg(raw_text):
    """Păstrează doar textul cărții, fără antetul și finalul Project Gutenberg."""
    start = re.search(r"\*\*\*\s*START OF.*?\*\*\*", raw_text)
    end = re.search(r"\*\*\*\s*END OF", raw_text)
    body = raw_text[start.end() if start else 0: end.start() if end else len(raw_text)]
    lines = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # Sărim peste titluri de capitole și alte rânduri scurte scrise cu majuscule.
        if len(stripped.split()) < 6 and (stripped.isupper() or stripped.lower().startswith("chapter")):
            continue
        lines.append(stripped)
    return " ".join(lines)


def make_fragments(text, n_words=55, skip_fraction=0.02):
    """Împarte textul în fragmente de n_words cuvinte. Sare peste începutul și finalul cărții
    (prefețe, cuprinsuri, note)."""
    words = text.split()
    skip = int(len(words) * skip_fraction)
    words = words[skip: len(words) - skip]
    return [" ".join(words[i:i + n_words]) for i in range(0, len(words) - n_words + 1, n_words)]


def build_corpus(books=BOOKS, n_words=55, max_per_book=300, n_test_books=N_TEST_BOOKS, seed=0, verbose=True):
    """Descarcă toate cărțile și întoarce un tabel cu coloanele: gen, carte, split, text.
    Împărțirea construcție/test se face pe cărți, nu pe fragmente."""
    rng = random.Random(seed)
    rows = []
    for genre, items in books.items():
        test_ids = {book_id for book_id, _ in items[-n_test_books:]}
        for book_id, title in items:
            raw = download_book(book_id)
            ok, found = check_title(raw, title)
            if verbose:
                print(f"[{'ok' if ok else 'VERIFICĂ'}] {book_id}: așteptat '{title}', găsit '{found}'")
            fragments = make_fragments(strip_gutenberg(raw), n_words=n_words)
            if len(fragments) > max_per_book:
                fragments = rng.sample(fragments, max_per_book)
            split = "test" if book_id in test_ids else "constructie"
            rows += [{"gen": genre, "carte": title, "split": split, "text": f} for f in fragments]
    return pd.DataFrame(rows)
