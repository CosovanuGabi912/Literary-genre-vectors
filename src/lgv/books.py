"""Descărcarea cărților de pe Project Gutenberg și împărțirea lor în fragmente."""
import re
import random

import pandas as pd
import requests

# Zece cărți pe gen, toate de autori diferiți. Ultimele două din fiecare gen sunt folosite la test (8+2, adică 80/20).
BOOKS = {
    "gotic": [
        (345, "Dracula"),
        (84, "Frankenstein"),
        (696, "The Castle of Otranto"),
        (601, "The Monk"),
        (3268, "The Mysteries of Udolpho"),
        (174, "The Picture of Dorian Gray"),
        (209, "The Turn of the Screw"),
        (175, "The Phantom of the Opera"),
        (10007, "Carmilla"),
        (5164, "The Beetle"),
    ],
    "aventura": [
        (120, "Treasure Island"),
        (103, "Around the World in Eighty Days"),
        (2166, "King Solomon's Mines"),
        (95, "The Prisoner of Zenda"),
        (1257, "The Three Musketeers"),
        (940, "The Last of the Mohicans"),
        (78, "Tarzan of the Apes"),
        (1965, "Captain Blood"),
        (139, "The Lost World"),
        (558, "The Thirty-Nine Steps"),
    ],
    "romantic": [
        (1342, "Pride and Prejudice"),
        (4276, "North and South"),
        (2641, "A Room with a View"),
        (16389, "The Enchanted April"),
        (1260, "Jane Eyre"),
        (6053, "Evelina"),
        (541, "The Age of Innocence"),
        (157, "Daddy-Long-Legs"),
        (107, "Far from the Madding Crowd"),
        (67979, "The Blue Castle"),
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
    def simplify(title):
        title = title.lower().strip()
        return title[4:] if title.startswith("the ") else title  # doar „The” de la început

    return simplify(expected_title)[:12] in simplify(found), found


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


def build_corpus(books=BOOKS, n_words=55, max_per_book=300, n_test_books=N_TEST_BOOKS, seed=0, verbose=True,
                 chunks_per_fragment=1):
    """Descarcă toate cărțile și întoarce un tabel cu coloanele: gen, carte, split, text.
    Împărțirea construcție/test se face pe cărți, nu pe fragmente.
    Un fragment are n_words * chunks_per_fragment cuvinte (de exemplu 55 × 5 = 275); vectorul lui
    se calculează ca media vectorilor bucăților de câte n_words cuvinte (vezi ClapEncoder.text_long)."""
    rng = random.Random(seed)
    rows = []
    for genre, items in books.items():
        test_ids = {book_id for book_id, _ in items[-n_test_books:]}
        for book_id, title in items:
            raw = download_book(book_id)
            ok, found = check_title(raw, title)
            if verbose:
                print(f"[{'ok' if ok else 'VERIFICĂ'}] {book_id}: așteptat '{title}', găsit '{found}'")
            fragments = make_fragments(strip_gutenberg(raw), n_words=n_words * chunks_per_fragment)
            if len(fragments) > max_per_book:
                fragments = rng.sample(fragments, max_per_book)
            split = "test" if book_id in test_ids else "constructie"
            rows += [{"gen": genre, "carte": title, "split": split, "text": f} for f in fragments]
    return pd.DataFrame(rows)
