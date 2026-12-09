# Vectori de gen literar

Proiect de cercetare: **Vectori de gen literar: transferul stilului între cărți și muzică prin aritmetică în spațiul conceptual**
Autor: Coșovanu Marius Gabriel

Proiectul verifică dacă genurile literare (gotic, aventură, romantic) și stările transmise de muzică (dark, epic, romantic etc.) au direcții comune într-un spațiu vectorial text–audio. Textele și melodiile sunt transformate în vectori cu modelul pre-antrenat LAION-CLAP; pentru fiecare gen se calculează o direcție (media fragmentelor genului − media tuturor fragmentelor), iar aceste direcții sunt comparate cu direcțiile stărilor muzicale.

## Structura

| Folder | Conținut |
| --- | --- |
| `src/lgv/` | codul: cărțile (`books.py`), vectorii CLAP (`embeddings.py`), datele muzicale (`music.py`), vectorii de gen (`vectors.py`), metodele de recomandare (`methods.py`), metricile și testele statistice (`metrics.py`) |
| `tests/` | teste pe date sintetice, care verifică formulele fără model și fără date reale |
| `notebooks/` | `studiu_de_caz.ipynb`, notebook-ul pentru Google Colab |
| `results/` | rezultatele studiului de caz |
| `docs/` | documentele laboratoarelor |

## Rulare

Notebook-ul este gândit pentru Google Colab (cu GPU):
[Deschide în Colab](https://colab.research.google.com/github/CosovanuGabi912/Literary-genre-vectors/blob/main/notebooks/studiu_de_caz.ipynb)

Testele pot fi rulate și local:

```bash
pip install --no-deps laion_clap
pip install -r requirements.txt
python -m pytest -q tests
```

## Date

| Date | Sursă | Folosire |
| --- | --- | --- |
| Cărți | [Project Gutenberg](https://www.gutenberg.org) (30 de cărți, 3 genuri × 10, autori diferiți; 8 de construcție + 2 de test pe gen) | vectorii de gen |
| DEAM | [cvml.unige.ch/databases/DEAM](https://cvml.unige.ch/databases/DEAM/) (licență necomercială) | pilotul (valență și arousal date de oameni) |
| MTG-Jamendo | [github.com/MTG/mtg-jamendo-dataset](https://github.com/MTG/mtg-jamendo-dataset), subsetul de stări/teme, 4 din cele 100 de arhive | vectorii de stare, E1, E3 |
| NRC VAD (opțional) | [saifmohammad.com/WebPages/nrc-vad.html](https://saifmohammad.com/WebPages/nrc-vad.html) (uz necomercial) | metoda A |

Datele nu sunt incluse în repository; notebook-ul le descarcă.
