
import re
import numpy as np
import pandas as pd

from config import (
    REAL_PATH, SPAM_PATHS, COL,
    DEDUP_REAL, REAL_5STAR_ONLY,
    DROP_NO_TEXT, MAX_EMOJI,
    VAL_FRAC, TEST_FRAC, SEED
)

txt = COL["text"]
rat = COL["rating"]
prod = COL["product"]

EMOJI_RE = re.compile(
    "[\U0001F1E6-\U0001F1FF"
    "\U0001F300-\U0001FAFF"
    "\u2600-\u27BF\u2B00-\u2BFF]"
)

JOINERS_RE = re.compile("[\uFE0F\u200D]")


# Načítanie dát
def load_data():
    real = pd.read_csv(REAL_PATH)
    spam = {}

    for name, path in SPAM_PATHS.items():
        spam[name] = pd.read_csv(path)

    return real, spam


# Počet emoji v texte
def emoji_count(t):
    return len(EMOJI_RE.findall(t))


# Kontrola, či recenzia obsahuje text
def has_no_text(t):
    rest = JOINERS_RE.sub("", EMOJI_RE.sub("", t))
    return re.search(r"\w", rest) is None


# Filtrovanie recenzií podľa textu
def apply_text_filters(d):
    if DROP_NO_TEXT:
        d = d[~d[txt].astype(str).map(has_no_text)]

    if MAX_EMOJI is not None:
        d = d[d[txt].astype(str).map(emoji_count) <= MAX_EMOJI]

    return d


# Čistenie datasetu
def clean_data(real, spam, text_filters=True):
    real = real.dropna(subset=[txt])

    if DEDUP_REAL:
        real = real.drop_duplicates(subset=[txt])

    if REAL_5STAR_ONLY:
        real = real[real[rat] >= 5]

    if text_filters:
        real = apply_text_filters(real)

    real = real.reset_index(drop=True)

    spam_clean = {}

    for name, d in spam.items():
        d = d.dropna(subset=[txt])

        if text_filters:
            d = apply_text_filters(d)

        spam_clean[name] = d.reset_index(drop=True)

    return real, spam_clean


# Rozdelenie produktov na train, val a test
def split_map(real, spam, seed=SEED):
    rng = np.random.default_rng(seed)

    spam_prods = set()

    for d in spam.values():
        spam_prods.update(d[prod])

    other_prods = set(real[prod]) - spam_prods

    m = {}

    for prods in (spam_prods, other_prods):
        p = np.array(sorted(prods))
        rng.shuffle(p)

        n = len(p)
        nt = int(n * TEST_FRAC)
        nv = int(n * VAL_FRAC)

        for x in p[:nt]:
            m[x] = "test"

        for x in p[nt:nt + nv]:
            m[x] = "val"

        for x in p[nt + nv:]:
            m[x] = "train"

    return m


# Priradenie recenzií do jednotlivých častí
def split_data(real, spam, seed=SEED):
    m = split_map(real, spam, seed)

    real = real.copy()
    real["split"] = real[prod].map(m)

    spam_split = {}

    for name, d in spam.items():
        d = d.copy()
        d["split"] = d[prod].map(m)
        spam_split[name] = d

    return real, spam_split

import html
import unicodedata

BR_RE = re.compile(r"(?i)<br\s*/?>")
TAG_RE = re.compile(
    r"(?i)</?(?:p|a|b|i|u|div|span|strong|em)\b[^>]*>"
)

TRANS = str.maketrans({
    "’": "'",
    "‘": "'",
    "“": '"',
    "”": '"',
    "—": "-",
    "–": "-"
})


# Normalizácia textu
def normalize(s):
    s = html.unescape(str(s))
    s = BR_RE.sub(" ", s)
    s = TAG_RE.sub(" ", s)
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(TRANS)
    s = re.sub(r"\s+", " ", s).strip()

    return s


# Príprava normalizovaného textu
def prepare_text(real, spam):
    for d in [real, *spam.values()]:
        d["text_raw"] = d[txt].astype(str)
        d["text_norm"] = d["text_raw"].map(normalize)
        d["n_words"] = d["text_norm"].str.split().str.len()

    return real, spam

# Pásmo dĺžok podľa trénovacích dát
def get_length_range(spam, gens):
    from config import LEN_QUANTILES

    lengths = []

    for g in gens:
        d = spam[g]
        lengths.append(d[d["split"] == "train"]["n_words"])

    lengths = pd.concat(lengths)

    lo, hi = lengths.quantile(list(LEN_QUANTILES))

    return int(round(lo)), int(round(hi))