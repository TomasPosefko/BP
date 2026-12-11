from pathlib import Path

BASE = Path(__file__).resolve().parent
SRC = BASE.parents[1]

DATA = SRC / "data/FraudSquad-Data/Amazon"
RESULTS = SRC / "results"

REAL_PATH = DATA / "amazon_real.csv"

SPAM_PATHS = {
    "llama3": DATA / "reviews_from_llama3_8b.csv",
    "qwen_72b": DATA / "reviews_from_qwen_72b.csv",
    "qwen_dsr1": DATA / "reviews_from_qwen_dsr1.csv",
}

COL = {
    "text": "reviewText",
    "rating": "star",
    "product": "product",
    "user": "user",
    "time": "reviewTime",
}

GENS = list(SPAM_PATHS)

SEED = 42
SEEDS = [42, 43, 44]
VAL_FRAC = 0.15
TEST_FRAC = 0.15

DEDUP_REAL = True
REAL_5STAR_ONLY = True
DROP_NO_TEXT = True
MAX_EMOJI = None

EQUAL_SPAM = True
LEN_QUANTILES = (0.01, 0.99)
TARGET_FPR = 0.01