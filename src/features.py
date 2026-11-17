"""Step 3: two feature views. Sparse TF-IDF (word 1-2grams + char 3-5grams) and dense sentence embeddings."""
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_union

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "data" / "processed"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def tfidf_features():
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True, dtype=np.float32),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=200_000,
                        sublinear_tf=True, dtype=np.float32),
    )


_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMB_MODEL, device="cpu")
    return _embedder


def embed(texts, cache_name=None, batch_size=128):
    """Embed texts; cache to data/processed/<cache_name>_emb.npy when a name is given."""
    if cache_name:
        path = EMB_DIR / f"{cache_name}_emb.npy"
        if path.exists():
            return np.load(path)
    X = get_embedder().encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                              show_progress_bar=True, convert_to_numpy=True)
    if cache_name:
        np.save(path, X)
    return X
