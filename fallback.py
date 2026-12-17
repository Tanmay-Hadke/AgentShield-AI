from core import *
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def fit(records=None):
    d = rows("data/train.jsonl") if records is None else records
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    x = vec.fit_transform(map(features, d))
    m = LogisticRegression(C=12, class_weight="balanced").fit(
        x, [cats.index(r["expected_output"]["category"]) for r in d]
    )
    np.savez_compressed(
        "models/cpu.npz",
        words=vec.get_feature_names_out().astype(str),
        idf=vec.idf_,
        w=m.coef_,
        b=m.intercept_,
    )


def load():
    z = np.load("models/cpu.npz")
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        vocabulary=dict(zip(z["words"], range(len(z["words"])))),
    )
    vec.idf_ = z["idf"]
    w, b = z["w"], z["b"]
    return lambda r: output(int((vec.transform([features(r)]) @ w.T + b).argmax()))


if __name__ == "__main__":
    fit()
