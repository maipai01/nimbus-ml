"""Train the cloudy-vs-rain_cloud SVM (OpenCV ml) on CCSN images that are NOT in the test set.

    python train_cloud.py dataset_raw/ccsn.parquet --test dataset --per-class 450 --seed 1

- excludes every CCSN index that appears in dataset/*/ccsn_*.jpg (the held-out test set)
- features: nimbus_ml/features.py  (colour + texture, 50 dims), z-score scaled
- RBF SVM with OpenCV trainAuto (internal 10-fold grid search for C / gamma)
- reports 5-fold cross-validation accuracy on the training pool
- Platt-style sigmoid maps the raw SVM margin to rain probability
Writes nimbus_ml/models/cloud_svm.xml + cloud_svm.json
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from nimbus_ml import features
from prepare_ccsn import MAP, NAMES


def make_svm():
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    return svm


def fit_sigmoid(raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Logistic regression p = sigmoid(a*raw + b) by gradient descent."""
    a, b = -1.0, 0.0
    for _ in range(3000):
        z = np.clip(a * raw + b, -30, 30)
        p = 1 / (1 + np.exp(-z))
        a -= 0.05 * float(((p - y) * raw).mean())
        b -= 0.05 * float((p - y).mean())
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--test", default="dataset")
    ap.add_argument("--per-class", type=int, default=450)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    held_out = {int(f.split("_")[2][:4]) for d in ("cloudy", "rain_cloud")
                for f in os.listdir(Path(args.test) / d) if f.startswith("ccsn_")}
    t = pq.read_table(args.parquet)
    imgs, labels = t.column("image").to_pylist(), t.column("label").to_pylist()
    rng = random.Random(args.seed)
    X, y = [], []
    t0 = time.time()
    for cls_id, cls in enumerate(["cloudy", "rain_cloud"]):
        pool = [i for i, l in enumerate(labels) if NAMES[l] in MAP[cls] and i not in held_out]
        chosen = rng.sample(pool, min(args.per_class, len(pool)))
        for i in chosen:
            img = cv2.imdecode(np.frombuffer(imgs[i]["bytes"], np.uint8), cv2.IMREAD_COLOR)
            X.append(features.extract(img, 1.0))
            y.append(cls_id)
        print(f"{cls}: {len(chosen)} training images (pool {len(pool)}, held-out test excluded: {len(held_out)})")
    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.int32)
    print(f"features {X.shape} in {time.time() - t0:.1f}s")

    mean, std = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mean) / std

    # 5-fold CV (with the hyper-parameters trainAuto picks on each fold)
    idx = np.arange(len(y))
    np.random.default_rng(args.seed).shuffle(idx)
    folds = np.array_split(idx, 5)
    accs = []
    for k in range(5):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        s = make_svm()
        s.trainAuto(np.ascontiguousarray(Xs[tr]), cv2.ml.ROW_SAMPLE, np.ascontiguousarray(y[tr]), kFold=5)
        pred = s.predict(Xs[te])[1].ravel().astype(int)
        accs.append(float((pred == y[te]).mean()))
    print("5-fold CV accuracy: %.3f ± %.3f  %s" % (np.mean(accs), np.std(accs), [round(a, 3) for a in accs]))

    svm = make_svm()
    svm.trainAuto(Xs, cv2.ml.ROW_SAMPLE, y, kFold=10)
    raw = svm.predict(Xs, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1].ravel()
    a, b = fit_sigmoid(raw, y.astype(np.float64))
    p = 1 / (1 + np.exp(-(a * raw + b)))
    print("train accuracy %.3f | C=%.3g gamma=%.3g | sigmoid a=%.3f b=%.3f" %
          (float(((p >= 0.5) == y).mean()), svm.getC(), svm.getGamma(), a, b))

    out = Path("nimbus_ml/models")
    out.mkdir(parents=True, exist_ok=True)
    svm.save(str(out / "cloud_svm.xml"))
    (out / "cloud_svm.json").write_text(json.dumps({
        "mean": mean.tolist(), "std": std.tolist(), "a": a, "b": b, "classes": ["cloudy", "rain_cloud"],
        "train_images": int(len(y)), "cv_accuracy": round(float(np.mean(accs)), 4),
        "dataset": "CCSN (Zhang et al. 2018), HF aduuuuuu/CCSN, MIT", "seed": args.seed}, indent=1))
    print("saved", out / "cloud_svm.xml")


if __name__ == "__main__":
    main()
