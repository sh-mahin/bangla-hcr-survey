"""Reproduction of FusionNet (Hossen & Ullah, Informatica 49, 2025, 787-800).

Task: classify handwritten Bangla digits (10 classes).
Idea of the paper: image features -> KNN guesses the digit -> that guess is added
as one more input column -> a small MLP makes the final decision.

The authors' code: https://github.com/A-H-Sumon/FusionNet (NumtaDbFusionNet.ipynb)

Two things differ between the paper's text and that notebook, so both are options:
  --features hoglbp   HOG + LBP features, as the paper describes
  --features cnn      features from a small trained CNN, as the NumtaDB notebook does
  --knn-column label  training rows get their TRUE label as the extra column (notebook)
  --knn-column oof    training rows get a real KNN prediction, made by a KNN that did
                      not see that row (our correction, "out of fold")
  --knn-column none   no extra column at all, to see what the KNN step adds
Test rows always get a real KNN prediction.
"""
import argparse, csv, glob, json, os, sys, time

import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import hog, local_binary_pattern
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras
from keras import layers

# Best values the authors found with Optuna for NumtaDB (paper and notebook agree).
KNN = dict(n_neighbors=11, metric="manhattan", weights="distance")
UNITS, DROPOUTS, LEARNING_RATE = (448, 192, 96), (0.20620684548655685, 0.26974363235620696), 0.0009812196802585188


# ---------------------------------------------------------------- data
def preprocess(gray):
    """Otsu threshold to black/white, then shrink to 28x28 with values in [0, 1]."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.resize(binary, (28, 28), interpolation=cv2.INTER_AREA) / 255.0


def load_numtadb(root):
    """NumtaDB has training-a ... training-e: a CSV of labels and a folder of PNGs each."""
    paths, labels = [], []
    csv_files = sorted(glob.glob(os.path.join(root, "**", "training-*.csv"), recursive=True))
    if not csv_files:
        sys.exit(f"No training-*.csv found under {root}. Is NumtaDB attached?")
    for csv_file in csv_files:
        name = os.path.basename(csv_file)[:-4]
        # On Kaggle the images can be one level deeper: training-a/training-a/x.png
        base = os.path.dirname(csv_file)
        folder = next((f for f in (os.path.join(base, name, name), os.path.join(base, name))
                       if glob.glob(os.path.join(f, "*.png"))), None)
        if folder is None:
            sys.exit(f"No PNG folder found for {csv_file}")
        with open(csv_file, newline="") as f:
            for row in csv.DictReader(f):
                paths.append(os.path.join(folder, row["filename"]))
                labels.append(int(row["digit"]))

    def read(path):
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(path)
        return preprocess(gray)

    images = Parallel(n_jobs=-1, prefer="threads")(delayed(read)(p) for p in paths)
    return np.array(images, dtype="float32"), np.array(labels)


def load_npz(files):
    """Small public test set: CMATERdb 3.1.1 digits as .npz (keys: images, labels)."""
    images, labels = [], []
    for name in files:
        with np.load(name) as part:
            images += [preprocess(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY)) for i in part["images"]]
            labels += part["labels"].tolist()
    return np.array(images, dtype="float32"), np.array(labels)


def saved_or_compute(path, compute):
    """Load an array from path if it is there, otherwise compute it and save it."""
    if path and os.path.exists(path):
        print("loaded from", path)
        return np.load(path)
    array = compute()
    if path:
        np.save(path + ".part.npy", array)
        os.replace(path + ".part.npy", path)
    return array


# ---------------------------------------------------------------- features
def hog_lbp(image):
    """HOG = directions of strokes (1296 numbers). LBP = histogram of local texture (9)."""
    shape = hog(image, pixels_per_cell=(4, 4), cells_per_block=(2, 2), feature_vector=True)
    codes = local_binary_pattern(image, P=8, R=1, method="uniform")
    texture = np.histogram(codes, bins=np.arange(0, 10))[0].astype("float")
    return np.hstack([shape, texture / texture.sum()])


def hoglbp_features(x_train, x_test):
    run = lambda x: np.array(Parallel(n_jobs=-1)(delayed(hog_lbp)(i) for i in x))
    return run(x_train), run(x_test)


def cnn_features(x_train, y_train, x_test, y_test):
    """The notebook's feature extractor: train a small CNN, keep its 128-unit layer."""
    inputs = keras.Input((28, 28, 1))
    x = layers.Conv2D(32, 3, activation="relu")(inputs)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(64, 3, activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Flatten()(x)
    features = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(10, activation="softmax")(features)
    model = keras.Model(inputs, outputs)
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train[..., None], y_train, epochs=10, batch_size=64, validation_split=0.2, verbose=2)
    cnn_alone = accuracy_score(y_test, model.predict(x_test[..., None], verbose=0).argmax(1))
    extractor = keras.Model(inputs, features)
    return (extractor.predict(x_train[..., None], verbose=0),
            extractor.predict(x_test[..., None], verbose=0), cnn_alone)


# ---------------------------------------------------------------- classifier
def build_mlp(n_inputs):
    return keras.Sequential([
        keras.Input((n_inputs,)),
        layers.Dense(UNITS[0], activation="selu"), layers.BatchNormalization(), layers.Dropout(DROPOUTS[0]),
        layers.Dense(UNITS[1], activation="selu"), layers.BatchNormalization(), layers.Dropout(DROPOUTS[1]),
        layers.Dense(UNITS[2], activation="selu"), layers.BatchNormalization(),
        layers.Dense(10, activation="softmax"),
    ])


def train_mlp(x, y, x_val, y_val, epochs):
    model = build_mlp(x.shape[1])
    model.compile(keras.optimizers.Adam(LEARNING_RATE), "sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        x, y, validation_data=(x_val, y_val), epochs=epochs, batch_size=64, verbose=2,
        callbacks=[keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)])
    return model, history.history


# ---------------------------------------------------------------- experiment
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--numtadb", help="folder that contains NumtaDB (training-a.csv, ...)")
    ap.add_argument("--npz", nargs="+", help="CMATERdb 3.1.1 .npz files (small extra test)")
    ap.add_argument("--features", choices=["cnn", "hoglbp"], required=True)
    ap.add_argument("--knn-column", choices=["label", "oof", "none"], required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--limit", type=int, help="use only this many images")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", help="folder for prepared images and slow KNN results, so later runs reuse them")
    args = ap.parse_args()
    if bool(args.numtadb) == bool(args.npz):
        ap.error("give exactly one of --numtadb or --npz")
    keras.utils.set_random_seed(args.seed)
    start = time.time()

    images_file = os.path.join(args.cache, "numtadb_28x28.npz") if args.cache else None
    if images_file and os.path.exists(images_file):
        with np.load(images_file) as saved:
            images, labels = saved["images"], saved["labels"]
    else:
        images, labels = load_numtadb(args.numtadb) if args.numtadb else load_npz(args.npz)
        if images_file:
            np.savez_compressed(images_file + ".part.npz", images=images, labels=labels)
            os.replace(images_file + ".part.npz", images_file)
    if args.limit and args.limit < len(labels):
        images, _, labels, _ = train_test_split(images, labels, train_size=args.limit,
                                                random_state=args.seed, stratify=labels)
    x_train, x_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.2, random_state=42, stratify=labels)
    print(f"images: {len(labels)}  train: {len(y_train)}  test: {len(y_test)}")

    # Step 1: features, scaled to mean 0 and standard deviation 1
    result = {"features": args.features, "knn_column": args.knn_column, "seed": args.seed,
              "dataset": "NumtaDB" if args.numtadb else "CMATERdb 3.1.1",
              "epochs": args.epochs, "n_train": len(y_train), "n_test": len(y_test)}
    if args.features == "cnn":
        f_train, f_test, result["cnn_alone_test_accuracy"] = cnn_features(x_train, y_train, x_test, y_test)
    else:
        f_train, f_test = hoglbp_features(x_train, x_test)
    scaler = StandardScaler().fit(f_train)
    f_train, f_test = scaler.transform(f_train), scaler.transform(f_test)

    # Step 2: KNN guess for the test rows. HOG + LBP features are the same in every run,
    # so their slow KNN results can be reused. CNN features change with each training.
    reuse = args.cache and args.features == "hoglbp" and not args.limit
    file = lambda name: os.path.join(args.cache, name) if reuse else None
    knn = KNeighborsClassifier(n_jobs=-1, **KNN).fit(f_train, y_train)
    knn_test = saved_or_compute(file("hoglbp_knn_test.npy"), lambda: knn.predict(f_test))
    result["knn_alone_test_accuracy"] = accuracy_score(y_test, knn_test)
    print("KNN alone, test accuracy:", round(result["knn_alone_test_accuracy"], 4), flush=True)

    # Step 3: the extra input column for the training rows
    if args.knn_column == "none":
        z_train, z_test = f_train, f_test
    else:
        if args.knn_column == "label":
            column = y_train
        else:
            column = saved_or_compute(file("hoglbp_knn_train.npy"), lambda: cross_val_predict(
                KNeighborsClassifier(n_jobs=-1, **KNN), f_train, y_train,
                cv=StratifiedKFold(5, shuffle=True, random_state=0)))
        z_train = np.hstack([f_train, column.reshape(-1, 1)])
        z_test = np.hstack([f_test, knn_test.reshape(-1, 1)])

    # Step 4: 5-fold cross-validation of the MLP
    folds, history_rows = [], []
    for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(z_train, y_train), 1):
        print(f"--- fold {fold}", flush=True)
        model, history = train_mlp(z_train[tr], y_train[tr], z_train[va], y_train[va], args.epochs)
        folds.append(accuracy_score(y_train[va], model.predict(z_train[va], verbose=0).argmax(1)))
        print(f"fold {fold} accuracy: {folds[-1]:.4f}", flush=True)
        for e in range(args.epochs):
            history_rows.append([fold, e + 1] + [history[k][e] for k in ("loss", "accuracy", "val_loss", "val_accuracy")])

    # Step 5: test accuracy. Like the notebook, this uses the model from the last fold.
    pred = model.predict(z_test, verbose=0).argmax(1)
    result.update(cv_folds=folds, cv_mean=float(np.mean(folds)), cv_std=float(np.std(folds)),
                  test_accuracy=accuracy_score(y_test, pred), test_macro_f1=f1_score(y_test, pred, average="macro"),
                  final_equals_knn_guess=float(np.mean(pred == knn_test)), minutes=(time.time() - start) / 60)
    print(classification_report(y_test, pred, digits=4))
    print("confusion matrix\n", confusion_matrix(y_test, pred))
    print(json.dumps(result, indent=2))

    name = f"{'numtadb' if args.numtadb else 'cmaterdb'}_{args.features}_{args.knn_column}_seed{args.seed}"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, name + ".json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(args.out, name + "_history.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["fold", "epoch", "loss", "accuracy", "val_loss", "val_accuracy"]] + history_rows)


if __name__ == "__main__":
    main()
