"""Reproduction of VashaNet (Raquib et al., Machine Learning with Applications 17, 2024, 100568).

Task: classify the 50 basic Bangla handwritten characters with a plain CNN.
The authors published no code, so the network is rebuilt from Table 3 of the paper.
"""
import argparse, csv, hashlib, json, os, sys, time

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras
from keras import layers


# ---------------------------------------------------------------- data
def preprocess(gray, size):
    """Paper's steps for one character: blur, thicken strokes, crop to the ink, resize.

    Skew correction and grid-line removal are left out: they are for whole scanned
    pages, and BanglaLekha-Isolated images are already cut into single characters.
    """
    if gray.mean() > 127:                       # make ink bright on a dark background
        gray = 255 - gray
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.dilate(gray, np.ones((3, 3), np.uint8))
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    points = cv2.findNonZero(ink)
    if points is not None:
        x, y, w, h = cv2.boundingRect(points)
        gray = gray[y:y + h, x:x + w]
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def find_class_roots(root):
    """Find every folder that holds the class folders 1, 2, 3, ... Some copies of the
    dataset on Kaggle are split into train/ and test/, so there can be more than one."""
    wanted = {str(i) for i in range(1, 51)}
    roots = [folder for folder, subfolders, _ in os.walk(root) if wanted <= set(subfolders)]
    if not roots:
        sys.exit(f"No folder with class folders 1..50 found under {root}")
    return sorted(roots)


def load_images(root, per_class, size, seed):
    """BanglaLekha-Isolated: folders 1-50 are the basic characters (51-84 are not used)."""
    roots = find_class_roots(root)
    rng = np.random.default_rng(seed)
    images, labels, seen, unreadable, repeated = [], [], set(), 0, 0
    for c in range(1, 51):
        files = sorted(os.path.join(r, str(c), n) for r in roots for n in os.listdir(os.path.join(r, str(c)))
                       if n.lower().endswith((".png", ".jpg", ".bmp")))
        rng.shuffle(files)
        kept = 0
        for path in files:
            if per_class and kept == per_class:
                break
            with open(path, "rb") as f:
                data = f.read()
            # The same file twice could land in both train and test, so keep one copy
            key = hashlib.md5(data).digest()
            if key in seen:
                repeated += 1
                continue
            seen.add(key)
            gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
            if gray is None:
                unreadable += 1
                continue
            images.append(preprocess(gray, size))
            labels.append(c - 1)
            kept += 1
        if per_class and kept < per_class:
            print(f"warning: class {c} has only {kept} images")
    print(f"loaded {len(labels)} images from {roots}")
    print(f"skipped {unreadable} unreadable and {repeated} repeated files")
    return np.array(images, dtype="uint8"), np.array(labels)


class Batches(keras.utils.PyDataset):
    """Feeds the network: grey -> 3 equal channels, values divided by 255."""

    def __init__(self, x, y, batch_size, shuffle, seed=0):
        super().__init__()
        self.x, self.y, self.batch_size, self.shuffle = x, y, batch_size, shuffle
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(y))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.y) / self.batch_size))

    def __getitem__(self, i):
        idx = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        x = np.repeat(self.x[idx][..., None], 3, axis=-1).astype("float32") / 255.0
        return x, self.y[idx]

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


# ---------------------------------------------------------------- model
def build_vashanet(size=224, classes=50):
    """Table 3 of the paper. Its text says 3x3 for the second and third convolution, but
    the parameter counts in the table (12,832 and 51,264) are only possible with 5x5."""
    conv = lambda filters, kernel: layers.Conv2D(filters, kernel, padding="same", activation="relu")
    net = [keras.Input((size, size, 3)), conv(16, 5), conv(32, 5), conv(64, 5), layers.MaxPooling2D()]
    for filters in (32, 64, 128):
        net += [conv(filters, 3), conv(filters, 3), layers.BatchNormalization(), layers.MaxPooling2D()]
        if filters != 128:
            net += [layers.MaxPooling2D()]
    net += [layers.Flatten()]
    for units in (512, 128):
        net += [layers.Dense(units, activation="relu"), layers.BatchNormalization(), layers.Dropout(0.3)]
    net += [layers.Dense(classes, activation="softmax")]
    return keras.Sequential(net, name="vashanet")


# ---------------------------------------------------------------- experiment
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder that contains BanglaLekha-Isolated")
    ap.add_argument("--per-class", type=int, default=115, help="images per class, 0 = all (paper: 115)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=0.0008)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="banglalekha")
    args = ap.parse_args()
    keras.utils.set_random_seed(args.seed)
    start = time.time()

    x, y = load_images(args.data, args.per_class, args.size, args.seed)
    # Paper: 80% train, then the remaining 20% is halved into validation and test
    x_train, x_rest, y_train, y_rest = train_test_split(x, y, test_size=0.2, stratify=y, random_state=args.seed)
    x_val, x_test, y_val, y_test = train_test_split(x_rest, y_rest, test_size=0.5, stratify=y_rest,
                                                    random_state=args.seed)
    print(f"train {len(y_train)}  validation {len(y_val)}  test {len(y_test)}")

    model = build_vashanet(args.size)
    model.summary()
    model.compile(keras.optimizers.Adam(args.lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    # Progress is saved after every epoch. If the session is cut off, the same command
    # continues from the last finished epoch.
    name = f"{args.tag}_{args.per_class or 'all'}perclass_seed{args.seed}"
    os.makedirs(args.out, exist_ok=True)
    history_file = os.path.join(args.out, name + "_history.csv")
    model.fit(Batches(x_train, y_train, args.batch_size, True, args.seed),
              validation_data=Batches(x_val, y_val, args.batch_size, False),
              epochs=args.epochs, verbose=2,
              callbacks=[keras.callbacks.CSVLogger(history_file, append=True),
                         keras.callbacks.BackupAndRestore(os.path.join(args.out, "checkpoint_" + name))])
    with open(history_file, newline="") as f:
        last = list(csv.DictReader(f))[-1]

    # The paper does not mention keeping the best epoch, so the last epoch is tested
    pred = model.predict(Batches(x_test, y_test, args.batch_size, False), verbose=0).argmax(1)
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    result = dict(vars(args), parameters=model.count_params(), n_train=len(y_train), n_val=len(y_val),
                  n_test=len(y_test), train_accuracy=float(last["accuracy"]), val_accuracy=float(last["val_accuracy"]),
                  test_accuracy=accuracy_score(y_test, pred), test_precision=p, test_recall=r, test_f1=f1,
                  minutes=(time.time() - start) / 60)
    print(classification_report(y_test, pred, digits=4, zero_division=0))
    print(json.dumps(result, indent=2))

    with open(os.path.join(args.out, name + ".json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
