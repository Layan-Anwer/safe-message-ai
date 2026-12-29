"""Educational English SMS spam classifier; uses public UCI data."""
from pathlib import Path
from io import BytesIO
from urllib.request import urlopen
import zipfile
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

def load_data():
    raw = Path("SMSSpamCollection")
    local_zip = Path("sms+spam+collection.zip")
    if raw.exists():
        body = raw.read_bytes()
    else:
        if local_zip.exists():
            archive = local_zip.read_bytes()
        else:
            with urlopen(DATA_URL, timeout=40) as response:
                archive = response.read()
        with zipfile.ZipFile(BytesIO(archive)) as z:
            name = next(n for n in z.namelist() if Path(n).name == "SMSSpamCollection")
            body = z.read(name)
    rows = []
    for line in body.decode("utf-8", errors="replace").splitlines():
        if "\t" in line:
            label, message = line.split("\t", 1)
            if label in ("ham", "spam") and message.strip():
                rows.append((label, message))
    df = pd.DataFrame(rows, columns=["label", "message"])
    original_size = len(df)
    df["key"] = df["message"].str.lower().str.split().str.join(" ")
    # Drop conflicting labels entirely, then remove normalized duplicates.
    conflicts = df.groupby("key")["label"].transform("nunique").gt(1)
    df = df.loc[~conflicts].drop_duplicates("key").drop(columns="key").reset_index(drop=True)
    return df, original_size

def train_and_evaluate(df):
    x_train, x_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.20, random_state=42, stratify=df["label"]
    )
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                          MultinomialNB())
    model.fit(x_train, y_train)
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    def metrics(p):
        return {
            "accuracy": float(accuracy_score(y_test, p)),
            "precision_spam": float(precision_score(y_test, p, pos_label="spam", zero_division=0)),
            "recall_spam": float(recall_score(y_test, p, pos_label="spam", zero_division=0)),
            "f1_spam": float(f1_score(y_test, p, pos_label="spam", zero_division=0)),
            "confusion_matrix_ham_spam": confusion_matrix(y_test, p, labels=["ham", "spam"]).tolist()
        }
    return model, {"train_size": len(x_train), "test_size": len(x_test),
                   "seed": 42, "model": metrics(model.predict(x_test)),
                   "baseline_most_frequent": metrics(baseline.predict(x_test))}
