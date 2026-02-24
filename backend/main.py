import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from joblib import dump, load
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DATASET_PATH = DATA_DIR / "dataset.jsonl"
MODEL_PATH = MODELS_DIR / "latest.joblib"
WEB_DIR = BASE_DIR / "web"

WHATSAPP_LINE_RE = re.compile(
    r"^(?P<date>\d{1,2}/\d{1,2}/\d{2,4}),\s+(?P<time>\d{1,2}:\d{2})(?:\s?[ap]\.?\s?m\.?)?\s-\s(?P<rest>.+)$"
)

IGNORE_SNIPPETS = {
    "<media omitted>",
    "imagen omitida",
    "audio omitido",
    "sticker omitido",
    "video omitido",
    "gif omitido",
}

app = FastAPI(title="ID Tracker", version="0.1.0")


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1)
    top_k: int = Field(3, ge=1, le=20)


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def parse_plain_text(text: str) -> List[str]:
    return [normalize_text(line) for line in text.splitlines() if normalize_text(line)]


def parse_whatsapp_text(text: str) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    current_author: Optional[str] = None
    current_message: Optional[str] = None

    def flush() -> None:
        nonlocal current_author, current_message
        if current_author and current_message:
            message = normalize_text(current_message)
            if message and message.lower() not in IGNORE_SNIPPETS:
                entries.append({"author": current_author, "message": message})
        current_author = None
        current_message = None

    for raw_line in text.splitlines():
        line = raw_line.strip("\ufeff")
        match = WHATSAPP_LINE_RE.match(line)
        if match:
            flush()
            rest = match.group("rest")
            if ": " not in rest:
                continue
            author, message = rest.split(": ", 1)
            current_author = author.strip()
            current_message = message.strip()
        else:
            if current_message is not None and line:
                current_message = f"{current_message} {line.strip()}"

    flush()
    return entries


def read_dataset() -> List[Dict[str, Any]]:
    if not DATASET_PATH.exists():
        return []
    entries: List[Dict[str, Any]] = []
    with DATASET_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries


def append_entries(entries: List[Dict[str, Any]]) -> None:
    if not entries:
        return
    ensure_dirs()
    with DATASET_PATH.open("a", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=True) + "\n")


def profile_counts(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    counts = Counter(entry["profile"] for entry in entries)
    return [
        {"profile": profile, "count": count}
        for profile, count in counts.most_common()
    ]


def build_pipeline() -> Pipeline:
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        max_features=50000,
    )
    classifier = LogisticRegression(
        max_iter=2000,
        solver="liblinear",
        class_weight="balanced",
    )
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def can_split(labels: List[str]) -> bool:
    counts = Counter(labels)
    if len(counts) < 2:
        return False
    if min(counts.values()) < 2:
        return False
    return len(labels) >= 10


def train_model(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    texts = [entry["text"] for entry in entries]
    labels = [entry["profile"] for entry in entries]

    if len(set(labels)) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 profiles to train.")

    pipeline = build_pipeline()
    metrics: Optional[Dict[str, Any]] = None

    if can_split(labels):
        X_train, X_test, y_train, y_test = train_test_split(
            texts,
            labels,
            test_size=0.2,
            random_state=42,
            stratify=labels,
        )
        pipeline.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, pipeline.predict(X_test))
        metrics = {"accuracy": round(float(accuracy), 4), "samples_test": len(y_test)}
    else:
        pipeline.fit(texts, labels)

    payload = {
        "pipeline": pipeline,
        "trained_at": now_iso(),
        "samples": len(texts),
        "profiles": sorted(set(labels)),
    }
    ensure_dirs()
    dump(payload, MODEL_PATH)

    return {
        "trained": True,
        "profiles": payload["profiles"],
        "samples": payload["samples"],
        "trained_at": payload["trained_at"],
        "metrics": metrics,
    }


def load_model() -> Optional[Dict[str, Any]]:
    if not MODEL_PATH.exists():
        return None
    return load(MODEL_PATH)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok"}


@app.get("/api/profiles")
def get_profiles() -> Dict[str, Any]:
    entries = read_dataset()
    return {
        "profiles": profile_counts(entries),
        "samples": len(entries),
    }


@app.get("/api/model")
def get_model_info() -> Dict[str, Any]:
    model = load_model()
    if not model:
        return {"trained": False}
    return {
        "trained": True,
        "trained_at": model.get("trained_at"),
        "samples": model.get("samples"),
        "profiles": model.get("profiles", []),
    }


@app.post("/api/data/upload")
async def upload_data(
    file: UploadFile = File(...),
    profile: str = Form(""),
    format: str = Form("plain"),
    author: str = Form(""),
) -> Dict[str, Any]:
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")

    format = format.strip().lower()
    profile = profile.strip()
    author = author.strip()

    if format not in {"plain", "whatsapp"}:
        raise HTTPException(status_code=400, detail="Unknown format.")

    entries: List[Dict[str, Any]] = []
    if format == "plain":
        if not profile:
            raise HTTPException(status_code=400, detail="Profile is required for plain format.")
        messages = parse_plain_text(text)
        for message in messages:
            entries.append(
                {
                    "profile": profile,
                    "text": message,
                    "source": "plain",
                    "meta": {"filename": file.filename},
                    "created_at": now_iso(),
                }
            )
    else:
        parsed = parse_whatsapp_text(text)
        if author:
            target_profile = profile or author
            filtered = [item for item in parsed if item["author"] == author]
            for item in filtered:
                entries.append(
                    {
                        "profile": target_profile,
                        "text": item["message"],
                        "source": "whatsapp",
                        "meta": {
                            "author": author,
                            "filename": file.filename,
                        },
                        "created_at": now_iso(),
                    }
                )
        else:
            for item in parsed:
                entries.append(
                    {
                        "profile": item["author"],
                        "text": item["message"],
                        "source": "whatsapp",
                        "meta": {
                            "author": item["author"],
                            "filename": file.filename,
                        },
                        "created_at": now_iso(),
                    }
                )

    append_entries(entries)

    return {
        "inserted": len(entries),
        "profiles": profile_counts(read_dataset()),
    }


@app.post("/api/train")
def train() -> Dict[str, Any]:
    entries = read_dataset()
    if not entries:
        raise HTTPException(status_code=400, detail="No data uploaded yet.")
    return train_model(entries)


@app.post("/api/predict")
def predict(payload: PredictRequest) -> Dict[str, Any]:
    model = load_model()
    if not model:
        raise HTTPException(status_code=400, detail="Model not trained yet.")

    pipeline: Pipeline = model["pipeline"]
    text = normalize_text(payload.text)
    if not text:
        raise HTTPException(status_code=400, detail="Text is empty.")

    probabilities = pipeline.predict_proba([text])[0]
    labels = pipeline.classes_
    pairs = sorted(
        zip(labels, probabilities), key=lambda item: item[1], reverse=True
    )
    top_k = min(payload.top_k, len(pairs))
    results = [
        {"profile": profile, "score": round(float(score), 4)}
        for profile, score in pairs[:top_k]
    ]
    return {"results": results}


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
else:
    @app.get("/")
    def root() -> Dict[str, Any]:
        return {"message": "Web UI not found."}
