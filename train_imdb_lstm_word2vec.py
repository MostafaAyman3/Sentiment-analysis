"""LSTM-only sentiment classification for the IMDb 50K reviews dataset.

This script intentionally avoids transformers and attention blocks. It runs an
EDA pass, builds a sentiment-preserving text pipeline, trains Word2Vec on the
training split only, compares multiple LSTM-family models on validation data,
and evaluates the selected model on the untouched test split.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import math
import random
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset


LOGGER = logging.getLogger("imdb_lstm")

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_IDX = 0
UNK_IDX = 1
LABEL_TO_ID = {"negative": 0, "positive": 1}

HTML_BREAK_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z]+|[0-9]+|!+|\?+|\.{2,}")
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+")
NEGATION_RE = re.compile(
    r"\b(?:not|no|never|none|nobody|nothing|neither|nor|cannot|can not|"
    r"can't|won't|shan't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|"
    r"haven't|hasn't|hadn't|couldn't|shouldn't|wouldn't|mustn't)\b",
    flags=re.IGNORECASE,
)
CONTRACTION_SCAN_RE = re.compile(
    r"\b(?:\w+'(?:t|re|ve|ll|d|m|s)|can't|won't|shan't)\b",
    flags=re.IGNORECASE,
)

# Contractions are expanded before tokenization so "didn't like" becomes
# "did not like"; this preserves a major polarity cue for sentiment.
CONTRACTIONS = {
    "ain't": "am not",
    "aren't": "are not",
    "can't": "can not",
    "can't've": "can not have",
    "could've": "could have",
    "couldn't": "could not",
    "couldn't've": "could not have",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hadn't've": "had not have",
    "hasn't": "has not",
    "haven't": "have not",
    "he'd": "he would",
    "he'll": "he will",
    "he's": "he is",
    "how'd": "how did",
    "how'll": "how will",
    "how's": "how is",
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "isn't": "is not",
    "it'd": "it would",
    "it'll": "it will",
    "it's": "it is",
    "let's": "let us",
    "might've": "might have",
    "mightn't": "might not",
    "must've": "must have",
    "mustn't": "must not",
    "shan't": "shall not",
    "she'd": "she would",
    "she'll": "she will",
    "she's": "she is",
    "should've": "should have",
    "shouldn't": "should not",
    "that's": "that is",
    "there'd": "there would",
    "there's": "there is",
    "they'd": "they would",
    "they'll": "they will",
    "they're": "they are",
    "they've": "they have",
    "wasn't": "was not",
    "we'd": "we would",
    "we'll": "we will",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what'd": "what did",
    "what'll": "what will",
    "what're": "what are",
    "what's": "what is",
    "what've": "what have",
    "where'd": "where did",
    "where's": "where is",
    "who'd": "who would",
    "who'll": "who will",
    "who's": "who is",
    "won't": "will not",
    "would've": "would have",
    "wouldn't": "would not",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
    "you've": "you have",
}
CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(CONTRACTIONS, key=len, reverse=True)) + r")\b"
)
GENERIC_CONTRACTION_PATTERNS = [
    (re.compile(r"\b(\w+)n't\b"), r"\1 not"),
    (re.compile(r"\b(\w+)'re\b"), r"\1 are"),
    (re.compile(r"\b(\w+)'ve\b"), r"\1 have"),
    (re.compile(r"\b(\w+)'ll\b"), r"\1 will"),
    (re.compile(r"\b(\w+)'d\b"), r"\1 would"),
    (re.compile(r"\b(\w+)'m\b"), r"\1 am"),
]


@dataclass(frozen=True)
class TextPipelineConfig:
    lowercase: bool = True
    strip_html: bool = True
    expand_contractions: bool = True
    replace_urls: bool = True
    keep_sentiment_punctuation: bool = True
    truncation: str = "head_tail"


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    max_vocab: int
    max_length: int
    embedding_dim: int
    embedding_trainable: bool
    hidden_size: int
    num_layers: int
    bidirectional: bool
    pooling: str
    dropout: float
    lstm_dropout: float
    batch_size: int
    learning_rate: float
    weight_decay: float
    word2vec_window: int = 5
    word2vec_min_count: int = 2
    word2vec_sg: int = 1
    word2vec_negative: int = 10
    word2vec_sample: float = 1e-4
    word2vec_epochs: int = 10


@dataclass(frozen=True)
class TrainSettings:
    seed: int
    epochs: int
    patience: int
    lr_patience: int
    min_delta: float
    grad_clip: float
    num_workers: int
    word2vec_workers: int
    device: str


class ImdbSequenceDataset(Dataset):
    def __init__(self, sequences: np.ndarray, lengths: np.ndarray, labels: np.ndarray):
        self.sequences = torch.as_tensor(sequences, dtype=torch.long)
        self.lengths = torch.as_tensor(lengths, dtype=torch.long)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.sequences[index], self.lengths[index], self.labels[index]


class LstmSentimentClassifier(nn.Module):
    def __init__(
        self,
        *,
        num_embeddings: int,
        embedding_dim: int,
        hidden_size: int,
        num_layers: int,
        bidirectional: bool,
        pooling: str,
        dropout: float,
        lstm_dropout: float,
        embedding_trainable: bool,
        embedding_init: np.ndarray | None = None,
    ):
        super().__init__()
        if pooling not in {"last", "last_max"}:
            raise ValueError(f"Unsupported pooling mode: {pooling}")

        self.bidirectional = bidirectional
        self.pooling = pooling
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=PAD_IDX)
        if embedding_init is not None:
            if embedding_init.shape != (num_embeddings, embedding_dim):
                raise ValueError(
                    f"Embedding matrix shape {embedding_init.shape} does not match "
                    f"({num_embeddings}, {embedding_dim})"
                )
            self.embedding.weight.data.copy_(torch.from_numpy(embedding_init))
        self.embedding.weight.requires_grad = embedding_trainable
        self.embedding_dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=lstm_dropout if num_layers > 1 else 0.0,
        )
        lstm_output_dim = hidden_size * (2 if bidirectional else 1)
        classifier_input_dim = lstm_output_dim * (2 if pooling == "last_max" else 1)
        classifier_hidden_dim = max(64, classifier_input_dim // 2)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(classifier_input_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_dim, 1),
        )

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding_dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(
            embedded,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, (hidden, _) = self.lstm(packed)

        if self.bidirectional:
            final_state = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            final_state = hidden[-1]

        if self.pooling == "last":
            features = final_state
        else:
            outputs, _ = pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=input_ids.shape[1],
            )
            mask = (input_ids != PAD_IDX).unsqueeze(-1)
            max_pooled = outputs.masked_fill(~mask, -1e9).max(dim=1).values
            features = torch.cat([final_state, max_pooled], dim=1)

        return self.classifier(features).squeeze(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train LSTM-only Word2Vec sentiment classifiers on IMDb 50K."
    )
    parser.add_argument("--data-path", type=Path, default=Path("IMDB Dataset.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/imdb_lstm_word2vec"))
    parser.add_argument(
        "--plan",
        choices=("smoke", "standard", "full"),
        default="standard",
        help="Experiment plan size. Use smoke to validate the environment quickly.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--word2vec-workers",
        type=int,
        default=1,
        help="Word2Vec worker threads. Default 1 keeps runs reproducible.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip EDA JSON generation if it was already run.",
    )
    return parser.parse_args()


def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, mode="w", encoding="utf-8")],
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(payload), handle, indent=2, ensure_ascii=False)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def load_dataset(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    df = pd.read_csv(data_path)
    expected_columns = ["review", "sentiment"]
    if list(df.columns) != expected_columns:
        raise ValueError(f"Expected columns {expected_columns}, found {list(df.columns)}")
    unknown_labels = sorted(set(df["sentiment"].dropna()) - set(LABEL_TO_ID))
    if unknown_labels:
        raise ValueError(f"Unknown sentiment labels: {unknown_labels}")
    return df


def has_emoji(text: str) -> bool:
    return any(
        0x1F300 <= ord(char) <= 0x1FAFF or 0x2600 <= ord(char) <= 0x27BF
        for char in text
    )


def is_upper_heavy(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    if len(letters) < 20:
        return False
    uppercase = sum(1 for char in letters if char.isupper())
    return uppercase / len(letters) > 0.35


def quantile_summary(values: Sequence[int]) -> dict[str, float]:
    series = pd.Series(values)
    return {
        "min": float(series.min()),
        "mean": round(float(series.mean()), 2),
        "median": round(float(series.quantile(0.50)), 2),
        "p75": round(float(series.quantile(0.75)), 2),
        "p90": round(float(series.quantile(0.90)), 2),
        "p95": round(float(series.quantile(0.95)), 2),
        "p975": round(float(series.quantile(0.975)), 2),
        "p99": round(float(series.quantile(0.99)), 2),
        "max": float(series.max()),
    }


def first_examples(reviews: pd.Series, mask: pd.Series, limit: int = 3) -> list[str]:
    return [str(item)[:400] for item in reviews[mask].head(limit).tolist()]


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    reviews = df["review"].astype(str)
    word_lengths = reviews.map(lambda text: len(WORD_RE.findall(text))).tolist()
    char_lengths = reviews.map(len).tolist()

    duplicate_review_mask = df.duplicated(subset=["review"], keep=False)
    duplicate_rows_beyond_first = int(df.duplicated(subset=["review"], keep="first").sum())
    exact_duplicate_rows = int(df.duplicated(subset=["review", "sentiment"]).sum())
    conflicting_reviews = (
        df.groupby("review", sort=False)["sentiment"].nunique().loc[lambda s: s > 1]
    )

    html_mask = reviews.str.contains(r"<[^>]+>|&(?:amp|quot|#39|lt|gt|nbsp);", regex=True)
    br_mask = reviews.str.contains(r"<br\s*/?>", regex=True, case=False)
    url_mask = reviews.map(lambda text: bool(URL_RE.search(text)))
    contraction_mask = reviews.str.contains(CONTRACTION_SCAN_RE)
    negation_mask = reviews.str.contains(NEGATION_RE)
    non_ascii_mask = reviews.map(lambda text: any(ord(char) > 127 for char in text))
    emoji_mask = reviews.map(has_emoji)
    upper_heavy_mask = reviews.map(is_upper_heavy)
    punct_heavy_mask = reviews.str.contains(r"(?:!{2,}|\?{2,}|\.{3,}|[!?]{3,})", regex=True)

    after_dedup = df.drop_duplicates(subset=["review"]).copy()
    return {
        "rows": int(len(df)),
        "schema": list(df.columns),
        "label_distribution": {key: int(value) for key, value in df["sentiment"].value_counts().items()},
        "missing_values": {key: int(value) for key, value in df.isna().sum().items()},
        "empty_review_count": int(reviews.str.strip().eq("").sum()),
        "unique_reviews": int(df["review"].nunique(dropna=False)),
        "duplicate_reviews": duplicate_rows_beyond_first,
        "duplicate_review_rows": int(duplicate_review_mask.sum()),
        "exact_duplicate_rows": exact_duplicate_rows,
        "conflicting_duplicate_reviews": int(conflicting_reviews.shape[0]),
        "label_distribution_after_review_dedup": {
            key: int(value) for key, value in after_dedup["sentiment"].value_counts().items()
        },
        "word_length": quantile_summary(word_lengths),
        "char_length": quantile_summary(char_lengths),
        "patterns": {
            "html_or_entity_count": int(html_mask.sum()),
            "br_tag_count": int(br_mask.sum()),
            "url_count": int(url_mask.sum()),
            "emoji_count": int(emoji_mask.sum()),
            "non_ascii_count": int(non_ascii_mask.sum()),
            "upper_heavy_count": int(upper_heavy_mask.sum()),
            "contraction_count": int(contraction_mask.sum()),
            "negation_count": int(negation_mask.sum()),
            "punctuation_heavy_count": int(punct_heavy_mask.sum()),
        },
        "examples": {
            "html": first_examples(reviews, html_mask),
            "url": first_examples(reviews, url_mask),
            "emoji": first_examples(reviews, emoji_mask),
            "contraction": first_examples(reviews, contraction_mask),
            "punctuation_heavy": first_examples(reviews, punct_heavy_mask),
        },
    }


def remove_duplicate_reviews(df: pd.DataFrame) -> pd.DataFrame:
    label_counts_by_review = df.groupby("review", sort=False)["sentiment"].nunique()
    conflicting = set(label_counts_by_review[label_counts_by_review > 1].index)
    if conflicting:
        LOGGER.warning("Dropping %d reviews with conflicting duplicate labels.", len(conflicting))
        df = df[~df["review"].isin(conflicting)].copy()
    before = len(df)
    df = df.drop_duplicates(subset=["review"], keep="first").reset_index(drop=True)
    LOGGER.info("Dropped %d exact duplicate review rows before splitting.", before - len(df))
    return df


def split_dataset(
    df: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    labels = df["sentiment"].map(LABEL_TO_ID).to_numpy()
    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        random_state=seed,
        stratify=labels,
    )
    temp_labels = temp_df["sentiment"].map(LABEL_TO_ID).to_numpy()
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_labels,
    )

    split_summary = {}
    for name, split_df in (("train", train_df), ("validation", val_df), ("test", test_df)):
        split_summary[name] = {
            "rows": int(len(split_df)),
            "label_distribution": split_df["sentiment"].value_counts().to_dict(),
        }

    train_reviews = set(train_df["review"])
    val_reviews = set(val_df["review"])
    test_reviews = set(test_df["review"])
    split_summary["review_overlap"] = {
        "train_validation": len(train_reviews & val_reviews),
        "train_test": len(train_reviews & test_reviews),
        "validation_test": len(val_reviews & test_reviews),
    }
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        split_summary,
    )


def expand_contractions(text: str) -> str:
    text = CONTRACTION_RE.sub(lambda match: CONTRACTIONS[match.group(0)], text)
    for pattern, replacement in GENERIC_CONTRACTION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def normalize_review(text: str, config: TextPipelineConfig) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    if config.strip_html:
        text = html.unescape(text)
        text = HTML_BREAK_RE.sub(" ", text)
        text = HTML_TAG_RE.sub(" ", text)
        text = html.unescape(text)
    if config.replace_urls:
        text = URL_RE.sub(" urltoken ", text)
    if config.lowercase:
        text = text.lower()
    if config.expand_contractions:
        text = expand_contractions(text)
    return text


def tokenize_review(text: str, config: TextPipelineConfig) -> list[str]:
    normalized = normalize_review(text, config)
    raw_tokens = TOKEN_RE.findall(normalized)
    tokens: list[str] = []
    for token in raw_tokens:
        if token.startswith("!"):
            if config.keep_sentiment_punctuation:
                tokens.append("!")
        elif token.startswith("?"):
            if config.keep_sentiment_punctuation:
                tokens.append("?")
        elif token.startswith("."):
            if config.keep_sentiment_punctuation:
                tokens.append("ellipsis")
        else:
            tokens.append(token)
    return tokens or [UNK_TOKEN]


def tokenize_split(df: pd.DataFrame, config: TextPipelineConfig) -> list[list[str]]:
    return [tokenize_review(text, config) for text in df["review"].tolist()]


def build_vocabulary(
    tokenized_reviews: Iterable[Sequence[str]],
    *,
    max_vocab: int,
    min_freq: int,
) -> tuple[dict[str, int], Counter[str]]:
    counter: Counter[str] = Counter()
    for tokens in tokenized_reviews:
        counter.update(tokens)

    token_to_idx = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for token, count in counter.most_common():
        if count < min_freq:
            continue
        if token in token_to_idx:
            continue
        token_to_idx[token] = len(token_to_idx)
        if len(token_to_idx) >= max_vocab:
            break
    return token_to_idx, counter


def truncate_tokens(tokens: Sequence[str], max_length: int, strategy: str) -> list[str]:
    if len(tokens) <= max_length:
        return list(tokens)
    if strategy == "post":
        return list(tokens[:max_length])
    if strategy == "pre":
        return list(tokens[-max_length:])
    if strategy == "head_tail":
        head = max_length // 2
        tail = max_length - head
        return list(tokens[:head]) + list(tokens[-tail:])
    raise ValueError(f"Unsupported truncation strategy: {strategy}")


def encode_reviews(
    tokenized_reviews: Sequence[Sequence[str]],
    token_to_idx: dict[str, int],
    *,
    max_length: int,
    truncation: str,
) -> tuple[np.ndarray, np.ndarray]:
    sequences = np.zeros((len(tokenized_reviews), max_length), dtype=np.int64)
    lengths = np.zeros(len(tokenized_reviews), dtype=np.int64)
    for row_index, tokens in enumerate(tokenized_reviews):
        kept_tokens = truncate_tokens(tokens, max_length=max_length, strategy=truncation)
        token_ids = [token_to_idx.get(token, UNK_IDX) for token in kept_tokens] or [UNK_IDX]
        length = min(len(token_ids), max_length)
        sequences[row_index, :length] = token_ids[:length]
        lengths[row_index] = max(1, length)
    return sequences, lengths


def make_labels(df: pd.DataFrame) -> np.ndarray:
    return df["sentiment"].map(LABEL_TO_ID).astype(np.float32).to_numpy()


def word2vec_key(config: ExperimentConfig) -> tuple[Any, ...]:
    return (
        config.embedding_dim,
        config.word2vec_window,
        config.word2vec_min_count,
        config.word2vec_sg,
        config.word2vec_negative,
        config.word2vec_sample,
        config.word2vec_epochs,
    )


def train_word2vec(
    train_tokens: Sequence[Sequence[str]],
    config: ExperimentConfig,
    seed: int,
    workers: int,
    cache: dict[tuple[Any, ...], Word2Vec],
) -> Word2Vec:
    key = word2vec_key(config)
    if key in cache:
        return cache[key]
    LOGGER.info(
        "Training Word2Vec dim=%d window=%d sg=%d epochs=%d.",
        config.embedding_dim,
        config.word2vec_window,
        config.word2vec_sg,
        config.word2vec_epochs,
    )
    model = Word2Vec(
        sentences=train_tokens,
        vector_size=config.embedding_dim,
        window=config.word2vec_window,
        min_count=config.word2vec_min_count,
        workers=max(1, workers),
        sg=config.word2vec_sg,
        negative=config.word2vec_negative,
        sample=config.word2vec_sample,
        seed=seed,
        epochs=config.word2vec_epochs,
    )
    cache[key] = model
    return model


def build_embedding_matrix(
    token_to_idx: dict[str, int],
    w2v_model: Word2Vec,
    embedding_dim: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, 0.05, size=(len(token_to_idx), embedding_dim)).astype(np.float32)
    matrix[PAD_IDX] = np.zeros(embedding_dim, dtype=np.float32)

    covered = 0
    for token, index in token_to_idx.items():
        if token in {PAD_TOKEN, UNK_TOKEN}:
            continue
        if token in w2v_model.wv:
            matrix[index] = w2v_model.wv[token]
            covered += 1
    eligible = max(1, len(token_to_idx) - 2)
    coverage = {
        "covered_tokens": covered,
        "vocab_tokens_excluding_specials": len(token_to_idx) - 2,
        "coverage_ratio": round(covered / eligible, 4),
    }
    return matrix, coverage


def make_loader(
    sequences: np.ndarray,
    lengths: np.ndarray,
    labels: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    dataset = ImdbSequenceDataset(sequences, lengths, labels)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )


def compute_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    predictions = (probabilities >= 0.5).astype(np.int64)
    labels_int = labels.astype(np.int64)
    cm = confusion_matrix(labels_int, predictions, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(labels_int, predictions)),
        "precision": float(precision_score(labels_int, predictions, zero_division=0)),
        "recall": float(recall_score(labels_int, predictions, zero_division=0)),
        "f1": float(f1_score(labels_int, predictions, zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None,
    grad_clip: float,
) -> dict[str, Any]:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    all_labels: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []

    for input_ids, lengths, labels in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(is_training):
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            if is_training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        batch_size = labels.shape[0]
        total_loss += float(loss.detach().cpu()) * batch_size
        probabilities = torch.sigmoid(logits).detach().cpu().numpy()
        all_probabilities.append(probabilities)
        all_labels.append(labels.detach().cpu().numpy())

    labels_np = np.concatenate(all_labels)
    probabilities_np = np.concatenate(all_probabilities)
    metrics = compute_metrics(labels_np, probabilities_np)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


def save_training_curve(history: list[dict[str, Any]], path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="val accuracy")
    axes[1].plot(epochs, [row["val_f1"] for row in history], label="val F1")
    axes[1].set_title("Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def checkpoint_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def train_experiment(
    config: ExperimentConfig,
    *,
    train_tokens: Sequence[Sequence[str]],
    val_tokens: Sequence[Sequence[str]],
    train_labels: np.ndarray,
    val_labels: np.ndarray,
    text_config: TextPipelineConfig,
    settings: TrainSettings,
    output_dir: Path,
    w2v_cache: dict[tuple[Any, ...], Word2Vec],
) -> dict[str, Any]:
    experiment_dir = output_dir / "experiments" / config.name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    write_json(experiment_dir / "config.json", asdict(config))

    token_to_idx, token_counts = build_vocabulary(
        train_tokens,
        max_vocab=config.max_vocab,
        min_freq=config.word2vec_min_count,
    )
    vocab_path = experiment_dir / "vocab.json"
    write_json(vocab_path, token_to_idx)

    w2v_model = train_word2vec(
        train_tokens,
        config,
        seed=settings.seed,
        workers=settings.word2vec_workers,
        cache=w2v_cache,
    )
    embedding_matrix, coverage = build_embedding_matrix(
        token_to_idx,
        w2v_model,
        embedding_dim=config.embedding_dim,
        seed=settings.seed,
    )

    train_sequences, train_lengths = encode_reviews(
        train_tokens,
        token_to_idx,
        max_length=config.max_length,
        truncation=text_config.truncation,
    )
    val_sequences, val_lengths = encode_reviews(
        val_tokens,
        token_to_idx,
        max_length=config.max_length,
        truncation=text_config.truncation,
    )

    device = torch.device(settings.device)
    train_loader = make_loader(
        train_sequences,
        train_lengths,
        train_labels,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=settings.num_workers,
        device=device,
    )
    val_loader = make_loader(
        val_sequences,
        val_lengths,
        val_labels,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=settings.num_workers,
        device=device,
    )

    model = LstmSentimentClassifier(
        num_embeddings=len(token_to_idx),
        embedding_dim=config.embedding_dim,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        bidirectional=config.bidirectional,
        pooling=config.pooling,
        dropout=config.dropout,
        lstm_dropout=config.lstm_dropout,
        embedding_trainable=config.embedding_trainable,
        embedding_init=embedding_matrix,
    ).to(device)

    LOGGER.info(
        "Training %s | vocab=%d max_len=%d dim=%d hidden=%d layers=%d bidir=%s trainable_emb=%s",
        config.name,
        len(token_to_idx),
        config.max_length,
        config.embedding_dim,
        config.hidden_size,
        config.num_layers,
        config.bidirectional,
        config.embedding_trainable,
    )

    pos_count = float(train_labels.sum())
    neg_count = float(len(train_labels) - pos_count)
    pos_weight_tensor = None
    if pos_count > 0:
        imbalance_ratio = max(pos_count, neg_count) / max(1.0, min(pos_count, neg_count))
        if imbalance_ratio > 1.10:
            pos_weight_tensor = torch.tensor([neg_count / pos_count], dtype=torch.float32, device=device)
            LOGGER.info("Using BCE positive class weight %.4f.", float(pos_weight_tensor.item()))

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=settings.lr_patience,
    )

    history: list[dict[str, Any]] = []
    best_score = -math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, settings.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            grad_clip=settings.grad_clip,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            grad_clip=settings.grad_clip,
        )
        scheduler.step(val_metrics["f1"])

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_f1": train_metrics["f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        LOGGER.info(
            "%s epoch %02d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f val_f1=%.4f",
            config.name,
            epoch,
            row["train_loss"],
            row["train_accuracy"],
            row["val_loss"],
            row["val_accuracy"],
            row["val_f1"],
        )

        score = val_metrics["f1"]
        if score > best_score + settings.min_delta:
            best_score = score
            best_epoch = epoch
            best_state = checkpoint_state(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= settings.patience:
                LOGGER.info("%s early stopping after epoch %d.", config.name, epoch)
                break

    if best_state is None:
        best_state = checkpoint_state(model)
        best_epoch = len(history)

    history_df = pd.DataFrame(history)
    history_path = experiment_dir / "history.csv"
    history_df.to_csv(history_path, index=False)
    save_training_curve(history, experiment_dir / "training_curve.png")

    best_history = history_df.loc[history_df["epoch"] == best_epoch].iloc[0].to_dict()
    checkpoint_path = experiment_dir / "best_model.pt"
    torch.save(
        {
            "state_dict": best_state,
            "experiment_config": asdict(config),
            "text_config": asdict(text_config),
            "token_to_idx": token_to_idx,
            "embedding_coverage": coverage,
            "best_epoch": best_epoch,
            "best_validation": best_history,
        },
        checkpoint_path,
    )

    result = {
        "name": config.name,
        "checkpoint_path": str(checkpoint_path),
        "history_path": str(history_path),
        "best_epoch": int(best_epoch),
        "vocab_size": len(token_to_idx),
        "total_train_tokens": int(sum(token_counts.values())),
        **asdict(config),
        **{f"best_{key}": value for key, value in best_history.items() if key != "epoch"},
        **{f"embedding_{key}": value for key, value in coverage.items()},
    }
    write_json(experiment_dir / "result.json", result)
    return result


def load_checkpoint_model(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ExperimentConfig(**checkpoint["experiment_config"])
    token_to_idx = checkpoint["token_to_idx"]
    model = LstmSentimentClassifier(
        num_embeddings=len(token_to_idx),
        embedding_dim=config.embedding_dim,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        bidirectional=config.bidirectional,
        pooling=config.pooling,
        dropout=config.dropout,
        lstm_dropout=config.lstm_dropout,
        embedding_trainable=config.embedding_trainable,
        embedding_init=None,
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def evaluate_checkpoint_on_test(
    checkpoint_path: Path,
    *,
    test_tokens: Sequence[Sequence[str]],
    test_labels: np.ndarray,
    settings: TrainSettings,
    output_dir: Path,
) -> dict[str, Any]:
    device = torch.device(settings.device)
    model, checkpoint = load_checkpoint_model(checkpoint_path, device)
    config = ExperimentConfig(**checkpoint["experiment_config"])
    text_config = TextPipelineConfig(**checkpoint["text_config"])
    token_to_idx = checkpoint["token_to_idx"]

    test_sequences, test_lengths = encode_reviews(
        test_tokens,
        token_to_idx,
        max_length=config.max_length,
        truncation=text_config.truncation,
    )
    test_loader = make_loader(
        test_sequences,
        test_lengths,
        test_labels,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=settings.num_workers,
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss()
    metrics = run_epoch(
        model,
        test_loader,
        criterion,
        device,
        optimizer=None,
        grad_clip=settings.grad_clip,
    )
    write_json(output_dir / "final_test_metrics.json", metrics)
    pd.DataFrame(
        metrics["confusion_matrix"],
        index=["actual_negative", "actual_positive"],
        columns=["pred_negative", "pred_positive"],
    ).to_csv(output_dir / "final_test_confusion_matrix.csv")
    return metrics


def base_config(**overrides: Any) -> ExperimentConfig:
    values = {
        "name": "base",
        "max_vocab": 30000,
        "max_length": 500,
        "embedding_dim": 200,
        "embedding_trainable": True,
        "hidden_size": 128,
        "num_layers": 1,
        "bidirectional": False,
        "pooling": "last",
        "dropout": 0.40,
        "lstm_dropout": 0.0,
        "batch_size": 128,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
    }
    values.update(overrides)
    return ExperimentConfig(**values)


def build_experiment_plan(plan: str) -> list[ExperimentConfig]:
    smoke = [
        base_config(
            name="smoke_single_lstm",
            max_vocab=8000,
            max_length=160,
            embedding_dim=50,
            hidden_size=64,
            batch_size=128,
            word2vec_epochs=2,
        ),
        base_config(
            name="smoke_bilstm",
            max_vocab=8000,
            max_length=160,
            embedding_dim=50,
            hidden_size=64,
            bidirectional=True,
            pooling="last_max",
            batch_size=128,
            word2vec_epochs=2,
        ),
    ]
    if plan == "smoke":
        return smoke

    standard = [
        base_config(name="single_lstm_frozen_v30k_len500_dim200", embedding_trainable=False),
        base_config(name="single_lstm_trainable_v30k_len500_dim200"),
        base_config(name="single_lstm_trainable_v20k_len500_dim200", max_vocab=20000),
        base_config(name="single_lstm_trainable_v50k_len500_dim200", max_vocab=50000),
        base_config(name="single_lstm_trainable_v30k_len300_dim200", max_length=300),
        base_config(name="single_lstm_trainable_v30k_len700_dim200", max_length=700, batch_size=64),
        base_config(name="single_lstm_trainable_v30k_len500_dim300", embedding_dim=300),
        base_config(
            name="stacked_lstm_2x128_v30k_len500_dim200",
            num_layers=2,
            lstm_dropout=0.30,
            pooling="last_max",
            batch_size=96,
        ),
        base_config(
            name="stacked_lstm_2x192_v50k_len600_dim300",
            max_vocab=50000,
            max_length=600,
            embedding_dim=300,
            hidden_size=192,
            num_layers=2,
            pooling="last_max",
            dropout=0.45,
            lstm_dropout=0.35,
            batch_size=64,
            learning_rate=5e-4,
        ),
        base_config(
            name="bilstm_128_v30k_len500_dim200",
            bidirectional=True,
            pooling="last_max",
            batch_size=96,
        ),
        base_config(
            name="bilstm_192_v50k_len600_dim300",
            max_vocab=50000,
            max_length=600,
            embedding_dim=300,
            hidden_size=192,
            bidirectional=True,
            pooling="last_max",
            dropout=0.45,
            batch_size=64,
            learning_rate=5e-4,
        ),
        base_config(
            name="stacked_bilstm_2x128_v50k_len600_dim300",
            max_vocab=50000,
            max_length=600,
            embedding_dim=300,
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
            pooling="last_max",
            dropout=0.45,
            lstm_dropout=0.30,
            batch_size=64,
            learning_rate=5e-4,
        ),
    ]
    if plan == "standard":
        return standard

    full_extra = [
        base_config(
            name="single_lstm_trainable_v50k_len700_dim300",
            max_vocab=50000,
            max_length=700,
            embedding_dim=300,
            hidden_size=192,
            dropout=0.45,
            batch_size=64,
            learning_rate=5e-4,
        ),
        base_config(
            name="bilstm_128_v30k_len700_dim200",
            max_length=700,
            bidirectional=True,
            pooling="last_max",
            batch_size=64,
        ),
        base_config(
            name="bilstm_256_v50k_len600_dim300",
            max_vocab=50000,
            max_length=600,
            embedding_dim=300,
            hidden_size=256,
            bidirectional=True,
            pooling="last_max",
            dropout=0.50,
            batch_size=48,
            learning_rate=5e-4,
        ),
        base_config(
            name="stacked_lstm_3x128_v50k_len600_dim300",
            max_vocab=50000,
            max_length=600,
            embedding_dim=300,
            hidden_size=128,
            num_layers=3,
            pooling="last_max",
            dropout=0.50,
            lstm_dropout=0.35,
            batch_size=64,
            learning_rate=5e-4,
        ),
    ]
    return standard + full_extra


def select_best_result(results: list[dict[str, Any]]) -> dict[str, Any]:
    return sorted(
        results,
        key=lambda row: (
            row["best_val_f1"],
            row["best_val_accuracy"],
            -row["best_val_loss"],
        ),
        reverse=True,
    )[0]


def save_summary_markdown(
    *,
    output_dir: Path,
    eda: dict[str, Any] | None,
    split_summary: dict[str, Any],
    results: list[dict[str, Any]],
    best_result: dict[str, Any],
    test_metrics: dict[str, Any],
) -> None:
    lines = [
        "# IMDb LSTM Word2Vec Experiment Summary",
        "",
        "## EDA Findings",
    ]
    if eda:
        lines.extend(
            [
                f"- Rows: {eda['rows']}",
                f"- Labels: {eda['label_distribution']}",
                f"- Missing values: {eda['missing_values']}",
                f"- Exact duplicate rows: {eda['exact_duplicate_rows']}",
                f"- Duplicate-label conflicts: {eda['conflicting_duplicate_reviews']}",
                f"- Word length p50/p90/p95/p99: "
                f"{eda['word_length']['median']} / {eda['word_length']['p90']} / "
                f"{eda['word_length']['p95']} / {eda['word_length']['p99']}",
                f"- Pattern counts: {eda['patterns']}",
            ]
        )
    else:
        lines.append("- EDA was skipped for this run.")

    lines.extend(
        [
            "",
            "## Split Summary",
            f"- Train: {split_summary['train']}",
            f"- Validation: {split_summary['validation']}",
            f"- Test: {split_summary['test']}",
            f"- Review overlap checks: {split_summary['review_overlap']}",
            "",
            "## Validation Leaderboard",
        ]
    )
    leaderboard = sorted(results, key=lambda row: row["best_val_f1"], reverse=True)
    for rank, row in enumerate(leaderboard, start=1):
        lines.append(
            f"{rank}. {row['name']}: val_acc={row['best_val_accuracy']:.4f}, "
            f"val_f1={row['best_val_f1']:.4f}, epoch={row['best_epoch']}"
        )

    lines.extend(
        [
            "",
            "## Selected Model",
            f"- Name: {best_result['name']}",
            f"- Best validation accuracy: {best_result['best_val_accuracy']:.4f}",
            f"- Best validation F1: {best_result['best_val_f1']:.4f}",
            f"- Checkpoint: {best_result['checkpoint_path']}",
            "",
            "## Final Test Results",
            f"- Accuracy: {test_metrics['accuracy']:.4f}",
            f"- Precision: {test_metrics['precision']:.4f}",
            f"- Recall: {test_metrics['recall']:.4f}",
            f"- F1: {test_metrics['f1']:.4f}",
            f"- Confusion matrix [[TN, FP], [FN, TP]]: {test_metrics['confusion_matrix']}",
            "",
            "## What Helped Most",
            "- Duplicate removal prevents split leakage from repeated reviews.",
            "- Contraction expansion exposes negation tokens such as not while keeping stopwords.",
            "- Trainable Word2Vec embeddings usually adapt better than frozen vectors on this corpus.",
            "- Bidirectional LSTM with last-state plus max pooling often captures sentiment cues from both review openings and conclusions without using attention.",
        ]
    )
    (output_dir / "best_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    configure_logging(args.output_dir)
    set_seed(args.seed)
    device = resolve_device(args.device)
    settings = TrainSettings(
        seed=args.seed,
        epochs=args.epochs if args.plan != "smoke" else min(args.epochs, 2),
        patience=args.patience,
        lr_patience=args.lr_patience,
        min_delta=args.min_delta,
        grad_clip=args.grad_clip,
        num_workers=args.num_workers,
        word2vec_workers=args.word2vec_workers,
        device=str(device),
    )
    LOGGER.info("Using device: %s", device)

    df = load_dataset(args.data_path)
    eda: dict[str, Any] | None = None
    if not args.skip_eda:
        eda = inspect_dataset(df)
        write_json(args.output_dir / "eda.json", eda)
        LOGGER.info("EDA written to %s.", args.output_dir / "eda.json")

    clean_df = remove_duplicate_reviews(df)
    train_df, val_df, test_df, split_summary = split_dataset(clean_df, seed=args.seed)
    write_json(args.output_dir / "split_summary.json", split_summary)

    text_config = TextPipelineConfig()
    write_json(args.output_dir / "text_pipeline_config.json", asdict(text_config))
    LOGGER.info("Tokenizing train and validation splits.")
    train_tokens = tokenize_split(train_df, text_config)
    val_tokens = tokenize_split(val_df, text_config)
    train_labels = make_labels(train_df)
    val_labels = make_labels(val_df)

    experiments = build_experiment_plan(args.plan)
    write_json(args.output_dir / "experiment_plan.json", [asdict(item) for item in experiments])
    w2v_cache: dict[tuple[Any, ...], Word2Vec] = {}
    results: list[dict[str, Any]] = []

    for config in experiments:
        result = train_experiment(
            config,
            train_tokens=train_tokens,
            val_tokens=val_tokens,
            train_labels=train_labels,
            val_labels=val_labels,
            text_config=text_config,
            settings=settings,
            output_dir=args.output_dir,
            w2v_cache=w2v_cache,
        )
        results.append(result)
        pd.DataFrame(results).to_csv(args.output_dir / "validation_results.csv", index=False)
        write_json(args.output_dir / "validation_results.json", results)

    best_result = select_best_result(results)
    write_json(args.output_dir / "best_validation_result.json", best_result)
    LOGGER.info("Best validation model: %s", best_result["name"])

    LOGGER.info("Tokenizing untouched test split for final evaluation.")
    test_tokens = tokenize_split(test_df, text_config)
    test_labels = make_labels(test_df)
    test_metrics = evaluate_checkpoint_on_test(
        Path(best_result["checkpoint_path"]),
        test_tokens=test_tokens,
        test_labels=test_labels,
        settings=settings,
        output_dir=args.output_dir,
    )
    LOGGER.info(
        "Final test | acc=%.4f precision=%.4f recall=%.4f f1=%.4f",
        test_metrics["accuracy"],
        test_metrics["precision"],
        test_metrics["recall"],
        test_metrics["f1"],
    )
    save_summary_markdown(
        output_dir=args.output_dir,
        eda=eda,
        split_summary=split_summary,
        results=results,
        best_result=best_result,
        test_metrics=test_metrics,
    )


if __name__ == "__main__":
    main()
