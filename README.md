# IMDb LSTM Word2Vec Sentiment Classifier

This project trains sentiment classifiers for `IMDB Dataset.csv` using only LSTM-family models and Word2Vec embeddings. It does not use transformers, BERT, GPT, attention blocks, or transformer-style encoders.

Primary Colab deliverable: open and run `IMDB_LSTM_Word2Vec_Colab_SelfContained.ipynb` from top to bottom. It downloads the IMDb dataset with KaggleHub and contains all modeling code inside the notebook, so it does not depend on `train_imdb_lstm_word2vec.py`.

Local reusable-script version: `IMDB_LSTM_Word2Vec_Notebook.ipynb` imports utilities from `train_imdb_lstm_word2vec.py`.

## Local EDA Findings

The dataset was inspected before writing the pipeline:

- Schema: `review`, `sentiment`
- Rows: `50,000`
- Labels: `25,000` positive and `25,000` negative
- Missing values: none
- Exact duplicate rows: `418`
- Duplicate review label conflicts: none
- Rows after dropping duplicate reviews: `49,582`
- Post-dedup labels: `24,884` positive and `24,698` negative
- Word lengths: median `176`, p90 `459`, p95 `601`, p97.5 `747`, p99 `919`, max `2,497`
- HTML or entity patterns: `29,202` reviews, mostly `<br />`
- Contractions: `43,715` reviews
- Negation patterns: `44,373` reviews
- URLs: `195` reviews
- Emoji: `1` review
- Non-ASCII characters: `4,660` reviews
- Uppercase-heavy reviews: `3`
- Punctuation-heavy reviews: `13,760`

The duplicate reviews are removed before splitting so identical reviews cannot leak across train, validation, and test splits.

## Preprocessing Decisions

- Lowercasing is enabled because full uppercase reviews are extremely rare; this reduces vocabulary sparsity with little loss.
- HTML stripping is enabled because `<br />` and entities are formatting noise in more than half of the dataset.
- URL strings are replaced with a `urltoken` token because the exact URL is rare and usually not sentiment-bearing.
- Contractions are expanded so `didn't like` becomes `did not like`; this keeps negation visible to Word2Vec and the LSTM.
- Stopwords are not removed. Words such as `not`, `no`, `never`, `but`, and modal verbs can change polarity.
- Stemming and lemmatization are not used by default because they can distort names, quoted lines, and polarity-bearing phrasing while Word2Vec plus LSTM can learn related forms.
- Sentiment punctuation is kept in a compact form: `!`, `?`, and `ellipsis`.
- Long reviews use head-tail truncation so the model sees both the opening and conclusion instead of only the first chunk.

## Install

Use Python 3.10 or 3.11 with PyTorch support:

```powershell
pip install -r requirements.txt
```

## Run

Colab/self-contained notebook workflow:

```powershell
jupyter notebook IMDB_LSTM_Word2Vec_Colab_SelfContained.ipynb
```

Local utility-based notebook workflow:

```powershell
jupyter notebook IMDB_LSTM_Word2Vec_Notebook.ipynb
```

Quick environment check:

```powershell
python train_imdb_lstm_word2vec.py --data-path "IMDB Dataset.csv" --plan smoke
```

Standard experiment search:

```powershell
python train_imdb_lstm_word2vec.py --data-path "IMDB Dataset.csv" --plan standard --output-dir outputs/imdb_lstm_word2vec
```

Larger search:

```powershell
python train_imdb_lstm_word2vec.py --data-path "IMDB Dataset.csv" --plan full --epochs 15 --output-dir outputs/imdb_lstm_word2vec_full
```

## Outputs

The script writes:

- `eda.json`
- `split_summary.json`
- `experiment_plan.json`
- per-model checkpoints and training curves under `experiments/`
- `validation_results.csv`
- `best_validation_result.json`
- `final_test_metrics.json`
- `final_test_confusion_matrix.csv`
- `best_summary.md`

The test split is only evaluated once, after the best model is selected by validation F1 with validation accuracy as a tie-breaker.
