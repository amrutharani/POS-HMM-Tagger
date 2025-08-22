# Part-of-Speech Sequence Modeling — HMM (Autumn 2025)

Custom Hidden Markov Model POS tagger trained on tagged sentences (Brown or any tagged corpus).
Implements:
- index-based vocabularies (50+ tokens even in the toy set) for fast integer lookups
- add-k smoothing for emissions/transitions
- Viterbi decoding
- simple hyperparameter sweep over smoothing values
- error analysis: most common tag confusions

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Train & evaluate on toy data
python src/train.py --train data/sample/train.tsv --dev data/sample/dev.tsv --model models/hmm.json

# Evaluate on held-out test
python src/evaluate.py --model models/hmm.json --test data/sample/test.tsv --report reports/test_report.json

# Tag raw text (space-separated tokens per line)
python src/tag.py --model models/hmm.json --input data/sample/raw.txt --output predictions.tsv
```

### Using NLTK Brown
If NLTK is installed:
```bash
python -c "import nltk; nltk.download('brown'); nltk.download('universal_tagset')"
python src/prepare_brown.py --out data/brown.tsv --max-sents 20000
```
Then train with `--train/--dev/--test` pointing to splits of `data/brown.tsv`.

## Data format
TSV with `token\ttag` per line and blank line between sentences.

## Structure
```
pos_hmm_tagger/
  ├── src/
  │   ├── hmm.py
  │   ├── io_utils.py
  │   ├── train.py
  │   ├── evaluate.py
  │   ├── tag.py
  │   └── prepare_brown.py  # optional helper
  ├── data/sample/
  ├── models/
  ├── reports/
  ├── requirements.txt
  ├── .gitignore
  └── README.md
```
