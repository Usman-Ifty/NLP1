## Urdu → Roman Urdu NMT (BiLSTM Encoder–Decoder)

This repository implements a sequence-to-sequence Neural Machine Translation system to transliterate/translate Urdu Ghazals into Roman Urdu using a BiLSTM encoder and a multi-layer LSTM decoder in PyTorch.

### Dataset
- Source: `urdu_ghazals_rekhta` (`https://github.com/amir9ume/urdu_ghazals_rekhta`)
- We extract Urdu (source) → Roman Urdu (target) pairs. If Roman Urdu is missing, we derive it via transliteration rules.

### Core Features
- Preprocessing: Urdu normalization, punctuation handling, rule-based transliteration (fallback) to Roman Urdu
- Tokenization: SentencePiece (BPE/Unigram) for source and target
- Model: BiLSTM encoder (2 layers) + LSTM decoder (4 layers) baseline
- Training: train/val/test split = 50/25/25, Adam optimizer, Cross-Entropy loss, label smoothing optional
- Evaluation: BLEU, perplexity, CER (Levenshtein). Qualitative samples included
- Experiments: sweep embedding dim, hidden size, layers, dropout, LR, batch size
- App: Streamlit UI for inference and demo

### Quickstart
1) Create environment and install requirements
```bash
pip install -r requirements.txt
```

2) Prepare data and tokenizers
```bash
python -m src.data.rekhta_download
python -m src.preprocess.build_pairs --dataset_dir data/raw/rekhta --out data/processed/pairs.jsonl
python -m src.tokenization.train_sentencepiece --in data/processed/pairs.jsonl --out_dir artifacts/spm
```

3) Train
```bash
python -m src.training.train --config configs/baseline.yaml
```

4) Evaluate
```bash
python -m src.evaluation.evaluate --ckpt runs/baseline/best.ckpt --data data/processed/pairs.jsonl
```

5) Streamlit app
```bash
streamlit run app/streamlit_app.py
```

### Repository Layout
```
app/                     # Streamlit app
artifacts/               # Tokenizers, checkpoints, etc. (created at runtime)
configs/                 # YAML configs for experiments
data/
  raw/                   # Downloaded dataset
  processed/             # Cleaned pairs, train/val/test
scripts/                 # Experiment runner scripts
src/
  config.py              # Paths, defaults, registry
  data/                  # Downloading/parsing utilities
  preprocess/            # Normalization + transliteration
  tokenization/          # SentencePiece training/utilities
  models/                # Seq2Seq implementations
  training/              # Train loops
  evaluation/            # Metrics and evaluation
```

### Notes
- External GPU resources (e.g., Kaggle) can be used; document your environment.
- Academic integrity is required. Cite sources where appropriate.


