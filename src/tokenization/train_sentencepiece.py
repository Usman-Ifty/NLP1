import json
import os
from typing import Iterable, Tuple

import sentencepiece as spm
import fire

from src.config import PATHS


def iter_texts(pairs_path: str) -> Iterable[str]:
    with open(pairs_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            src = obj.get("src", "")
            tgt = obj.get("tgt", "")
            if src:
                yield src
            if tgt:
                yield tgt


def write_corpus(pairs_path: str, out_txt: str) -> int:
    n = 0
    with open(out_txt, "w", encoding="utf-8") as w:
        for txt in iter_texts(pairs_path):
            w.write(txt.replace("\n", " ") + "\n")
            n += 1
    return n


def train_spm(pairs_path: str, out_dir: str, vocab_size: int = 8000, model_type: str = "bpe", character_coverage: float = 0.9995):
    os.makedirs(out_dir, exist_ok=True)
    corpus = os.path.join(out_dir, "corpus.txt")
    n = write_corpus(pairs_path, corpus)
    prefix = os.path.join(out_dir, "spm")
    spm.SentencePieceTrainer.Train(
        input=corpus,
        model_prefix=prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        input_sentence_size=1000000,
        shuffle_input_sentence=True,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=[],
    )
    print(f"Trained SentencePiece on {n} lines; saved to {prefix}.model/.vocab")


def main(pairs: str = None, out_dir: str = None, vocab_size: int = 8000, model_type: str = "bpe", character_coverage: float = 0.9995):
    pairs = pairs or os.path.join(PATHS.data_processed, "pairs.jsonl")
    out_dir = out_dir or os.path.join(PATHS.artifacts, "spm")
    train_spm(pairs, out_dir, vocab_size=vocab_size, model_type=model_type, character_coverage=character_coverage)


if __name__ == "__main__":
    fire.Fire(main)


