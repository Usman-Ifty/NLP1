import json
import os
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset
import sentencepiece as spm


SPECIAL_TOKENS = {
    "pad_id": 0,
    "unk_id": 1,
    "bos_id": 2,
    "eos_id": 3,
}


class Seq2SeqJsonlDataset(Dataset):
    def __init__(self, jsonl_path: str, spm_model_path: str, max_len_src: int = 256, max_len_tgt: int = 256):
        self.records: List[Dict[str, str]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                if obj.get("src") and obj.get("tgt"):
                    self.records.append({"src": obj["src"], "tgt": obj["tgt"]})
        self.spm = spm.SentencePieceProcessor(model_file=spm_model_path)
        self.max_len_src = max_len_src
        self.max_len_tgt = max_len_tgt

    def __len__(self) -> int:
        return len(self.records)

    def _encode(self, text: str, add_bos: bool, add_eos: bool, max_len: int) -> List[int]:
        ids = self.spm.encode(text, out_type=int)
        if add_bos:
            ids = [SPECIAL_TOKENS["bos_id"]] + ids
        if add_eos:
            ids = ids + [SPECIAL_TOKENS["eos_id"]]
        return ids[:max_len]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        src_ids = self._encode(rec["src"], add_bos=False, add_eos=True, max_len=self.max_len_src)
        tgt_in_ids = self._encode(rec["tgt"], add_bos=True, add_eos=False, max_len=self.max_len_tgt)
        tgt_out_ids = self._encode(rec["tgt"], add_bos=False, add_eos=True, max_len=self.max_len_tgt)
        return {
            "src": torch.tensor(src_ids, dtype=torch.long),
            "tgt_in": torch.tensor(tgt_in_ids, dtype=torch.long),
            "tgt_out": torch.tensor(tgt_out_ids, dtype=torch.long),
        }


def pad_sequence(sequences: List[torch.Tensor], batch_first: bool = True, padding_value: int = 0) -> torch.Tensor:
    max_len = max(seq.size(0) for seq in sequences)
    padded = []
    for seq in sequences:
        pad_len = max_len - seq.size(0)
        if pad_len > 0:
            pad = torch.full((pad_len,), padding_value, dtype=seq.dtype)
            seq = torch.cat([seq, pad], dim=0)
        padded.append(seq)
    return torch.stack(padded, dim=0 if batch_first else 1)


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    pad_id = SPECIAL_TOKENS["pad_id"]
    src = pad_sequence([b["src"] for b in batch], padding_value=pad_id)
    tgt_in = pad_sequence([b["tgt_in"] for b in batch], padding_value=pad_id)
    tgt_out = pad_sequence([b["tgt_out"] for b in batch], padding_value=pad_id)
    src_len = torch.tensor([len(b["src"]) for b in batch], dtype=torch.long)
    tgt_len = torch.tensor([len(b["tgt_out"]) for b in batch], dtype=torch.long)
    return {
        "src": src,
        "tgt_in": tgt_in,
        "tgt_out": tgt_out,
        "src_len": src_len,
        "tgt_len": tgt_len,
    }


