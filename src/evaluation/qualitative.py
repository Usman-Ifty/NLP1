import os
import json
import argparse
from typing import List

import torch
from torch.utils.data import DataLoader, random_split

from src.data.dataset import Seq2SeqJsonlDataset, collate_fn, SPECIAL_TOKENS
from src.models.seq2seq import Seq2Seq


def ids_to_text(spm, ids: List[int]) -> str:
    eos_id = SPECIAL_TOKENS["eos_id"]
    if eos_id in ids:
        ids = ids[: ids.index(eos_id)]
    return spm.decode(ids)


@torch.no_grad()
def dump_samples(ckpt: str, pairs: str, spm_model: str, n: int = 20, seed: int = 42):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Seq2SeqJsonlDataset(pairs, spm_model, max_len_src=256, max_len_tgt=256)
    total = len(dataset)
    n_train = int(total * 0.5)
    n_val = int(total * 0.25)
    n_test = total - n_train - n_val
    _, _, test_ds = random_split(dataset, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(test_ds, batch_size=1, shuffle=True, collate_fn=collate_fn)

    state = torch.load(ckpt, map_location=device)
    cfg = state.get("cfg")
    vocab_size = dataset.spm.vocab_size()
    model = Seq2Seq(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        embedding_dim=cfg["model"]["embedding_dim"],
        hidden_size=cfg["model"]["hidden_size"],
        encoder_layers=cfg["model"]["encoder_layers"],
        decoder_layers=cfg["model"]["decoder_layers"],
        dropout=cfg["model"]["dropout"],
        pad_id=SPECIAL_TOKENS["pad_id"],
    ).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()

    out = []
    for i, batch in enumerate(loader):
        if i >= n:
            break
        src = batch["src"].to(device)
        src_len = batch["src_len"].to(device)
        tgt_out = batch["tgt_out"].to(device)
        pred_ids = model.greedy_decode(src, src_len, bos_id=SPECIAL_TOKENS["bos_id"], eos_id=SPECIAL_TOKENS["eos_id"], max_len=256)
        src_txt = ids_to_text(dataset.spm, src[0].tolist())
        hyp_txt = ids_to_text(dataset.spm, pred_ids[0].tolist())
        ref_txt = ids_to_text(dataset.spm, tgt_out[0].tolist())
        out.append({"src": src_txt, "hyp": hyp_txt, "ref": ref_txt})

    print(json.dumps(out, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="runs/baseline/best.ckpt")
    ap.add_argument("--pairs", type=str, default="data/processed/pairs.jsonl")
    ap.add_argument("--spm_model", type=str, default="artifacts/spm/spm.model")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    dump_samples(args.ckpt, args.pairs, args.spm_model, n=args.n)


if __name__ == "__main__":
    main()


