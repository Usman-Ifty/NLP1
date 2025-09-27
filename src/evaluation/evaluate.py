import os
import math
import json
import argparse
from typing import List, Tuple, Dict

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.data.dataset import Seq2SeqJsonlDataset, collate_fn, SPECIAL_TOKENS
from src.models.seq2seq import Seq2Seq


def compute_bleu(references: List[List[str]], hypotheses: List[List[str]], max_n: int = 4) -> float:
    # Simple corpus BLEU (Papineni) with add-one smoothing
    def ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
        return [tuple(tokens[i:i + n]) for i in range(0, max(0, len(tokens) - n + 1))]

    import math as _math

    weights = [1.0 / max_n] * max_n
    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    hyp_len = 0
    ref_len = 0

    for refs, hyp in zip(references, hypotheses):
        hyp_len += len(hyp)
        # Choose reference length closest to hypothesis (brevity penalty)
        ref_len += min((abs(len(ref) - len(hyp)), len(ref)) for ref in refs)[1]
        for n in range(1, max_n + 1):
            hyp_ngrams = ngrams(hyp, n)
            total_counts[n - 1] += max(len(hyp_ngrams), 1)
            hyp_counts: Dict[Tuple[str, ...], int] = {}
            for g in hyp_ngrams:
                hyp_counts[g] = hyp_counts.get(g, 0) + 1
            max_ref_counts: Dict[Tuple[str, ...], int] = {}
            for ref in refs:
                ref_counts: Dict[Tuple[str, ...], int] = {}
                for g in ngrams(ref, n):
                    ref_counts[g] = ref_counts.get(g, 0) + 1
                for g, c in ref_counts.items():
                    if c > max_ref_counts.get(g, 0):
                        max_ref_counts[g] = c
            clipped = 0
            for g, c in hyp_counts.items():
                clipped += min(c, max_ref_counts.get(g, 0))
            # add-one smoothing
            clipped_counts[n - 1] += (clipped + 1)
            total_counts[n - 1] += 1

    precisions = [(clipped_counts[i] / max(total_counts[i], 1)) for i in range(max_n)]
    if hyp_len == 0:
        return 0.0
    bp = 1.0 if hyp_len > ref_len else _math.exp(1 - ref_len / max(hyp_len, 1))
    score = bp * _math.exp(sum(w * (_math.log(p) if p > 0 else -9999) for w, p in zip(weights, precisions)))
    return float(score * 100.0)


def compute_cer(ref: str, hyp: str) -> int:
    # Return edit distance at character-level
    import Levenshtein  # python-levenshtein
    return Levenshtein.distance(ref, hyp)


def ids_to_text(spm, ids: List[int]) -> str:
    eos_id = SPECIAL_TOKENS["eos_id"]
    if eos_id in ids:
        ids = ids[: ids.index(eos_id)]
    return spm.decode(ids)


@torch.no_grad()
def evaluate_checkpoint(ckpt_path: str, pairs_path: str, spm_model_path: str, batch_size: int = 64, max_len: int = 256, limit: int = 0) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load dataset and split
    dataset = Seq2SeqJsonlDataset(pairs_path, spm_model_path, max_len_src=max_len, max_len_tgt=max_len)
    total_len = len(dataset)
    n_train = int(total_len * 0.5)
    n_val = int(total_len * 0.25)
    n_test = total_len - n_train - n_val
    _, _, test_ds = random_split(dataset, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(42))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # Load checkpoint
    state = torch.load(ckpt_path, map_location=device)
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

    criterion = torch.nn.CrossEntropyLoss(ignore_index=SPECIAL_TOKENS["pad_id"])

    all_refs: List[List[str]] = []
    all_hyps: List[List[str]] = []
    total_loss = 0.0
    total_tokens = 0

    iterator = test_loader
    if limit and limit > 0:
        iterator = [batch for i, batch in enumerate(test_loader) if i * batch_size < limit]

    for batch in tqdm(iterator, desc="eval", leave=False):
        src = batch["src"].to(device)
        tgt_in = batch["tgt_in"].to(device)
        tgt_out = batch["tgt_out"].to(device)
        src_len = batch["src_len"].to(device)

        # Loss / ppl
        logits = model(src, src_len, tgt_in)
        loss = criterion(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
        total_loss += loss.item()
        total_tokens += tgt_out.numel()

        # Decode
        pred_ids = model.greedy_decode(src, src_len, bos_id=SPECIAL_TOKENS["bos_id"], eos_id=SPECIAL_TOKENS["eos_id"], max_len=dataset.max_len_tgt)
        for i in range(src.size(0)):
            hyp = ids_to_text(dataset.spm, pred_ids[i].tolist())
            ref = ids_to_text(dataset.spm, tgt_out[i].tolist())
            all_hyps.append(hyp.split())
            all_refs.append([ref.split()])

    avg_loss = total_loss / max(len(test_loader), 1)
    ppl = math.exp(min(avg_loss, 20))
    bleu = compute_bleu(all_refs, all_hyps)

    # CER over first N examples to keep it light
    cer_chars = 0
    cer_total = 0
    limit = min(len(all_hyps), 2000)
    for j in range(limit):
        hyp = " ".join(all_hyps[j])
        ref = " ".join(all_refs[j][0])
        cer_chars += compute_cer(ref, hyp)
        cer_total += max(len(ref), 1)
    cer = (cer_chars / cer_total) if cer_total > 0 else 0.0

    return {"test_loss": avg_loss, "test_ppl": ppl, "bleu": bleu, "cer": cer}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="runs/baseline/best.ckpt")
    p.add_argument("--pairs", type=str, default="data/processed/pairs.jsonl")
    p.add_argument("--spm_model", type=str, default="artifacts/spm/spm.model")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--limit", type=int, default=0, help="Limit number of examples for a quick run")
    return p.parse_args()


def main():
    args = parse_args()
    metrics = evaluate_checkpoint(
        ckpt_path=args.ckpt,
        pairs_path=args.pairs,
        spm_model_path=args.spm_model,
        batch_size=args.batch_size,
        max_len=args.max_len,
        limit=args.limit,
    )
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()


