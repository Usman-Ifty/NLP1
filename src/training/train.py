import os
import math
import json
import random
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import yaml
from tqdm import tqdm

from src.config import PATHS
from src.data.dataset import Seq2SeqJsonlDataset, collate_fn, SPECIAL_TOKENS
from src.models.seq2seq import Seq2Seq


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(cfg_path: str) -> Dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_checkpoint(state: Dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def train_epoch(model, loader, criterion, optimizer, device, teacher_forcing: float):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="train", leave=False):
        src = batch["src"].to(device)
        tgt_in = batch["tgt_in"].to(device)
        tgt_out = batch["tgt_out"].to(device)
        src_len = batch["src_len"].to(device)

        optimizer.zero_grad()
        logits = model(src, src_len, tgt_in)
        # Shifted cross-entropy
        loss = criterion(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in tqdm(loader, desc="val", leave=False):
        src = batch["src"].to(device)
        tgt_in = batch["tgt_in"].to(device)
        tgt_out = batch["tgt_out"].to(device)
        src_len = batch["src_len"].to(device)
        logits = model(src, src_len, tgt_in)
        loss = criterion(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
        total_loss += loss.item()
        total_tokens += tgt_out.numel()
    avg_loss = total_loss / max(len(loader), 1)
    ppl = math.exp(min(avg_loss, 20))
    return avg_loss, ppl


def main(config: str = os.path.join(PATHS.configs, "baseline.yaml")):
    cfg = load_config(config)
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spm_path = os.path.join(cfg["data"]["spm_dir"], "spm.model")
    dataset = Seq2SeqJsonlDataset(
        cfg["data"]["pairs_path"], spm_path, max_len_src=256, max_len_tgt=256
    )
    total_len = len(dataset)
    n_train = int(total_len * cfg["data"]["split"]["train"])
    n_val = int(total_len * cfg["data"]["split"]["val"])
    n_test = total_len - n_train - n_val
    train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test])

    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, collate_fn=collate_fn)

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

    criterion = nn.CrossEntropyLoss(ignore_index=SPECIAL_TOKENS["pad_id"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])

    best_val = float("inf")
    save_dir = cfg["training"]["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    for epoch in range(1, cfg["training"]["max_epochs"] + 1):
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, cfg["training"].get("teacher_forcing", 0.5)
        )
        val_loss, val_ppl = eval_epoch(model, val_loader, criterion, device)
        print(json.dumps({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_ppl": val_ppl}))
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint({"model_state": model.state_dict(), "cfg": cfg}, os.path.join(save_dir, "best.ckpt"))


if __name__ == "__main__":
    main()


