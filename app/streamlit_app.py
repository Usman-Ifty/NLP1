import streamlit as st
import os
import torch
from typing import List

from src.data.dataset import SPECIAL_TOKENS
from src.models.seq2seq import Seq2Seq
import sentencepiece as spm


st.set_page_config(page_title="Urdu → Roman Urdu NMT", page_icon="📝", layout="centered")


@st.cache_resource
def load_resources(ckpt_path: str, spm_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = spm.SentencePieceProcessor(model_file=spm_path)
    state = torch.load(ckpt_path, map_overrides={"cuda": "cpu"}, map_location=device)
    cfg = state["cfg"]
    vocab_size = sp.vocab_size()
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
    return model, sp, device


def encode(sp, text: str, add_bos: bool, add_eos: bool, max_len: int = 256) -> List[int]:
    ids = sp.encode(text, out_type=int)
    if add_bos:
        ids = [SPECIAL_TOKENS["bos_id"]] + ids
    if add_eos:
        ids = ids + [SPECIAL_TOKENS["eos_id"]]
    return ids[:max_len]


def decode(sp, ids: List[int]) -> str:
    if SPECIAL_TOKENS["eos_id"] in ids:
        ids = ids[: ids.index(SPECIAL_TOKENS["eos_id"])]
    return sp.decode(ids)


def main():
    st.title("Urdu → Roman Urdu (BiLSTM NMT)")
    st.caption("Loads your trained checkpoint for live inference.")

    ckpt_path = st.text_input("Checkpoint path", "runs/baseline/best.ckpt")
    spm_path = st.text_input("SentencePiece model", "artifacts/spm/spm.model")

    model, sp, device = None, None, None
    load = st.button("Load model")
    if load:
        if not (os.path.exists(ckpt_path) and os.path.exists(spm_path)):
            st.error("Invalid paths. Ensure both files exist.")
        else:
            model, sp, device = load_resources(ckpt_path, spm_path)
            st.success("Model loaded.")

    urdu_text = st.text_area("Urdu input", height=150, placeholder="یہاں اردو متن لکھیں…")
    if st.button("Translate"):
        if not urdu_text.strip():
            st.warning("Please enter some Urdu text.")
            return
        if model is None:
            if os.path.exists(ckpt_path) and os.path.exists(spm_path):
                model, sp, device = load_resources(ckpt_path, spm_path)
            else:
                st.error("Load the model first or provide valid paths.")
                return
        src_ids = encode(sp, urdu_text, add_bos=False, add_eos=True)
        src = torch.tensor([src_ids], dtype=torch.long, device=device)
        src_len = torch.tensor([len(src_ids)], dtype=torch.long, device=device)
        with torch.no_grad():
            pred = model.greedy_decode(src, src_len, bos_id=SPECIAL_TOKENS["bos_id"], eos_id=SPECIAL_TOKENS["eos_id"], max_len=256)
        roman = decode(sp, pred[0].tolist())
        st.subheader("Roman Urdu")
        st.write(roman)

    st.markdown("---")
    st.markdown("Try examples:")
    examples = [
        "ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے",
        "دل ہی تو ہے نہ سنگ و خشت، درد سے بھر نہ آئے کیوں",
        "کوئی امید بر نہیں آتی، کوئی صورت نظر نہیں آتی",
    ]
    for ex in examples:
        if st.button(f"Use: {ex[:22]}…"):
            st.session_state["urdu_text"] = ex



if __name__ == "__main__":
    main()


