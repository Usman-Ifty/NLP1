from typing import Tuple

import torch
import torch.nn as nn


class EncoderBiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, src_tokens: torch.Tensor, src_lengths: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        embedded = self.embedding(src_tokens)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, src_lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs_packed, (h, c) = self.lstm(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs_packed, batch_first=True)
        return outputs, (h, c)  # outputs: [B, T, 2H]


class DecoderLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_size: int,
        num_layers: int = 4,
        dropout: float = 0.3,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, tgt_in_tokens: torch.Tensor, hidden: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        embedded = self.embedding(tgt_in_tokens)
        outputs, hidden = self.lstm(embedded, hidden)
        logits = self.output(outputs)
        return logits, hidden


class Seq2Seq(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embedding_dim: int,
        hidden_size: int,
        encoder_layers: int = 2,
        decoder_layers: int = 4,
        dropout: float = 0.3,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = EncoderBiLSTM(src_vocab_size, embedding_dim, hidden_size, encoder_layers, dropout, pad_id)
        self.decoder = DecoderLSTM(tgt_vocab_size, embedding_dim, hidden_size, decoder_layers, dropout, pad_id)
        # Bridge to map 2H (bi) to H for each decoder layer hidden/cell
        self.bridge_h = nn.Linear(hidden_size * 2, hidden_size)
        self.bridge_c = nn.Linear(hidden_size * 2, hidden_size)
        self.decoder_layers = decoder_layers

    def init_decoder_state(self, enc_h: torch.Tensor, enc_c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # enc_h: [2*L, B, H], enc_c: [2*L, B, H]
        # Combine directions by concatenation then project
        num_layers = enc_h.size(0) // 2
        batch, hidden = enc_h.size(1), enc_h.size(2)
        h_list = []
        c_list = []
        for l in range(num_layers):
            h_fw = enc_h[2 * l]
            h_bw = enc_h[2 * l + 1]
            c_fw = enc_c[2 * l]
            c_bw = enc_c[2 * l + 1]
            h_cat = torch.cat([h_fw, h_bw], dim=-1)
            c_cat = torch.cat([c_fw, c_bw], dim=-1)
            h_proj = torch.tanh(self.bridge_h(h_cat))
            c_proj = torch.tanh(self.bridge_c(c_cat))
            h_list.append(h_proj)
            c_list.append(c_proj)
        h0 = torch.stack(h_list, dim=0)
        c0 = torch.stack(c_list, dim=0)
        # If decoder has more layers than encoder, repeat last
        if h0.size(0) < self.decoder_layers:
            last_h = h0[-1:].repeat(self.decoder_layers - h0.size(0), 1, 1)
            last_c = c0[-1:].repeat(self.decoder_layers - c0.size(0), 1, 1)
            h0 = torch.cat([h0, last_h], dim=0)
            c0 = torch.cat([c0, last_c], dim=0)
        elif h0.size(0) > self.decoder_layers:
            h0 = h0[: self.decoder_layers]
            c0 = c0[: self.decoder_layers]
        return h0, c0

    def forward(self, src: torch.Tensor, src_len: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        enc_outputs, (enc_h, enc_c) = self.encoder(src, src_len)
        dec_init = self.init_decoder_state(enc_h, enc_c)
        logits, _ = self.decoder(tgt_in, dec_init)
        return logits  # [B, T, V]

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, src_len: torch.Tensor, bos_id: int, eos_id: int, max_len: int = 256) -> torch.Tensor:
        enc_outputs, (enc_h, enc_c) = self.encoder(src, src_len)
        h, c = self.init_decoder_state(enc_h, enc_c)
        batch = src.size(0)
        inputs = torch.full((batch, 1), bos_id, dtype=torch.long, device=src.device)
        outputs = []
        for _ in range(max_len):
            logits, (h, c) = self.decoder(inputs, (h, c))
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            outputs.append(next_token)
            inputs = next_token
        return torch.cat(outputs, dim=1)


