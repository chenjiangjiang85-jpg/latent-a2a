"""LatentAgent: a HF causal LM wrapped as an A2A endpoint.

Sender role   : `draft(question)` runs one greedy generation loop and captures
                the last-layer hidden state OF EACH GENERATED TOKEN — those
                rows are the "message". Only they leave the process (as fp16).
Receiver role : `respond(parts)` accepts text and/or latent parts. A latent
                part is translated by the receiver-side bridge, norm-calibrated,
                and prepended to the receiver's prompt embeddings as a
                continuous prefix (positions 0..K-1); models stay frozen.

Text parts remain valid everywhere — text is the fallback/auditable channel.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .bridge import Bridge
from .wire import LATENT_TYPE, TEXT_TYPE, pack_latent, unpack_latent


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_dtype():
    # fp32 on cpu/mps for numerical stability of small models; bf16 on cuda
    return torch.float32


class LatentAgent:
    def __init__(
        self,
        name: str,
        model_path: str,
        *,
        role: str = "receiver",            # "sender" | "receiver" | "both"
        bridge: Optional[Bridge] = None,
        device: Optional[str] = None,
        max_new_tokens: int = 48,
        temperature: float = 0.0,           # 0 = greedy, deterministic eval
        latent_position: str = "after",     # "after" question (best in A/B) | "before"
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.model_path = model_path
        self.role = role
        self.bridge = bridge
        self.device = device or pick_device()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        assert latent_position in ("before", "after")
        self.latent_position = latent_position

        self.tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=_load_dtype()
        )
        self.model.to(self.device).eval()
        self.hidden_dim = int(self.model.config.hidden_size)
        self.vocab_size = int(self.model.config.vocab_size)

        # receiver embedding table RMS, cached for norm calibration
        with torch.no_grad():
            emb = self.model.get_input_embeddings().weight.detach().float()
            self.embed_rms = float(torch.sqrt((emb ** 2).mean()))

    # ------------------------------------------------------------- card ----
    def card(self) -> Dict[str, Any]:
        ch = None
        if self.role in ("sender", "both"):
            ch = {
                "hiddenDim": self.hidden_dim,
                "layer": "last_hidden_state",
                "payload": "float16",
                "bridgeId": self.bridge.bridge_id if self.bridge else None,
                "fallback": "text",
            }
        return {
            "name": self.name,
            "model": self.model_path,
            "role": self.role,
            "protocol": "a2a-1.0+latent/0.1",
            "latentChannel": ch,
            "canReceiveLatent": self.role in ("receiver", "both") and self.bridge is not None,
        }

    # ------------------------------------------------------------ sender ----
    @torch.no_grad()
    def draft(
        self, prompt: str, max_new_tokens: Optional[int] = None
    ) -> Tuple[str, np.ndarray, float]:
        """Generate a message; return (text, hidden[K, d] fp32, seconds).

        Hidden rows are the last-layer state computed right after each
        generated token was consumed — i.e. the model's representation of
        its own message at every position.
        """
        k = max_new_tokens or self.max_new_tokens
        ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        gen_ids: List[int] = []
        t0 = time.time()
        out = self.model(input_ids=ids, output_hidden_states=True, use_cache=True)
        hidden_rows: List[torch.Tensor] = []
        logits = out.logits[0, -1]
        past = out.past_key_values
        mask = torch.ones_like(ids, dtype=torch.long)
        for _ in range(k):
            if self.temperature and self.temperature > 0:
                probs = torch.softmax(logits / self.temperature, dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
            else:
                nxt = int(logits.argmax(-1).item())
            if nxt == self.tok.eos_token_id:
                break
            gen_ids.append(nxt)
            step = torch.tensor([[nxt]], device=self.device)
            mask = torch.cat([mask, torch.ones((1, 1), dtype=torch.long,
                                               device=self.device)], dim=1)
            out = self.model(input_ids=step, attention_mask=mask,
                             past_key_values=past, output_hidden_states=True,
                             use_cache=True)
            past = out.past_key_values
            hidden_rows.append(out.hidden_states[-1][0, -1].float().cpu())
            logits = out.logits[0, -1]
        dt = time.time() - t0
        text = self.tok.decode(gen_ids, skip_special_tokens=True)
        if not hidden_rows:  # degenerate (immediate EOS) — use prompt state
            hidden_rows = [out.hidden_states[-1][0, -1].float().cpu()]
        S = torch.stack(hidden_rows).numpy().astype(np.float32)
        return text, S, dt

    # ---------------------------------------------------------- receiver ----
    @torch.no_grad()
    def generate_from_embeds(self, emb: np.ndarray, max_new_tokens: int) -> str:
        """Greedy decode conditioned on a prefix of embeddings [L, d_r] (KV-cached)."""
        full = torch.as_tensor(emb, dtype=torch.float32, device=self.device)[None]
        out = self.model(inputs_embeds=full, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1]
        mask = torch.ones(full.shape[:2], dtype=torch.long, device=self.device)
        gen: List[int] = []
        for _ in range(max_new_tokens):
            nxt = int(logits.argmax(-1).item())
            if nxt == self.tok.eos_token_id:
                break
            gen.append(nxt)
            mask = torch.cat([mask, torch.ones((1, 1), dtype=torch.long,
                                               device=self.device)], dim=1)
            out = self.model(input_ids=torch.tensor([[nxt]], device=self.device),
                             attention_mask=mask, past_key_values=past,
                             use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1]
        return self.tok.decode(gen, skip_special_tokens=True)

    @torch.no_grad()
    def generate_text(self, prompt: str, max_new_tokens: int) -> str:
        ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        out = self.model.generate(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )
        new = out[0][ids.shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True)

    @torch.no_grad()
    def respond(
        self,
        parts: Sequence[Dict[str, Any]],
        *,
        question: str = "",
        max_new_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Handle incoming task parts. Returns {'reply': str, 'mode': ...}."""
        k = max_new_tokens or self.max_new_tokens
        latent_part: Optional[Dict[str, Any]] = None
        text_chunks: List[str] = []
        for p in parts:
            t = p.get("type")
            if t == TEXT_TYPE:
                text_chunks.append(p.get("text", ""))
            elif t == LATENT_TYPE:
                latent_part = p
            else:
                raise ValueError(f"unknown part type {t!r}")

        t0 = time.time()
        if latent_part is not None and self.bridge is not None:
            S = unpack_latent(latent_part)                    # [K, d_s] fp16
            prefix = self.bridge.apply(S)                     # [K, d_r]
            body = question or "\n".join(text_chunks).strip()
            prompt_ids = self.tok(body, return_tensors="pt").input_ids.to(self.device)
            prompt_emb = (
                self.model.get_input_embeddings()(prompt_ids).float()
            )                                            # [1, L, d_r]
            pref = torch.as_tensor(prefix, dtype=prompt_emb.dtype,
                                   device=prompt_emb.device)[None]  # [1, K, d_r]
            # NOTE: no "\nAnswer:" cue here — real-token cues after the latent
            # prefix anchor the receiver back to its native distribution and
            # wash out the prefix (4/8 -> 1/8 in an 8-question A/B).
            if self.latent_position == "before":
                full = torch.cat([pref, prompt_emb], dim=1)
            else:  # question first, latent right before generation (A/B winner)
                full = torch.cat([prompt_emb, pref], dim=1)
            reply = self.generate_from_embeds(full[0].detach().cpu().numpy(), k)
            mode = "latent"
        elif text_chunks and question:
            prompt = "\n\n".join(text_chunks) + f"\n\nQuestion: {question}\nAnswer:"
            reply = self.generate_text(prompt, k)
            mode = "text"
        elif text_chunks:
            reply = self.generate_text("\n\n".join(text_chunks), k)
            mode = "text"
        else:
            reply = self.generate_text(question.rstrip() + "\nAnswer:", k)
            mode = "text"
        return {"reply": reply, "mode": mode, "seconds": time.time() - t0}

    # ---------------------------------------------------- sender reply ------
    def draft_reply(
        self, question: str, *, max_new_tokens: Optional[int] = None,
        include_latent: bool = True,
    ) -> Dict[str, Any]:
        """Sender endpoint: question in -> text draft + latent part out."""
        text, S, dt = self.draft(question, max_new_tokens)
        parts: List[Dict[str, Any]] = [{ "type": TEXT_TYPE, "text": text }]
        nbytes = 0
        if include_latent and self.role in ("sender", "both"):
            bid = self.bridge.bridge_id if self.bridge else "raw"
            part = pack_latent(S.astype(np.float16), bid)
            parts.append(part)
            nbytes = len(part["data"])
        return {
            "reply": text,
            "parts": parts,
            "hidden_shape": list(S.shape),
            "latent_b64_bytes": nbytes,
            "seconds": dt,
        }
