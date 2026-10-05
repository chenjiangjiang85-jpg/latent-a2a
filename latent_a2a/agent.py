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
from .wire import (  # noqa: F401
    DIST_TYPE, LATENT_TYPE, MID_TYPE, TEXT_TYPE, pack_dist, pack_latent,
    unpack_dist, unpack_latent,
)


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
        sender_tokenizer: Optional[str] = None,  # required to RECEIVE dist parts
        dist_weight: float = 1.0,
        midlayer_bridge: Optional[Any] = None,  # trained MidLayerBridge (.pt)
        mid_layer: int = 16,        # sender layer shipped on the mid channel
        sender_layer: Optional[int] = None,   # None = last layer (measured BEST
        #   end-to-end: last=28.6% vs layer0=10.7%, even though layer 0 has far
        #   better bridge cosine 0.84 vs 0.55. Never pick this by cosine.)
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
        self.num_layers = int(self.model.config.num_hidden_layers)

        # receiver embedding table RMS, cached for norm calibration
        with torch.no_grad():
            emb = self.model.get_input_embeddings().weight.detach().float()
            self.embed_rms = float(torch.sqrt((emb ** 2).mean()))

        # For `dist` parts: the sender's ids must be decoded with the SENDER's
        # tokenizer, then re-encoded into ours. Cached because it is hot.
        self._sender_tok = None
        if sender_tokenizer:
            from transformers import AutoTokenizer

            self._sender_tok = AutoTokenizer.from_pretrained(
                sender_tokenizer, use_fast=True)
        self._piece_cache: Dict[int, str] = {}
        self.dist_weight = dist_weight
        # Which sender layer becomes the latent payload. Default = last layer:
        # it carries generation-time reasoning state and measured best
        # end-to-end (28.6% vs 10.7% for layer 0), despite layer 0 having much
        # better linear-translation cosine (0.84 vs 0.55).
        self.sender_layer = sender_layer
        # optional trained mid-layer adapter (the 92.9% arm)
        self.midlayer_bridge = midlayer_bridge
        self._mid_handles: List[Any] = []
        # which sender layer the mid channel ships (mid-layer, not last)
        self.mid_layer = mid_layer

    def sender_tok_decode(self, token_id: int) -> str:
        """Surface form of a sender token id, memoized."""
        if not self._sender_tok:
            raise RuntimeError(
                "receiver needs sender_tokenizer= to accept dist parts")
        piece = self._piece_cache.get(token_id)
        if piece is None:
            piece = self._sender_tok.decode([token_id], skip_special_tokens=True)
            self._piece_cache[token_id] = piece
        return piece

    # ------------------------------------------------------------- card ----
    def card(self) -> Dict[str, Any]:
        ch = None
        if self.role in ("sender", "both"):
            ch = {
                "hiddenDim": self.hidden_dim,
                "layer": (f"hidden_states[{self.sender_layer}]"
                          if self.sender_layer is not None
                          else "last_hidden_state"),
                "payload": "float16",
                "bridgeId": self.bridge.bridge_id if self.bridge else None,
                "preSampling": {"kind": "topk_logprobs", "defaultK": 32},
                "fallback": "text",
            }
        can_receive = self.role in ("receiver", "both")
        return {
            "name": self.name,
            "model": self.model_path,
            "role": self.role,
            "protocol": "a2a-1.0+latent/0.1",
            "latentChannel": ch,
            "canReceiveLatent": can_receive and self.bridge is not None,
            "canReceiveDist": can_receive and self._sender_tok is not None,
            "distWeight": self.dist_weight if self._sender_tok is not None else None,
            "midChannel": ({"layer": self.mid_layer, "payload": "float16"}
                           if self.role in ("sender", "both") else None),
            "canServeMid": self.role in ("sender", "both"),
            "canReceiveMid": can_receive and self.midlayer_bridge is not None,
        }

    # ------------------------------------------------------------ sender ----
    @torch.no_grad()
    def draft(
        self, prompt: str, max_new_tokens: Optional[int] = None,
        sender_layer: Optional[int] = None,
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
        lay = self.num_layers if sender_layer is None else sender_layer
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
            hidden_rows.append(out.hidden_states[lay][0, -1].float().cpu())
            logits = out.logits[0, -1]
        dt = time.time() - t0
        text = self.tok.decode(gen_ids, skip_special_tokens=True)
        if not hidden_rows:  # degenerate (immediate EOS) — use prompt state
            hidden_rows = [out.hidden_states[lay][0, -1].float().cpu()]
        S = torch.stack(hidden_rows).numpy().astype(np.float32)
        return text, S, dt

    @torch.no_grad()
    def draft_topk(
        self, prompt: str, max_new_tokens: Optional[int] = None, top_k: int = 32,
        sender_layer: Optional[int] = None,
    ) -> Tuple[str, np.ndarray, np.ndarray, float]:
        """Pre-sampling draft: capture BOTH the hidden state and the top-k
        distribution at every step, BEFORE the token is chosen.

        Why this matters: the video's claim is that the 17-bit token choice is
        an irreversible bottleneck. `draft()` records the state *after* the
        sample, so the discarded alternatives are already gone. Here we ship
        the top-k (logit, id) pairs as a separate latent payload, so the
        receiver gets the sender's actual uncertainty distribution rather than
        a single committed token.

        Returns (greedy_text, hidden[K, d], topk_logprobs[K, top_k], topk_ids[K, top_k],
        seconds).
        """
        k = max_new_tokens or self.max_new_tokens
        ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        gen_ids: List[int] = []
        lp_rows: List[np.ndarray] = []
        id_rows: List[np.ndarray] = []
        hidden_rows: List[torch.Tensor] = []
        t0 = time.time()
        lay = self.num_layers if sender_layer is None else sender_layer
        out = self.model(input_ids=ids, output_hidden_states=True, use_cache=True)
        past = out.past_key_values
        mask = torch.ones_like(ids, dtype=torch.long)
        logits = out.logits[0, -1]
        for _ in range(k):
            probs = torch.softmax(logits.float(), dim=-1)
            vals, idx = torch.topk(probs, top_k)
            lp_rows.append(torch.log(vals.clamp_min(1e-9)).cpu().numpy())
            id_rows.append(idx.cpu().numpy().astype(np.int32))
            if self.temperature and self.temperature > 0:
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
            hidden_rows.append(out.hidden_states[lay][0, -1].float().cpu())
            logits = out.logits[0, -1]
        dt = time.time() - t0
        text = self.tok.decode(gen_ids, skip_special_tokens=True)
        if not hidden_rows:
            hidden_rows = [out.hidden_states[lay][0, -1].float().cpu()]
        K = len(hidden_rows)
        topk_lp = np.stack(lp_rows[:K]) if len(lp_rows) >= K else np.stack(
            [lp_rows[-1]] * K)
        topk_id = np.stack(id_rows[:K]) if len(id_rows) >= K else np.stack(
            [id_rows[-1]] * K)
        return (text,
                torch.stack(hidden_rows).numpy().astype(np.float32),
                topk_lp.astype(np.float32),
                topk_id,
                dt)

    # ---------------------------------------------------------- receiver ----
    @torch.no_grad()
    def generate_text_batch(self, prompts: Sequence[str], max_new_tokens: int = 32,
                            temperature: float = 0.0) -> List[str]:
        """Batched generation (greedy when temperature <= 0). Left-padding."""
        if not prompts:
            return []
        old_side = self.tok.padding_side
        self.tok.padding_side = "left"
        try:
            enc = self.tok(list(prompts), return_tensors="pt", padding=True)
        finally:
            self.tok.padding_side = old_side
        ids = enc.input_ids.to(self.device)
        am = enc.attention_mask.to(self.device)
        gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=float(temperature),
                              top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        out = self.model.generate(input_ids=ids, attention_mask=am,
                                  pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
                                  **gen_kwargs)
        gen = out[:, ids.shape[1]:]
        return self.tok.batch_decode(gen, skip_special_tokens=True)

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
    def generate_with_dist_prefix(
        self,
        prompt: str,
        sender_logprobs: np.ndarray,
        sender_ids: np.ndarray,
        max_new_tokens: int,
        *,
        weight: float = 1.0,
    ) -> str:
        """Greedy/argmax decode while blending the sender's pre-sampling
        distribution into the receiver's own logits at every step.

        Cross-tokenizer mapping: each sender top-k id is decoded to its surface
        string, then re-encoded into receiver tokens; the sender logprob mass is
        spread evenly over the receiver tokens of that string. Mixed in log
        space: logits_r' = (1-w) * logits_r + w * sender_mass.

        This is the channel that carries the *alternatives* the token bottleneck
        would have destroyed — the receiver can prefer a token the sender ranked
        2nd or 3rd when its own distribution is undecided.
        """
        K, k = sender_logprobs.shape
        # Precompute the sender's mass per step, projected onto receiver tokens
        step_mass: List[torch.Tensor] = []
        for i in range(K):
            mass = torch.zeros(self.vocab_size, dtype=torch.float32)
            for j in range(k):
                piece = self.sender_tok_decode(int(sender_ids[i, j]))
                if not piece:
                    continue
                rtoks = self.tok(piece, add_special_tokens=False).input_ids
                if not rtoks:
                    continue
                share = float(np.exp(sender_logprobs[i, j])) / max(len(rtoks), 1)
                for t in rtoks:
                    if t < self.vocab_size:
                        mass[t] += share
            step_mass.append(mass)

        ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        out = self.model(input_ids=ids, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1].float()
        mask = torch.ones_like(ids, dtype=torch.long)
        gen: List[int] = []
        for step in range(max_new_tokens):
            if step < K:
                m = step_mass[step].to(logits.device)
                m = m / m.sum().clamp_min(1e-9)
                blended = torch.log(
                    (1.0 - weight) * torch.softmax(logits, -1)
                    + weight * m
                ).clamp_min(-30.0)
                nxt = int(blended.argmax(-1).item())
            else:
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
            logits = out.logits[0, -1].float()
        return self.tok.decode(gen, skip_special_tokens=True)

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
        dist_part: Optional[Dict[str, Any]] = None
        mid_part: Optional[Dict[str, Any]] = None
        text_chunks: List[str] = []
        for p in parts:
            t = p.get("type")
            if t == TEXT_TYPE:
                text_chunks.append(p.get("text", ""))
            elif t == LATENT_TYPE:
                latent_part = p
            elif t == DIST_TYPE:
                dist_part = p
            elif t == MID_TYPE:
                mid_part = p
            else:
                raise ValueError(f"unknown part type {t!r}")

        t0 = time.time()
        if dist_part is not None:
            # Pre-sampling distribution handoff: blend the sender's top-k
            # logprobs into the receiver's own next-token distribution at every
            # step. This is the channel that actually crosses the 17-bit
            # bottleneck — the receiver keeps the sender's alternatives.
            lp, ids = unpack_dist(dist_part)
            body = question or "\n".join(text_chunks).strip()
            reply = self.generate_with_dist_prefix(
                body, lp, ids, k, weight=self.dist_weight,
            )
            return {"reply": reply, "mode": "dist", "seconds": time.time() - t0}
        if mid_part is not None and self.midlayer_bridge is not None:
            # Trained mid-layer injection: the receiver sees ONLY its own tokens
            # for the question; the sender's intermediate-layer states arrive
            # through cross-attention adapters at receiver layers 6/13/20/27.
            # Nothing readable from the sender crosses the wire.
            from .midlayer import generate_with_injection
            from .wire import unpack_latent as _unpack_latent
            S = _unpack_latent(mid_part)                       # [K, d_s]
            st = torch.as_tensor(S, dtype=next(self.model.parameters()).dtype,
                                 device=self.device)[None]
            # The adapters were trained on exactly this framing
            # (train_midlayer.build_qa_dataset: f"Question: {q}"); a bare
            # question makes the receiver echo instead of answer.
            # Exact training framing: the adapters saw the receiver prompt
            # "Question: {q}\nAnswer:" with labels on everything after it.
            raw = question or "\n".join(text_chunks).strip()
            body = raw if raw.startswith("Question:") else f"Question: {raw}"
            if not body.rstrip().endswith("Answer:"):
                body = body.rstrip() + "\nAnswer:"
            ids = self.tok(body, return_tensors="pt").input_ids.to(self.device)
            am = torch.ones_like(ids)
            gids = generate_with_injection(self.model, self.midlayer_bridge,
                                           ids, st, am, max_new_tokens=k)
            reply = self.tok.decode(gids[0], skip_special_tokens=True)
            return {"reply": reply, "mode": "mid", "seconds": time.time() - t0}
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
            # Put the question FIRST and the draft after it. Appending
            # "Question: ...\nAnswer:" after a draft that already contains the
            # answer makes the receiver emit EOS immediately (empty reply).
            joined = "\n\n".join(c for c in text_chunks if c.strip())
            draft = joined.split("drafted:", 1)[-1].strip() if "drafted:" in joined \
                else joined
            prompt = (f"Question: {question}\n\n"
                      f"A stronger model drafted this answer:\n{draft}\n\n"
                      f"Answer the question concisely.\nAnswer:")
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
        include_latent: bool = True, include_dist: bool = True,
        include_mid: bool = False, top_k: int = 32,
    ) -> Dict[str, Any]:
        """Sender endpoint: question in -> text draft + latent and/or dist parts.

        `latent` = last-layer hidden per generated token (post-sampling).
        `dist`   = top-k logprobs + ids per step (PRE-sampling) — the channel
                   that crosses the token bottleneck.
        """
        mid_layer = getattr(self, "mid_layer", None)
        lay = self.sender_layer if self.sender_layer is not None else (
            mid_layer if mid_layer is not None else None)
        text, S, lp, sid, dt = self.draft_topk(question, max_new_tokens,
                                               top_k=top_k,
                                               sender_layer=lay)
        parts: List[Dict[str, Any]] = [{"type": TEXT_TYPE, "text": text}]
        nbytes = 0
        if self.role in ("sender", "both"):
            bid = self.bridge.bridge_id if self.bridge else "raw"
            if include_latent:
                part = pack_latent(S.astype(np.float16), bid)
                parts.append(part)
                nbytes += len(part["data"])
            if include_dist:
                dpart = pack_dist(lp, sid, self.vocab_size,
                                  self.vocab_size, bid)
                parts.append(dpart)
                nbytes += len(dpart["data"])
            if include_mid:
                # The mid adapters were trained on the sender's PROMPT forward at
                # layer `lay` (see train_midlayer.build_qa_dataset), not on the
                # per-generated-token states that S holds. Shipping S here made
                # the receiver echo the question instead of answering.
                raw_q = question or ""
                mp = (raw_q if raw_q.startswith("Question:") else f"Question: {raw_q}")
                if not mp.rstrip().endswith("Answer:"):
                    mp = mp.rstrip() + "\nAnswer:"
                mk = self.tok(mp, return_tensors="pt").input_ids.to(self.device)
                with torch.no_grad():
                    mo = self.model(input_ids=mk, output_hidden_states=True,
                                     use_cache=False)
                mid_states = mo.hidden_states[lay][0].float().cpu().numpy()
                mpart = pack_latent(mid_states.astype(np.float16),
                                    f"{bid}@L{lay}", part_type=MID_TYPE)
                parts.append(mpart)
                nbytes += len(mpart["data"])
        return {
            "reply": text,
            "parts": parts,
            "hidden_shape": list(S.shape),
            "dist_shape": list(lp.shape),
            "latent_b64_bytes": nbytes,
            "seconds": dt,
        }
