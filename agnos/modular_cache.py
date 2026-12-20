"""agnos/modular_cache.py — Modular Composable State Cartridge Cache (KV + Recurrent DeltaNet State).
Stores content-addressed (SHA-256) state cartridges for reusable prompt modules (system prompts,
repo maps, tool schemas, Tessera canvases) using q4_0_had compressed KV + recurrent S snapshots.
Supports both NemoChonk-95B BlockState and Qwen4-35B Qwen4LayerState.
"""
from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch

from agnos.kv_hadamard import dequantize_kv_q4_had, quantize_kv_q4_had


@dataclass
class ModuleCartridge:
    key: str
    token_len: int
    kv_q4: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    recr_states: Dict[int, Tuple]
    bytes_used: int
    created_at: float


class ModularStateCache:
    """Bounded LRU store of composable state cartridges keyed by exact token-sequence SHA-256."""

    def __init__(self, max_bytes: int = 8 * 1024**3):
        self.max_bytes = max_bytes
        self._store: OrderedDict[str, ModuleCartridge] = OrderedDict()
        self.bytes_used: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.tokens_saved: int = 0

    @staticmethod
    def hash_tokens(token_ids: List[int], namespace: str = "default") -> str:
        h = hashlib.sha256(namespace.encode("utf-8"))
        h.update(bytes(f":{len(token_ids)}:", "ascii"))
        h.update(torch.tensor(token_ids, dtype=torch.int32).numpy().tobytes())
        return h.hexdigest()[:24]

    def put_from_states(self, token_ids: List[int], states: list, namespace: str = "default") -> str:
        key = self.hash_tokens(token_ids, namespace=namespace)
        kv_q4 = {}
        recr = {}
        total_b = 0
        for bid, st in enumerate(states):
            if getattr(st, "k_cache", None) is not None and getattr(st, "kv_len", 0) > 0:
                L = int(st.kv_len)
                kp, ks = quantize_kv_q4_had(st.k_cache[0:1, :, :L, :])
                vp, vs = quantize_kv_q4_had(st.v_cache[0:1, :, :L, :])
                kv_q4[bid] = (kp.cpu(), ks.cpu(), vp.cpu(), vs.cpu())
                total_b += kp.nbytes + ks.nbytes + vp.nbytes + vs.nbytes
            if getattr(st, "S", None) is not None:
                S_c = st.S[0:1].to(torch.bfloat16).cpu()
                if hasattr(st, "conv_state") and st.conv_state is not None:
                    cs = st.conv_state[0:1].half().cpu()
                    recr[bid] = ("qwen4", S_c, cs)
                    total_b += S_c.nbytes + cs.nbytes
                elif getattr(st, "q_conv", None) is not None:
                    qc = st.q_conv[0:1].half().cpu()
                    kc = st.k_conv[0:1].half().cpu()
                    vc = st.v_conv[0:1].half().cpu()
                    recr[bid] = ("nemo", S_c, qc, kc, vc)
                    total_b += S_c.nbytes + qc.nbytes + kc.nbytes + vc.nbytes

        if key in self._store:
            self.bytes_used -= self._store.pop(key).bytes_used
        while self._store and (self.bytes_used + total_b) > self.max_bytes:
            _, ev = self._store.popitem(last=False)
            self.bytes_used -= ev.bytes_used

        self._store[key] = ModuleCartridge(
            key=key, token_len=len(token_ids), kv_q4=kv_q4, recr_states=recr,
            bytes_used=total_b, created_at=time.monotonic(),
        )
        self.bytes_used += total_b
        return key

    def mount_into_states(
        self,
        token_ids: List[int],
        states: list,
        device: torch.device,
        namespace: str = "default",
        kv_cap: int = 512,
    ) -> Optional[int]:
        """Mount a cached cartridge straight into live states in <1 ms; returns mounted token_len or None."""
        key = self.hash_tokens(token_ids, namespace=namespace)
        cart = self._store.get(key)
        if cart is None:
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        self.tokens_saved += cart.token_len
        for bid, (kp, ks, vp, vs) in cart.kv_q4.items():
            st = states[bid]
            k = dequantize_kv_q4_had(kp.to(device), ks.to(device))
            v = dequantize_kv_q4_had(vp.to(device), vs.to(device))
            L = k.shape[2]
            cap = max(int(kv_cap), L + 128)
            if st.k_cache is None or st.k_cache.shape[2] < cap:
                st.k_cache = torch.zeros((k.shape[0], k.shape[1], cap, k.shape[3]), dtype=k.dtype, device=device)
                st.v_cache = torch.zeros_like(st.k_cache)
                if hasattr(st, "kv_arange"):
                    st.kv_arange = torch.arange(cap, device=device, dtype=torch.int64)
            st.k_cache[:, :, :L, :] = k
            st.v_cache[:, :, :L, :] = v
            st.kv_len = L
        for bid, entry in cart.recr_states.items():
            st = states[bid]
            if entry[0] == "qwen4":
                _, S_c, cs = entry
                st.S = S_c.to(device, dtype=torch.bfloat16)
                st.conv_state = cs.to(device, dtype=torch.float16)
            else:
                _, S_c, qc, kc, vc = entry
                st.S = S_c.to(device, dtype=torch.float32)
                st.q_conv = qc.to(device, dtype=torch.float16)
                st.k_conv = kc.to(device, dtype=torch.float16)
                st.v_conv = vc.to(device, dtype=torch.float16)
        return cart.token_len

    def mount_prefix_into_states(
        self,
        prompt_ids: List[int],
        states: list,
        device: torch.device,
        namespace: str = "default",
        kv_cap: int = 512,
        prefix_lens: Tuple[int, ...] = (512, 256, 128, 64),
    ) -> int:
        """Try exact (prompt[:-1]) then longest cached prefix checkpoint; returns mounted token count (0 if miss)."""
        L = len(prompt_ids)
        if L < 16:
            return 0
        # 1. Exact prompt[:-1] match (leaves final token to produce logits)
        exact = prompt_ids[:-1]
        got = self.mount_into_states(exact, states, device, namespace=namespace, kv_cap=kv_cap)
        if got is not None:
            return got
        # 2. Prefix checkpoints (system prompt / repo header reuse)
        for plen in prefix_lens:
            if L > plen:
                key = self.hash_tokens(prompt_ids[:plen], namespace=namespace)
                if key in self._store:
                    got2 = self.mount_into_states(prompt_ids[:plen], states, device, namespace=namespace, kv_cap=kv_cap)
                    if got2 is not None:
                        return got2
        return 0

    def put_raw_cartridge(
        self,
        token_ids: List[int],
        recr_states: Dict[int, Tuple],
        bytes_used: int,
        namespace: str = "default",
    ) -> str:
        """Store an arbitrary exact-precision cartridge (e.g. BF16 KV + DFlash-2 ctx) with LRU eviction."""
        key = self.hash_tokens(token_ids, namespace=namespace)
        total_b = int(bytes_used)
        if key in self._store:
            self.bytes_used -= self._store.pop(key).bytes_used
        while self._store and (self.bytes_used + total_b) > self.max_bytes:
            _, ev = self._store.popitem(last=False)
            self.bytes_used -= ev.bytes_used
        self._store[key] = ModuleCartridge(
            key=key, token_len=len(token_ids), kv_q4={}, recr_states=recr_states,
            bytes_used=total_b, created_at=time.monotonic(),
        )
        self.bytes_used += total_b
        return key

    def get_raw_cartridge(self, token_ids: List[int], namespace: str = "default") -> Optional[ModuleCartridge]:
        """Retrieve a raw cartridge and account hit/tokens_saved/LRU."""
        key = self.hash_tokens(token_ids, namespace=namespace)
        cart = self._store.get(key)
        if cart is None:
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        self.tokens_saved += cart.token_len
        return cart
