# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in Phase 2 `Lightning-5M` hook for the Qwen3.8 / Qwen4 hybrid GDN+QSA recipe.

Strictly opt-in (`enabled=False` by default): when disabled or omitted, zero extra
buffers, kernels, or graph nodes are introduced into `PreparedDecoder` / `QSAState`.

When enabled, exposes the exact `arm3` / `A11b-v2` recipe-side parameters aligned with
Helios's compiled SM120 cubin (`lightning_fp8_nope_stage1_scan`,
`lightning_virtual_mrope_scatter`, `keystone_flash_3way_autoboost_bf16_kernel`) and
`helios::offload::lightning_5m` / `helios::async_transfer::lightning_lookahead`:

- `arm3` NoPE-only Stage-1 FP8 E4M3FN indexer scan (`nope_slice=(64, 128)`, `K_cand=8192`,
  cold-brick-start sink exclusion, `0.00%` ReLU sign flips).
- Kobayashi `O(1)` `<= 1,024`-token dense suffix ring flush into the FP8 selector bank.
- Brick-scoped `jepa_gdn_ortho_sym_norm` (`gamma_gdn`) + Virtual MRoPE with `brick_gap`.
- `Keystone-AutoBoost` (`keystone_boost >= 1.0`, BOS-in-`R` invariant enforced).
- Calibrated `k in {1, 2, 3}` GDN-layer lookahead schedule (`Table 41` / `A11`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


LIGHTNING_5M_MAX_TOKENS: int = 5_000_000
LIGHTNING_PAGE_TOKENS: int = 64
LIGHTNING_K_CAND_DEFAULT: int = 8_192
LIGHTNING_TOP_K_PAGES_DEFAULT: int = 32
LIGHTNING_KOBAYASHI_SUFFIX_CAP: int = 1_024
LIGHTNING_DEFAULT_BRICK_GAP: int = 64
LIGHTNING_MAX_LOOKAHEAD_K: int = 3
LIGHTNING_NOPE_START: int = 64
LIGHTNING_NOPE_END: int = 128


@dataclass(frozen=True)
class LookaheadLayerSpec:
    """Calibrated per-QSA-layer GDN lookahead schedule (`A11` / `Table 41`)."""

    qsa_layer: int
    lookahead_k: int
    retro_attention_tokens: int = 0

    @property
    def trigger_layer(self) -> int:
        return self.qsa_layer - self.lookahead_k


# Live-calibrated Qwen4-35B-A3B (`40` layers = `30` GDN + `10` QSA) schedule from Table 41.
DEFAULT_QWEN4_LOOKAHEAD_SCHEDULE: tuple[LookaheadLayerSpec, ...] = (
    LookaheadLayerSpec(qsa_layer=3, lookahead_k=2, retro_attention_tokens=0),
    LookaheadLayerSpec(qsa_layer=7, lookahead_k=1, retro_attention_tokens=0),
    LookaheadLayerSpec(qsa_layer=11, lookahead_k=1, retro_attention_tokens=0),
    LookaheadLayerSpec(qsa_layer=15, lookahead_k=1, retro_attention_tokens=512),
    LookaheadLayerSpec(qsa_layer=19, lookahead_k=1, retro_attention_tokens=512),
    LookaheadLayerSpec(qsa_layer=23, lookahead_k=2, retro_attention_tokens=0),
    LookaheadLayerSpec(qsa_layer=27, lookahead_k=1, retro_attention_tokens=0),
    LookaheadLayerSpec(qsa_layer=31, lookahead_k=1, retro_attention_tokens=0),
    LookaheadLayerSpec(qsa_layer=35, lookahead_k=3, retro_attention_tokens=0),
    LookaheadLayerSpec(qsa_layer=39, lookahead_k=3, retro_attention_tokens=0),
)


@dataclass(frozen=True)
class Lightning5MConfig:
    """Opt-in `Lightning-5M` configuration mirroring Helios `kvlink::Lightning5MConfig`."""

    enabled: bool = False
    top_k_pages: int = LIGHTNING_TOP_K_PAGES_DEFAULT
    brick_gap: int = LIGHTNING_DEFAULT_BRICK_GAP
    keystone_boost: float = 1.0
    gamma_gdn: float = 1.0
    k_cand: int = LIGHTNING_K_CAND_DEFAULT
    nope_only_stage1: bool = True
    suffix_flush_cap: int = LIGHTNING_KOBAYASHI_SUFFIX_CAP
    lookahead_k: int = LIGHTNING_MAX_LOOKAHEAD_K
    compose_mode: str = "jepa_gdn_ortho_sym_norm"

    def validate(self) -> None:
        if not self.enabled:
            return
        if self.top_k_pages <= 0:
            raise ValueError("lightning_5m.top_k_pages must be >= 1")
        if self.brick_gap < 0:
            raise ValueError("lightning_5m.brick_gap must be >= 0")
        if self.keystone_boost < 1.0:
            raise ValueError("lightning_5m.keystone_boost must be >= 1.0")
        if not (0.0 <= self.gamma_gdn <= 1.0):
            raise ValueError("lightning_5m.gamma_gdn must be in [0.0, 1.0]")
        if self.k_cand <= 0:
            raise ValueError("lightning_5m.k_cand must be >= 1")
        if (
            self.suffix_flush_cap <= 0
            or self.suffix_flush_cap > LIGHTNING_KOBAYASHI_SUFFIX_CAP
            or self.suffix_flush_cap % LIGHTNING_PAGE_TOKENS != 0
        ):
            raise ValueError(
                f"lightning_5m.suffix_flush_cap must be a positive multiple of {LIGHTNING_PAGE_TOKENS} "
                f"and <= {LIGHTNING_KOBAYASHI_SUFFIX_CAP}"
            )
        if not (1 <= self.lookahead_k <= LIGHTNING_MAX_LOOKAHEAD_K):
            raise ValueError(
                f"lightning_5m.lookahead_k must be in 1..={LIGHTNING_MAX_LOOKAHEAD_K}"
            )

    @property
    def nope_slice(self) -> tuple[int, int]:
        return (LIGHTNING_NOPE_START, LIGHTNING_NOPE_END) if self.nope_only_stage1 else (0, LIGHTNING_NOPE_END)

    def to_mount_payload(self) -> dict[str, object]:
        """Serializes to the exact JSON object accepted by Helios `/v1/kv/mount` and `/v1/chat/completions`."""
        return {
            "enabled": self.enabled,
            "top_k_pages": self.top_k_pages,
            "brick_gap": self.brick_gap,
            "keystone_boost": self.keystone_boost,
            "gamma_gdn": self.gamma_gdn,
            "k_cand": self.k_cand,
            "nope_only_stage1": self.nope_only_stage1,
            "suffix_flush_cap": self.suffix_flush_cap,
            "lookahead_k": self.lookahead_k,
        }


@dataclass(frozen=True)
class VirtualMRoPEPageSlot:
    src_page: int
    dst_page: int
    brick_id: int
    orig_pos: int
    virtual_pos: int

    @property
    def delta_pos(self) -> int:
        return self.virtual_pos - self.orig_pos


def assert_bos_in_rest(
    brick_spans: Sequence[tuple[str, int, int]],
    anchor_brick: str | None,
    primer_tokens: int = LIGHTNING_PAGE_TOKENS,
) -> None:
    """Enforces Wave 5 A9 BOS-in-`R` invariant: token `0..primer_tokens` never enters `K`."""
    if anchor_brick is None:
        return
    guard_end = max(1, primer_tokens)
    for brick_id, start, end in brick_spans:
        if brick_id == anchor_brick and end > start and start < guard_end:
            raise ValueError(
                f"BOS/primer sink isolation violation: anchor brick {anchor_brick!r} "
                f"span [{start}, {end}) overlaps Rest sink [0, {guard_end})"
            )


def plan_brick_scoped_virtual_mrope(
    selected_pages: Iterable[tuple[int, int, int]],
    *,
    page_tokens: int = LIGHTNING_PAGE_TOKENS,
    brick_gap: int = LIGHTNING_DEFAULT_BRICK_GAP,
) -> list[VirtualMRoPEPageSlot]:
    """Assigns clean monotonic brick-scoped Virtual MRoPE positions with `brick_gap`.

    Each item in `selected_pages` is `(src_page, brick_id, orig_pos)`.
    """
    if page_tokens <= 0:
        raise ValueError("page_tokens must be positive")
    if brick_gap < 0:
        raise ValueError("brick_gap must be non-negative")
    slots: list[VirtualMRoPEPageSlot] = []
    cursor = 0
    prev_brick: int | None = None
    for dst_page, (src_page, brick_id, orig_pos) in enumerate(selected_pages):
        if prev_brick is not None and prev_brick != brick_id:
            cursor += brick_gap
        slots.append(
            VirtualMRoPEPageSlot(
                src_page=src_page,
                dst_page=dst_page,
                brick_id=brick_id,
                orig_pos=orig_pos,
                virtual_pos=cursor,
            )
        )
        cursor += page_tokens
        prev_brick = brick_id
    return slots


def resolve_lookahead_triggers(
    current_layer: int,
    config: Lightning5MConfig | None = None,
    schedule: Sequence[LookaheadLayerSpec] = DEFAULT_QWEN4_LOOKAHEAD_SCHEDULE,
) -> list[LookaheadLayerSpec]:
    """Returns QSA layers whose lookahead prefetch triggers at `current_layer`.

    Zero-overhead bypass: returns `[]` immediately when `config` is `None` or `not config.enabled`.
    """
    if config is None or not config.enabled:
        return []
    config.validate()
    triggers: list[LookaheadLayerSpec] = []
    for spec in schedule:
        eff_k = min(spec.lookahead_k, config.lookahead_k)
        if spec.qsa_layer - eff_k == current_layer:
            triggers.append(
                LookaheadLayerSpec(
                    qsa_layer=spec.qsa_layer,
                    lookahead_k=eff_k,
                    retro_attention_tokens=spec.retro_attention_tokens,
                )
            )
    return triggers
