"""Analytical-gradient NumPy Actor-Critic Neural Policy Network for 4-Layer Minimum-Area DDR RL.

Implements ``MLPActorCritic`` with a 2-layer ``tanh`` shared trunk (``state_dim -> 64 -> 64``),
orthogonal / Xavier initialization, genuine Adam moment buffers (``m``, ``v``) with global L2
gradient clipping, advantage-weighted offline behavioral cloning, clipped PPO + entropy + MSE
value + Elite-Replay updates, and portable ``.npz`` + ``.json`` checkpointing across 4 heads:

1. ``PlacementHead``: 5 continuous Gaussian actions mapped via ``sigmoid`` to physical SoC-DDR
   placement bounds (``dram_c2c_mm``, ``ctrl_to_dram_dy_mm``, ``ctrl_lateral_dx_mm``,
   ``dram_stagger_dy_mm``, ``edge_clearance_mm``), supporting overrides for 4-DRAM Kintex-7.
2. ``ChannelPlanHead``: 8 continuous Gaussian actions controlling routing channel softboxes,
   Steiner hub offset, corridor stiffness, ``In2.Cu`` void avoidance, DQS margin, and accordion bay amplitude.
3. ``FanoutRouteHead``: 2 discrete Categorical softmax actions (``fanout_strategy``, ``routing_style``)
   plus 5 continuous Gaussian actions (``neck_collar_scale``, ``via_cost``, ``spread_cost``,
   ``ortho_layer_bias``, ``elastic_tauten_rounds``).
4. ``ValueHead``: scalar state-value estimator ``V(s)``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..rl_dataset.schema import RLStateFeatures, load_trajectories_jsonl

LOG_2PI: float = math.log(2.0 * math.pi)
DEFAULT_STATE_DIM: int = len(RLStateFeatures.FEATURE_NAMES)
RAW_ACTION_DIM: int = 20

PLACEMENT_ACTION_NAMES: Tuple[str, ...] = (
    "dram_c2c_mm",
    "ctrl_to_dram_dy_mm",
    "ctrl_lateral_dx_mm",
    "dram_stagger_dy_mm",
    "edge_clearance_mm",
)

ZYNQ7020_PLACEMENT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "dram_c2c_mm": (14.2, 20.6),
    "ctrl_to_dram_dy_mm": (15.8, 21.2),
    "ctrl_lateral_dx_mm": (-3.8, 3.8),
    "dram_stagger_dy_mm": (-1.6, 1.6),
    "edge_clearance_mm": (0.55, 0.65),
}

KINTEX7_PLACEMENT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "dram_c2c_mm": (15.4, 21.6),
    "ctrl_to_dram_dy_mm": (28.0, 35.6),
    "ctrl_lateral_dx_mm": (-5.5, 5.5),
    "dram_stagger_dy_mm": (-1.6, 1.6),
    "edge_clearance_mm": (0.55, 0.65),
}

CHANNEL_PLAN_ACTION_NAMES: Tuple[str, ...] = (
    "softbox_pad_lateral_mm",
    "softbox_pad_far_mm",
    "softbox_out_penalty",
    "hub_normal_offset_ratio",
    "corridor_penalty_scale",
    "in2_void_penalty",
    "dqs_margin_mm",
    "max_accordion_amplitude_mm",
)

CHANNEL_PLAN_BOUNDS: Dict[str, Tuple[float, float]] = {
    "softbox_pad_lateral_mm": (1.6, 7.5),
    "softbox_pad_far_mm": (3.8, 13.5),
    "softbox_out_penalty": (8.0, 45.0),
    "hub_normal_offset_ratio": (0.30, 0.62),
    "corridor_penalty_scale": (0.5, 1.8),
    "in2_void_penalty": (6.0, 26.0),
    "dqs_margin_mm": (0.35, 0.70),
    "max_accordion_amplitude_mm": (2.6, 4.8),
}

FANOUT_STRATEGIES: Tuple[str, ...] = (
    "coupled_2via",
    "coupled_flex0via",
    "oer_pinswap",
)

ROUTING_STYLES: Tuple[str, ...] = (
    "compact",
    "corridor",
)

FANOUT_ROUTE_CONT_NAMES: Tuple[str, ...] = (
    "neck_collar_scale",
    "via_cost",
    "spread_cost",
    "ortho_layer_bias",
    "elastic_tauten_rounds",
)

FANOUT_ROUTE_CONT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "neck_collar_scale": (0.88, 1.18),
    "via_cost": (240.0, 560.0),
    "spread_cost": (1.0, 6.0),
    "ortho_layer_bias": (0.0, 8.0),
    "elastic_tauten_rounds": (2.0, 5.0),
}

# Raw action vector slice layout (length = 20):
#   [0:5]   -> PlacementHead continuous pre-sigmoid latents (5)
#   [5:13]  -> ChannelPlanHead continuous pre-sigmoid latents (8)
#   [13]    -> FanoutRouteHead discrete fanout_strategy index in {0, 1, 2}
#   [14]    -> FanoutRouteHead discrete routing_style index in {0, 1}
#   [15:20] -> FanoutRouteHead continuous pre-sigmoid latents (5)
SLICE_PLACEMENT = slice(0, 5)
SLICE_CHANNEL = slice(5, 13)
IDX_FANOUT_STRATEGY = 13
IDX_ROUTING_STYLE = 14
SLICE_FANOUT_CONT = slice(15, 20)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable elementwise logistic sigmoid."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_x = np.exp(arr[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def _logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Inverse sigmoid mapping ``p in (0, 1)`` to unconstrained latent coordinates."""
    clipped = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax on 2D array ``(B, K)``."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise log-softmax on 2D array ``(B, K)``."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_z


def _init_weight(
    in_dim: int,
    out_dim: int,
    *,
    gain: float,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Initialize weight matrix ``(in_dim, out_dim)`` with orthogonal or Xavier weights."""
    mode_norm = str(mode).strip().lower()
    if mode_norm == "xavier":
        std = float(gain) * math.sqrt(2.0 / float(max(1, in_dim + out_dim)))
        return rng.normal(0.0, std, size=(in_dim, out_dim)).astype(np.float64)
    if mode_norm != "orthogonal":
        raise ValueError(f"Unsupported init_mode={mode!r}; expected 'orthogonal' or 'xavier'")
    raw = rng.standard_normal((in_dim, out_dim)).astype(np.float64)
    u, _, vt = np.linalg.svd(raw, full_matrices=False)
    ortho = u if u.shape == (in_dim, out_dim) else vt
    return (float(gain) * ortho).astype(np.float64)


def _normalize_bounds_array(
    names: Sequence[str],
    bounds_map: Mapping[str, Tuple[float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert ordered ``{name: (low, high)}`` mapping to ``(lows, highs)`` ``float64`` vectors."""
    lows = np.empty(len(names), dtype=np.float64)
    highs = np.empty(len(names), dtype=np.float64)
    for idx, key in enumerate(names):
        if key not in bounds_map:
            raise KeyError(f"Missing bound specification for action dimension {key!r}")
        lo, hi = bounds_map[key]
        lo_f, hi_f = float(lo), float(hi)
        if not (math.isfinite(lo_f) and math.isfinite(hi_f) and hi_f > lo_f):
            raise ValueError(f"Invalid bounds for {key!r}: ({lo}, {hi})")
        lows[idx] = lo_f
        highs[idx] = hi_f
    return lows, highs


@dataclass(frozen=True)
class PlacementAction:
    """Decoded physical 2D SoC-relative DDR placement parameters."""

    dram_c2c_mm: float
    ctrl_to_dram_dy_mm: float
    ctrl_lateral_dx_mm: float
    dram_stagger_dy_mm: float
    edge_clearance_mm: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "dram_c2c_mm": round(float(self.dram_c2c_mm), 4),
            "ctrl_to_dram_dy_mm": round(float(self.ctrl_to_dram_dy_mm), 4),
            "ctrl_lateral_dx_mm": round(float(self.ctrl_lateral_dx_mm), 4),
            "dram_stagger_dy_mm": round(float(self.dram_stagger_dy_mm), 4),
            "edge_clearance_mm": round(float(self.edge_clearance_mm), 4),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlacementAction":
        return cls(
            dram_c2c_mm=float(data["dram_c2c_mm"]),
            ctrl_to_dram_dy_mm=float(data["ctrl_to_dram_dy_mm"]),
            ctrl_lateral_dx_mm=float(data["ctrl_lateral_dx_mm"]),
            dram_stagger_dy_mm=float(data["dram_stagger_dy_mm"]),
            edge_clearance_mm=float(data["edge_clearance_mm"]),
        )


@dataclass(frozen=True)
class ChannelPlanAction:
    """Decoded physical routing-channel & softbox envelope planning parameters."""

    softbox_pad_lateral_mm: float
    softbox_pad_far_mm: float
    softbox_out_penalty: float
    hub_normal_offset_ratio: float
    corridor_penalty_scale: float
    in2_void_penalty: float
    dqs_margin_mm: float
    max_accordion_amplitude_mm: float

    @property
    def softbox_out_penalty_int(self) -> int:
        return int(round(float(self.softbox_out_penalty)))

    @property
    def in2_void_penalty_int(self) -> int:
        return int(round(float(self.in2_void_penalty)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "softbox_pad_lateral_mm": round(float(self.softbox_pad_lateral_mm), 4),
            "softbox_pad_far_mm": round(float(self.softbox_pad_far_mm), 4),
            "softbox_out_penalty": round(float(self.softbox_out_penalty), 4),
            "softbox_out_penalty_int": self.softbox_out_penalty_int,
            "hub_normal_offset_ratio": round(float(self.hub_normal_offset_ratio), 4),
            "corridor_penalty_scale": round(float(self.corridor_penalty_scale), 4),
            "in2_void_penalty": round(float(self.in2_void_penalty), 4),
            "in2_void_penalty_int": self.in2_void_penalty_int,
            "dqs_margin_mm": round(float(self.dqs_margin_mm), 4),
            "max_accordion_amplitude_mm": round(float(self.max_accordion_amplitude_mm), 4),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChannelPlanAction":
        return cls(
            softbox_pad_lateral_mm=float(data["softbox_pad_lateral_mm"]),
            softbox_pad_far_mm=float(data["softbox_pad_far_mm"]),
            softbox_out_penalty=float(data["softbox_out_penalty"]),
            hub_normal_offset_ratio=float(data["hub_normal_offset_ratio"]),
            corridor_penalty_scale=float(data["corridor_penalty_scale"]),
            in2_void_penalty=float(data["in2_void_penalty"]),
            dqs_margin_mm=float(data["dqs_margin_mm"]),
            max_accordion_amplitude_mm=float(data["max_accordion_amplitude_mm"]),
        )


@dataclass(frozen=True)
class FanoutRouteAction:
    """Decoded discrete fan-out/routing styles and continuous C++ router / elastic parameters."""

    fanout_strategy: str
    routing_style: str
    neck_collar_scale: float
    via_cost: float
    spread_cost: float
    ortho_layer_bias: float
    elastic_tauten_rounds: float

    @property
    def via_cost_int(self) -> int:
        return int(round(float(self.via_cost)))

    @property
    def spread_cost_int(self) -> int:
        return int(round(float(self.spread_cost)))

    @property
    def ortho_layer_bias_int(self) -> int:
        return int(round(float(self.ortho_layer_bias)))

    @property
    def elastic_tauten_rounds_int(self) -> int:
        return int(round(float(self.elastic_tauten_rounds)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fanout_strategy": str(self.fanout_strategy),
            "routing_style": str(self.routing_style),
            "neck_collar_scale": round(float(self.neck_collar_scale), 4),
            "via_cost": round(float(self.via_cost), 4),
            "via_cost_int": self.via_cost_int,
            "spread_cost": round(float(self.spread_cost), 4),
            "spread_cost_int": self.spread_cost_int,
            "ortho_layer_bias": round(float(self.ortho_layer_bias), 4),
            "ortho_layer_bias_int": self.ortho_layer_bias_int,
            "elastic_tauten_rounds": round(float(self.elastic_tauten_rounds), 4),
            "elastic_tauten_rounds_int": self.elastic_tauten_rounds_int,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FanoutRouteAction":
        return cls(
            fanout_strategy=str(data["fanout_strategy"]),
            routing_style=str(data["routing_style"]),
            neck_collar_scale=float(data["neck_collar_scale"]),
            via_cost=float(data["via_cost"]),
            spread_cost=float(data["spread_cost"]),
            ortho_layer_bias=float(data["ortho_layer_bias"]),
            elastic_tauten_rounds=float(data["elastic_tauten_rounds"]),
        )


@dataclass(frozen=True)
class DecodedRL4LayerAction:
    """Unified decoded 4-layer placement, channel-plan, and fan-out/routing action."""

    placement: PlacementAction
    channel_plan: ChannelPlanAction
    fanout_route: FanoutRouteAction
    raw_action: Tuple[float, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "placement": self.placement.to_dict(),
            "channel_plan": self.channel_plan.to_dict(),
            "fanout_route": self.fanout_route.to_dict(),
            "raw_action": [round(float(v), 6) for v in self.raw_action],
        }

    def to_flat_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        out.update(self.placement.to_dict())
        out.update(self.channel_plan.to_dict())
        out.update(self.fanout_route.to_dict())
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DecodedRL4LayerAction":
        return cls(
            placement=PlacementAction.from_dict(data["placement"]),
            channel_plan=ChannelPlanAction.from_dict(data["channel_plan"]),
            fanout_route=FanoutRouteAction.from_dict(data["fanout_route"]),
            raw_action=tuple(float(v) for v in data.get("raw_action", (0.0,) * RAW_ACTION_DIM)),
        )


class _ContinuousGaussianHeadBase:
    """Shared analytical Gaussian policy head ``u ~ N(h @ W + b, diag(exp(2 * log_std)))``."""

    action_names: Tuple[str, ...]

    def __init__(
        self,
        prefix: str,
        hidden_dim: int,
        action_names: Tuple[str, ...],
        bounds: Mapping[str, Tuple[float, float]],
        *,
        init_mode: str = "orthogonal",
        init_log_std: float = -0.35,
        rng: np.random.Generator,
    ) -> None:
        self.prefix = str(prefix)
        self.hidden_dim = int(hidden_dim)
        self.action_names = tuple(action_names)
        self.action_dim = len(self.action_names)
        self.bounds_dict: Dict[str, Tuple[float, float]] = {
            k: (float(bounds[k][0]), float(bounds[k][1])) for k in self.action_names
        }
        self.lows, self.highs = _normalize_bounds_array(self.action_names, self.bounds_dict)
        self.W = _init_weight(self.hidden_dim, self.action_dim, gain=0.01, mode=init_mode, rng=rng)
        self.b = np.zeros(self.action_dim, dtype=np.float64)
        self.log_std = np.full(self.action_dim, float(init_log_std), dtype=np.float64)

    def named_parameters(self) -> Dict[str, np.ndarray]:
        return {
            f"{self.prefix}.W": self.W,
            f"{self.prefix}.b": self.b,
            f"{self.prefix}.log_std": self.log_std,
        }

    def forward(self, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(mu, std)`` for hidden activations ``h`` of shape ``(B, hidden_dim)``."""
        mu = h @ self.W + self.b
        std = np.exp(self.log_std)
        return mu, std

    def sample_raw(
        self,
        h: np.ndarray,
        *,
        deterministic: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        mu, std = self.forward(h)
        if deterministic:
            return mu.copy()
        gen = rng if rng is not None else np.random.default_rng()
        noise = gen.standard_normal(size=mu.shape).astype(np.float64)
        return mu + noise * std[None, :]

    def log_prob_and_entropy(
        self,
        h: np.ndarray,
        u: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Compute per-sample ``(log_prob, entropy, cache)`` for latent actions ``u`` ``(B, D)``."""
        mu = h @ self.W + self.b
        std = np.exp(self.log_std)
        eps = (u - mu) / std[None, :]
        log_p = np.sum(-0.5 * (eps * eps) - self.log_std[None, :] - 0.5 * LOG_2PI, axis=-1)
        ent_scalar = float(np.sum(0.5 + 0.5 * LOG_2PI + self.log_std))
        ent = np.full(h.shape[0], ent_scalar, dtype=np.float64)
        cache = {"h": h, "mu": mu, "std": std, "eps": eps}
        return log_p, ent, cache

    def backward(
        self,
        d_log_p: np.ndarray,
        d_ent: np.ndarray,
        cache: Mapping[str, np.ndarray],
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Backpropagate ``dL/d(log_p)`` ``(B,)`` and ``dL/d(ent)`` ``(B,)`` to ``dh`` and parameter grads."""
        h = cache["h"]
        std = cache["std"]
        eps = cache["eps"]

        # d(log_p_i)/d(mu_ij) = eps_ij / std_j
        d_mu = d_log_p[:, None] * (eps / std[None, :])
        # d(log_p_i)/d(log_std_j) = eps_ij^2 - 1; d(ent_i)/d(log_std_j) = 1
        d_log_std = np.sum(d_log_p[:, None] * (eps * eps - 1.0), axis=0) + np.sum(d_ent) * np.ones_like(
            self.log_std
        )

        dW = h.T @ d_mu
        db = np.sum(d_mu, axis=0)
        dh = d_mu @ self.W.T
        grads = {
            f"{self.prefix}.W": dW,
            f"{self.prefix}.b": db,
            f"{self.prefix}.log_std": d_log_std,
        }
        return dh, grads

    def decode_to_array(
        self,
        u: np.ndarray,
        *,
        bounds_override: Optional[Mapping[str, Tuple[float, float]]] = None,
    ) -> np.ndarray:
        if bounds_override is not None:
            merged = dict(self.bounds_dict)
            for k, v in bounds_override.items():
                if k in merged:
                    merged[k] = (float(v[0]), float(v[1]))
            lows, highs = _normalize_bounds_array(self.action_names, merged)
        else:
            lows, highs = self.lows, self.highs
        sig = _sigmoid(u)
        return lows + (highs - lows) * sig

    def encode_physical(
        self,
        phys_values: Mapping[str, float],
        *,
        bounds_override: Optional[Mapping[str, Tuple[float, float]]] = None,
    ) -> np.ndarray:
        if bounds_override is not None:
            merged = dict(self.bounds_dict)
            for k, v in bounds_override.items():
                if k in merged:
                    merged[k] = (float(v[0]), float(v[1]))
            lows, highs = _normalize_bounds_array(self.action_names, merged)
        else:
            lows, highs = self.lows, self.highs
        vals = np.array([float(phys_values[k]) for k in self.action_names], dtype=np.float64)
        frac = (vals - lows) / np.maximum(highs - lows, 1e-9)
        return _logit(frac)


class PlacementHead(_ContinuousGaussianHeadBase):
    """5-D continuous Gaussian head for SoC-relative DDR placement bounds."""

    def __init__(
        self,
        hidden_dim: int = 64,
        placement_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        *,
        init_mode: str = "orthogonal",
        init_log_std: float = -0.35,
        rng: np.random.Generator,
    ) -> None:
        eff_bounds = dict(ZYNQ7020_PLACEMENT_BOUNDS)
        if placement_bounds is not None:
            for k, v in placement_bounds.items():
                if k not in eff_bounds:
                    raise KeyError(f"Unknown placement bound key {k!r}; valid={PLACEMENT_ACTION_NAMES}")
                eff_bounds[k] = (float(v[0]), float(v[1]))
        super().__init__(
            "placement_head",
            hidden_dim,
            PLACEMENT_ACTION_NAMES,
            eff_bounds,
            init_mode=init_mode,
            init_log_std=init_log_std,
            rng=rng,
        )

    def set_bounds(self, placement_bounds: Mapping[str, Tuple[float, float]]) -> None:
        merged = dict(self.bounds_dict)
        for k, v in placement_bounds.items():
            if k not in merged:
                raise KeyError(f"Unknown placement bound key {k!r}; valid={PLACEMENT_ACTION_NAMES}")
            merged[k] = (float(v[0]), float(v[1]))
        self.lows, self.highs = _normalize_bounds_array(self.action_names, merged)
        self.bounds_dict = merged

    def decode(
        self,
        u_1d: np.ndarray,
        *,
        placement_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    ) -> PlacementAction:
        arr = self.decode_to_array(np.asarray(u_1d, dtype=np.float64).reshape(5), bounds_override=placement_bounds)
        return PlacementAction(
            dram_c2c_mm=float(arr[0]),
            ctrl_to_dram_dy_mm=float(arr[1]),
            ctrl_lateral_dx_mm=float(arr[2]),
            dram_stagger_dy_mm=float(arr[3]),
            edge_clearance_mm=float(arr[4]),
        )


class ChannelPlanHead(_ContinuousGaussianHeadBase):
    """8-D continuous Gaussian head for routing-channel softboxes, Steiner hub, and bay bounds."""

    def __init__(
        self,
        hidden_dim: int = 64,
        bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        *,
        init_mode: str = "orthogonal",
        init_log_std: float = -0.35,
        rng: np.random.Generator,
    ) -> None:
        eff_bounds = dict(CHANNEL_PLAN_BOUNDS)
        if bounds is not None:
            for k, v in bounds.items():
                if k not in eff_bounds:
                    raise KeyError(f"Unknown channel bound key {k!r}; valid={CHANNEL_PLAN_ACTION_NAMES}")
                eff_bounds[k] = (float(v[0]), float(v[1]))
        super().__init__(
            "channel_plan_head",
            hidden_dim,
            CHANNEL_PLAN_ACTION_NAMES,
            eff_bounds,
            init_mode=init_mode,
            init_log_std=init_log_std,
            rng=rng,
        )

    def decode(self, u_1d: np.ndarray) -> ChannelPlanAction:
        arr = self.decode_to_array(np.asarray(u_1d, dtype=np.float64).reshape(8))
        return ChannelPlanAction(
            softbox_pad_lateral_mm=float(arr[0]),
            softbox_pad_far_mm=float(arr[1]),
            softbox_out_penalty=float(arr[2]),
            hub_normal_offset_ratio=float(arr[3]),
            corridor_penalty_scale=float(arr[4]),
            in2_void_penalty=float(arr[5]),
            dqs_margin_mm=float(arr[6]),
            max_accordion_amplitude_mm=float(arr[7]),
        )


class FanoutRouteHead:
    """Hybrid discrete (2 Categorical softmax) + continuous (5 Gaussian) fan-out & routing head."""

    def __init__(
        self,
        hidden_dim: int = 64,
        cont_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        *,
        init_mode: str = "orthogonal",
        init_log_std: float = -0.35,
        rng: np.random.Generator,
    ) -> None:
        self.prefix = "fanout_route_head"
        self.hidden_dim = int(hidden_dim)
        self.fanout_choices = FANOUT_STRATEGIES
        self.style_choices = ROUTING_STYLES
        self.cont_names = FANOUT_ROUTE_CONT_NAMES

        eff_bounds = dict(FANOUT_ROUTE_CONT_BOUNDS)
        if cont_bounds is not None:
            for k, v in cont_bounds.items():
                if k not in eff_bounds:
                    raise KeyError(f"Unknown fanout/route bound key {k!r}; valid={FANOUT_ROUTE_CONT_NAMES}")
                eff_bounds[k] = (float(v[0]), float(v[1]))
        self.cont_bounds_dict = eff_bounds
        self.lows, self.highs = _normalize_bounds_array(self.cont_names, self.cont_bounds_dict)

        self.W_fanout = _init_weight(self.hidden_dim, len(self.fanout_choices), gain=0.01, mode=init_mode, rng=rng)
        self.b_fanout = np.zeros(len(self.fanout_choices), dtype=np.float64)

        self.W_style = _init_weight(self.hidden_dim, len(self.style_choices), gain=0.01, mode=init_mode, rng=rng)
        self.b_style = np.zeros(len(self.style_choices), dtype=np.float64)

        self.W_cont = _init_weight(self.hidden_dim, len(self.cont_names), gain=0.01, mode=init_mode, rng=rng)
        self.b_cont = np.zeros(len(self.cont_names), dtype=np.float64)
        self.log_std_cont = np.full(len(self.cont_names), float(init_log_std), dtype=np.float64)

    def named_parameters(self) -> Dict[str, np.ndarray]:
        return {
            f"{self.prefix}.W_fanout": self.W_fanout,
            f"{self.prefix}.b_fanout": self.b_fanout,
            f"{self.prefix}.W_style": self.W_style,
            f"{self.prefix}.b_style": self.b_style,
            f"{self.prefix}.W_cont": self.W_cont,
            f"{self.prefix}.b_cont": self.b_cont,
            f"{self.prefix}.log_std_cont": self.log_std_cont,
        }

    def forward(self, h: np.ndarray) -> Dict[str, np.ndarray]:
        logits_fanout = h @ self.W_fanout + self.b_fanout
        logits_style = h @ self.W_style + self.b_style
        probs_fanout = _softmax(logits_fanout)
        probs_style = _softmax(logits_style)
        mu_cont = h @ self.W_cont + self.b_cont
        std_cont = np.exp(self.log_std_cont)
        return {
            "logits_fanout": logits_fanout,
            "probs_fanout": probs_fanout,
            "logits_style": logits_style,
            "probs_style": probs_style,
            "mu_cont": mu_cont,
            "std_cont": std_cont,
        }

    def sample_raw(
        self,
        h: np.ndarray,
        *,
        deterministic: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Return ``(B, 7)`` raw sub-vector ``[fanout_idx, style_idx, u_cont_0..4]``."""
        fwd = self.forward(h)
        bsz = h.shape[0]
        gen = rng if rng is not None else np.random.default_rng()

        if deterministic:
            fanout_idx = np.argmax(fwd["probs_fanout"], axis=-1).astype(np.float64)
            style_idx = np.argmax(fwd["probs_style"], axis=-1).astype(np.float64)
            u_cont = fwd["mu_cont"].copy()
        else:
            fanout_idx = np.empty(bsz, dtype=np.float64)
            style_idx = np.empty(bsz, dtype=np.float64)
            pf = fwd["probs_fanout"]
            ps = fwd["probs_style"]
            for i in range(bsz):
                fanout_idx[i] = float(gen.choice(len(self.fanout_choices), p=pf[i]))
                style_idx[i] = float(gen.choice(len(self.style_choices), p=ps[i]))
            noise = gen.standard_normal(size=fwd["mu_cont"].shape).astype(np.float64)
            u_cont = fwd["mu_cont"] + noise * fwd["std_cont"][None, :]

        return np.concatenate([fanout_idx[:, None], style_idx[:, None], u_cont], axis=-1)

    def log_prob_and_entropy(
        self,
        h: np.ndarray,
        raw_sub: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Compute exact joint ``(log_prob, entropy, cache)`` for ``raw_sub`` of shape ``(B, 7)``."""
        bsz = h.shape[0]
        rows = np.arange(bsz)

        fanout_idx = np.clip(np.rint(raw_sub[:, 0]).astype(np.int64), 0, len(self.fanout_choices) - 1)
        style_idx = np.clip(np.rint(raw_sub[:, 1]).astype(np.int64), 0, len(self.style_choices) - 1)
        u_cont = raw_sub[:, 2:7]

        logits_fo = h @ self.W_fanout + self.b_fanout
        logp_fo_all = _log_softmax(logits_fo)
        probs_fo = np.exp(logp_fo_all)
        lp_fo = logp_fo_all[rows, fanout_idx]
        ent_fo = -np.sum(probs_fo * logp_fo_all, axis=-1)

        logits_st = h @ self.W_style + self.b_style
        logp_st_all = _log_softmax(logits_st)
        probs_st = np.exp(logp_st_all)
        lp_st = logp_st_all[rows, style_idx]
        ent_st = -np.sum(probs_st * logp_st_all, axis=-1)

        mu_cont = h @ self.W_cont + self.b_cont
        std_cont = np.exp(self.log_std_cont)
        eps_cont = (u_cont - mu_cont) / std_cont[None, :]
        lp_cont = np.sum(-0.5 * (eps_cont * eps_cont) - self.log_std_cont[None, :] - 0.5 * LOG_2PI, axis=-1)
        ent_cont_scalar = float(np.sum(0.5 + 0.5 * LOG_2PI + self.log_std_cont))

        total_lp = lp_fo + lp_st + lp_cont
        total_ent = ent_fo + ent_st + ent_cont_scalar
        cache = {
            "h": h,
            "fanout_idx": fanout_idx,
            "style_idx": style_idx,
            "probs_fo": probs_fo,
            "logp_fo_all": logp_fo_all,
            "ent_fo": ent_fo,
            "probs_st": probs_st,
            "logp_st_all": logp_st_all,
            "ent_st": ent_st,
            "std_cont": std_cont,
            "eps_cont": eps_cont,
        }
        return total_lp, total_ent, cache

    def backward(
        self,
        d_log_p: np.ndarray,
        d_ent: np.ndarray,
        cache: Mapping[str, np.ndarray],
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Exact analytical backprop through both Categorical softmax heads and 5D Gaussian head."""
        h = cache["h"]
        bsz = h.shape[0]
        rows = np.arange(bsz)

        # 1. Discrete fanout_strategy softmax gradients:
        #    d(log p_c)/d(z_j) = 1[j == c] - p_j
        #    d(H)/d(z_j)       = -p_j * (log p_j + H)
        probs_fo = cache["probs_fo"]
        logp_fo_all = cache["logp_fo_all"]
        ent_fo = cache["ent_fo"]
        one_hot_fo = np.zeros_like(probs_fo)
        one_hot_fo[rows, cache["fanout_idx"]] = 1.0
        d_logits_fo = (
            d_log_p[:, None] * (one_hot_fo - probs_fo)
            + d_ent[:, None] * (-probs_fo * (logp_fo_all + ent_fo[:, None]))
        )

        # 2. Discrete routing_style softmax gradients:
        probs_st = cache["probs_st"]
        logp_st_all = cache["logp_st_all"]
        ent_st = cache["ent_st"]
        one_hot_st = np.zeros_like(probs_st)
        one_hot_st[rows, cache["style_idx"]] = 1.0
        d_logits_st = (
            d_log_p[:, None] * (one_hot_st - probs_st)
            + d_ent[:, None] * (-probs_st * (logp_st_all + ent_st[:, None]))
        )

        # 3. Continuous Gaussian routing knobs gradients:
        std_cont = cache["std_cont"]
        eps_cont = cache["eps_cont"]
        d_mu_cont = d_log_p[:, None] * (eps_cont / std_cont[None, :])
        d_log_std_cont = np.sum(d_log_p[:, None] * (eps_cont * eps_cont - 1.0), axis=0) + np.sum(
            d_ent
        ) * np.ones_like(self.log_std_cont)

        dW_fo = h.T @ d_logits_fo
        db_fo = np.sum(d_logits_fo, axis=0)
        dW_st = h.T @ d_logits_st
        db_st = np.sum(d_logits_st, axis=0)
        dW_cont = h.T @ d_mu_cont
        db_cont = np.sum(d_mu_cont, axis=0)

        dh = d_logits_fo @ self.W_fanout.T + d_logits_st @ self.W_style.T + d_mu_cont @ self.W_cont.T
        grads = {
            f"{self.prefix}.W_fanout": dW_fo,
            f"{self.prefix}.b_fanout": db_fo,
            f"{self.prefix}.W_style": dW_st,
            f"{self.prefix}.b_style": db_st,
            f"{self.prefix}.W_cont": dW_cont,
            f"{self.prefix}.b_cont": db_cont,
            f"{self.prefix}.log_std_cont": d_log_std_cont,
        }
        return dh, grads

    def decode(self, raw_sub_1d: np.ndarray) -> FanoutRouteAction:
        sub = np.asarray(raw_sub_1d, dtype=np.float64).reshape(7)
        fo_idx = int(np.clip(np.rint(sub[0]), 0, len(self.fanout_choices) - 1))
        st_idx = int(np.clip(np.rint(sub[1]), 0, len(self.style_choices) - 1))
        cont = self.lows + (self.highs - self.lows) * _sigmoid(sub[2:7])
        return FanoutRouteAction(
            fanout_strategy=self.fanout_choices[fo_idx],
            routing_style=self.style_choices[st_idx],
            neck_collar_scale=float(cont[0]),
            via_cost=float(cont[1]),
            spread_cost=float(cont[2]),
            ortho_layer_bias=float(cont[3]),
            elastic_tauten_rounds=float(cont[4]),
        )

    def encode_physical(
        self,
        *,
        fanout_strategy: str,
        routing_style: str,
        cont_values: Mapping[str, float],
    ) -> np.ndarray:
        if fanout_strategy not in self.fanout_choices:
            raise ValueError(f"Unknown fanout_strategy={fanout_strategy!r}; valid={self.fanout_choices}")
        if routing_style not in self.style_choices:
            raise ValueError(f"Unknown routing_style={routing_style!r}; valid={self.style_choices}")
        fo_idx = float(self.fanout_choices.index(fanout_strategy))
        st_idx = float(self.style_choices.index(routing_style))
        vals = np.array([float(cont_values[k]) for k in self.cont_names], dtype=np.float64)
        frac = (vals - self.lows) / np.maximum(self.highs - self.lows, 1e-9)
        u_cont = _logit(frac)
        return np.concatenate([np.array([fo_idx, st_idx], dtype=np.float64), u_cont])


class ValueHead:
    """Scalar state-value critic head ``V(s) = h @ W + b``."""

    def __init__(
        self,
        hidden_dim: int = 64,
        *,
        init_mode: str = "orthogonal",
        rng: np.random.Generator,
    ) -> None:
        self.prefix = "value_head"
        self.hidden_dim = int(hidden_dim)
        self.W = _init_weight(self.hidden_dim, 1, gain=1.0, mode=init_mode, rng=rng)
        self.b = np.zeros(1, dtype=np.float64)

    def named_parameters(self) -> Dict[str, np.ndarray]:
        return {
            f"{self.prefix}.W": self.W,
            f"{self.prefix}.b": self.b,
        }

    def forward(self, h: np.ndarray) -> np.ndarray:
        """Return 1D value array ``(B,)``."""
        return (h @ self.W + self.b).reshape(-1)

    def backward(self, d_val: np.ndarray, h: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        col = d_val.reshape(-1, 1)
        dW = h.T @ col
        db = np.sum(col, axis=0)
        dh = col @ self.W.T
        return dh, {f"{self.prefix}.W": dW, f"{self.prefix}.b": db}


class AdamOptimizer:
    """NumPy Adam optimizer with bias-corrected moment buffers ``m``, ``v`` and global norm clipping."""

    def __init__(
        self,
        params: Mapping[str, np.ndarray],
        *,
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        max_grad_norm: float = 1.0,
    ) -> None:
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.max_grad_norm = float(max_grad_norm)
        self.step_count: int = 0
        self.m: Dict[str, np.ndarray] = {k: np.zeros_like(v, dtype=np.float64) for k, v in params.items()}
        self.v: Dict[str, np.ndarray] = {k: np.zeros_like(v, dtype=np.float64) for k, v in params.items()}

    def step(
        self,
        params: Mapping[str, np.ndarray],
        grads: Mapping[str, np.ndarray],
        *,
        lr_override: Optional[float] = None,
    ) -> float:
        """Apply one Adam update in-place to ``params`` and return pre-clip global gradient L2 norm."""
        sq_sum = sum(float(np.sum(grads[k] * grads[k])) for k in params)
        grad_norm = math.sqrt(max(0.0, sq_sum))
        clip_scale = 1.0
        if self.max_grad_norm > 0.0 and grad_norm > self.max_grad_norm:
            clip_scale = self.max_grad_norm / max(grad_norm, 1e-12)

        self.step_count += 1
        eff_lr = float(lr_override) if lr_override is not None else self.lr
        bc1 = 1.0 - (self.beta1 ** self.step_count)
        bc2 = 1.0 - (self.beta2 ** self.step_count)

        for name, param in params.items():
            g = grads[name] * clip_scale
            if name not in self.m or self.m[name].shape != param.shape:
                self.m[name] = np.zeros_like(param, dtype=np.float64)
                self.v[name] = np.zeros_like(param, dtype=np.float64)
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * g
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[name] / bc1
            v_hat = self.v[name] / bc2
            param -= eff_lr * m_hat / (np.sqrt(v_hat) + self.eps)

        return grad_norm

    def to_arrays(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {
            "adam.step_count": np.array([self.step_count], dtype=np.int64),
        }
        for k, arr in self.m.items():
            out[f"adam.m.{k}"] = arr.copy()
        for k, arr in self.v.items():
            out[f"adam.v.{k}"] = arr.copy()
        return out

    def load_arrays(self, arrays: Mapping[str, np.ndarray]) -> None:
        if "adam.step_count" in arrays:
            self.step_count = int(np.asarray(arrays["adam.step_count"]).reshape(-1)[0])
        for k in list(self.m.keys()):
            mk = f"adam.m.{k}"
            vk = f"adam.v.{k}"
            if mk in arrays and arrays[mk].shape == self.m[k].shape:
                self.m[k] = np.asarray(arrays[mk], dtype=np.float64).copy()
            if vk in arrays and arrays[vk].shape == self.v[k].shape:
                self.v[k] = np.asarray(arrays[vk], dtype=np.float64).copy()


class MLPActorCritic:
    """Analytical-gradient NumPy Actor-Critic Neural RL Planner for 4-Layer Minimum-Area DDR PCBs."""

    RAW_ACTION_DIM: int = RAW_ACTION_DIM

    def __init__(
        self,
        state_dim: int = DEFAULT_STATE_DIM,
        hidden_dim: int = 64,
        *,
        placement_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        lr: float = 3.5e-4,
        max_grad_norm: float = 0.65,
        init_mode: str = "orthogonal",
        init_log_std: float = -0.35,
        seed: int = 42,
    ) -> None:
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.init_mode = str(init_mode)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)

        # State normalizer buffers (non-trainable statistics updated via fit_state_normalizer / BC pretrain)
        self.state_mean = np.zeros(self.state_dim, dtype=np.float64)
        self.state_std = np.ones(self.state_dim, dtype=np.float64)

        # Shared 2-layer tanh trunk: state_dim -> hidden_dim -> hidden_dim
        gain_tanh = math.sqrt(2.0)
        self.W1 = _init_weight(self.state_dim, self.hidden_dim, gain=gain_tanh, mode=self.init_mode, rng=rng)
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.W2 = _init_weight(self.hidden_dim, self.hidden_dim, gain=gain_tanh, mode=self.init_mode, rng=rng)
        self.b2 = np.zeros(self.hidden_dim, dtype=np.float64)

        # 4 policy & critic heads
        self.placement_head = PlacementHead(
            self.hidden_dim,
            placement_bounds=placement_bounds,
            init_mode=self.init_mode,
            init_log_std=init_log_std,
            rng=rng,
        )
        self.channel_plan_head = ChannelPlanHead(
            self.hidden_dim,
            init_mode=self.init_mode,
            init_log_std=init_log_std,
            rng=rng,
        )
        self.fanout_route_head = FanoutRouteHead(
            self.hidden_dim,
            init_mode=self.init_mode,
            init_log_std=init_log_std,
            rng=rng,
        )
        self.value_head = ValueHead(
            self.hidden_dim,
            init_mode=self.init_mode,
            rng=rng,
        )

        self.optimizer = AdamOptimizer(
            self.named_parameters(),
            lr=lr,
            max_grad_norm=max_grad_norm,
        )

    def named_parameters(self) -> Dict[str, np.ndarray]:
        """Return ordered mapping of all trainable parameters across trunk + all 4 heads."""
        params: Dict[str, np.ndarray] = {
            "trunk.W1": self.W1,
            "trunk.b1": self.b1,
            "trunk.W2": self.W2,
            "trunk.b2": self.b2,
        }
        params.update(self.placement_head.named_parameters())
        params.update(self.channel_plan_head.named_parameters())
        params.update(self.fanout_route_head.named_parameters())
        params.update(self.value_head.named_parameters())
        return params

    def num_parameters(self) -> int:
        return sum(int(arr.size) for arr in self.named_parameters().values())

    def set_placement_bounds(self, placement_bounds: Mapping[str, Tuple[float, float]]) -> None:
        """Update physical placement decoding bounds (e.g. switching Zynq-7020 <-> Kintex-7 4-DRAM)."""
        self.placement_head.set_bounds(placement_bounds)

    def fit_state_normalizer(self, states: np.ndarray, *, min_std: float = 0.05) -> None:
        """Fit ``state_mean`` and ``state_std`` on ``(N, state_dim)`` state observations."""
        arr = self._ensure_2d_states(states)
        self.state_mean = np.mean(arr, axis=0).astype(np.float64)
        raw_std = np.std(arr, axis=0).astype(np.float64)
        scale_floor = np.maximum(float(min_std), 0.05 * np.abs(self.state_mean))
        self.state_std = np.maximum(raw_std, scale_floor).astype(np.float64)

    def _ensure_2d_states(self, states: Union[np.ndarray, Sequence[float], RLStateFeatures]) -> np.ndarray:
        if isinstance(states, RLStateFeatures):
            arr = np.asarray(states.to_vector(), dtype=np.float64).reshape(1, self.state_dim)
            return arr
        arr = np.asarray(states, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != self.state_dim:
                raise ValueError(f"Expected state_dim={self.state_dim}, got shape {arr.shape}")
            return arr.reshape(1, self.state_dim)
        if arr.ndim != 2 or arr.shape[1] != self.state_dim:
            raise ValueError(f"Expected 2D states of shape (B, {self.state_dim}), got {arr.shape}")
        return arr

    def _ensure_2d_actions(self, raw_actions: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
        arr = np.asarray(raw_actions, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != RAW_ACTION_DIM:
                raise ValueError(f"Expected raw_action dim={RAW_ACTION_DIM}, got {arr.shape}")
            return arr.reshape(1, RAW_ACTION_DIM)
        if arr.ndim != 2 or arr.shape[1] != RAW_ACTION_DIM:
            raise ValueError(f"Expected 2D raw_actions of shape (B, {RAW_ACTION_DIM}), got {arr.shape}")
        return arr

    def _forward_trunk(self, states_2d: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        x0 = (states_2d - self.state_mean[None, :]) / self.state_std[None, :]
        z1 = x0 @ self.W1 + self.b1
        h1 = np.tanh(z1)
        z2 = h1 @ self.W2 + self.b2
        h2 = np.tanh(z2)
        return h2, {"x0": x0, "h1": h1, "h2": h2}

    def _backward_trunk(
        self,
        dh2: np.ndarray,
        trunk_cache: Mapping[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        x0 = trunk_cache["x0"]
        h1 = trunk_cache["h1"]
        h2 = trunk_cache["h2"]

        dz2 = dh2 * (1.0 - h2 * h2)
        dW2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)

        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (1.0 - h1 * h1)
        dW1 = x0.T @ dz1
        db1 = np.sum(dz1, axis=0)

        return {
            "trunk.W1": dW1,
            "trunk.b1": db1,
            "trunk.W2": dW2,
            "trunk.b2": db2,
        }

    def forward(self, states: Union[np.ndarray, Sequence[float], RLStateFeatures]) -> Dict[str, Any]:
        """Run full forward pass across shared trunk and all 4 heads."""
        s2d = self._ensure_2d_states(states)
        h2, trunk_cache = self._forward_trunk(s2d)
        mu_p, std_p = self.placement_head.forward(h2)
        mu_c, std_c = self.channel_plan_head.forward(h2)
        fr_out = self.fanout_route_head.forward(h2)
        vals = self.value_head.forward(h2)
        return {
            "trunk_cache": trunk_cache,
            "h2": h2,
            "placement_mu": mu_p,
            "placement_std": std_p,
            "channel_mu": mu_c,
            "channel_std": std_c,
            "fanout_route": fr_out,
            "values": vals,
        }

    def predict_value(self, states: Union[np.ndarray, Sequence[float], RLStateFeatures]) -> np.ndarray:
        """Predict scalar value ``V(s)`` for batch or single state."""
        s2d = self._ensure_2d_states(states)
        h2, _ = self._forward_trunk(s2d)
        return self.value_head.forward(h2)

    def decode_action(
        self,
        raw_action: Union[np.ndarray, Sequence[float]],
        *,
        placement_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    ) -> DecodedRL4LayerAction:
        """Decode a 20-D raw action vector into physical placement, channel, and fan-out structs."""
        vec = np.asarray(raw_action, dtype=np.float64).reshape(RAW_ACTION_DIM)
        p_act = self.placement_head.decode(vec[SLICE_PLACEMENT], placement_bounds=placement_bounds)
        c_act = self.channel_plan_head.decode(vec[SLICE_CHANNEL])
        fr_sub = np.concatenate(
            [
                vec[[IDX_FANOUT_STRATEGY, IDX_ROUTING_STYLE]],
                vec[SLICE_FANOUT_CONT],
            ]
        )
        fr_act = self.fanout_route_head.decode(fr_sub)
        return DecodedRL4LayerAction(
            placement=p_act,
            channel_plan=c_act,
            fanout_route=fr_act,
            raw_action=tuple(float(x) for x in vec),
        )

    def encode_physical_action(
        self,
        *,
        placement: Mapping[str, float],
        channel_plan: Mapping[str, float],
        fanout_strategy: str,
        routing_style: str,
        fanout_cont: Mapping[str, float],
        placement_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    ) -> np.ndarray:
        """Invert physical action values into the 20-D unconstrained raw action vector."""
        u_p = self.placement_head.encode_physical(placement, bounds_override=placement_bounds)
        u_c = self.channel_plan_head.encode_physical(channel_plan)
        sub_fr = self.fanout_route_head.encode_physical(
            fanout_strategy=fanout_strategy,
            routing_style=routing_style,
            cont_values=fanout_cont,
        )
        raw = np.empty(RAW_ACTION_DIM, dtype=np.float64)
        raw[SLICE_PLACEMENT] = u_p
        raw[SLICE_CHANNEL] = u_c
        raw[IDX_FANOUT_STRATEGY] = sub_fr[0]
        raw[IDX_ROUTING_STYLE] = sub_fr[1]
        raw[SLICE_FANOUT_CONT] = sub_fr[2:7]
        return raw

    def sample_actions(
        self,
        states: Union[np.ndarray, Sequence[float], RLStateFeatures],
        *,
        deterministic: bool = False,
        rng: Optional[np.random.Generator] = None,
        placement_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[DecodedRL4LayerAction]]:
        """Sample batch of actions returning ``(raw_actions, log_probs, values, decoded_actions)``."""
        s2d = self._ensure_2d_states(states)
        bsz = s2d.shape[0]
        gen = rng if rng is not None else np.random.default_rng()

        h2, _ = self._forward_trunk(s2d)
        u_p = self.placement_head.sample_raw(h2, deterministic=deterministic, rng=gen)
        u_c = self.channel_plan_head.sample_raw(h2, deterministic=deterministic, rng=gen)
        sub_fr = self.fanout_route_head.sample_raw(h2, deterministic=deterministic, rng=gen)

        raw = np.empty((bsz, RAW_ACTION_DIM), dtype=np.float64)
        raw[:, SLICE_PLACEMENT] = u_p
        raw[:, SLICE_CHANNEL] = u_c
        raw[:, IDX_FANOUT_STRATEGY] = sub_fr[:, 0]
        raw[:, IDX_ROUTING_STYLE] = sub_fr[:, 1]
        raw[:, SLICE_FANOUT_CONT] = sub_fr[:, 2:7]

        lp_p, _, _ = self.placement_head.log_prob_and_entropy(h2, u_p)
        lp_c, _, _ = self.channel_plan_head.log_prob_and_entropy(h2, u_c)
        lp_fr, _, _ = self.fanout_route_head.log_prob_and_entropy(h2, sub_fr)
        total_lp = lp_p + lp_c + lp_fr
        vals = self.value_head.forward(h2)

        decoded = [self.decode_action(raw[i], placement_bounds=placement_bounds) for i in range(bsz)]
        return raw, total_lp, vals, decoded

    def sample_action(
        self,
        state: Union[np.ndarray, Sequence[float], RLStateFeatures],
        *,
        deterministic: bool = False,
        rng: Optional[np.random.Generator] = None,
        placement_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    ) -> Tuple[np.ndarray, float, float, DecodedRL4LayerAction]:
        """Sample single action returning ``(raw_action_1d, log_prob, value, decoded_action)``."""
        raw, lp, vals, dec = self.sample_actions(
            state,
            deterministic=deterministic,
            rng=rng,
            placement_bounds=placement_bounds,
        )
        return raw[0], float(lp[0]), float(vals[0]), dec[0]

    def evaluate_actions(
        self,
        states: Union[np.ndarray, Sequence[float], RLStateFeatures],
        raw_actions: Union[np.ndarray, Sequence[float]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``(log_probs, entropies, values)`` for ``(states, raw_actions)``."""
        s2d = self._ensure_2d_states(states)
        a2d = self._ensure_2d_actions(raw_actions)
        if s2d.shape[0] != a2d.shape[0]:
            raise ValueError(f"Batch size mismatch: states={s2d.shape[0]} vs actions={a2d.shape[0]}")

        h2, _ = self._forward_trunk(s2d)
        sub_fr = np.concatenate(
            [
                a2d[:, [IDX_FANOUT_STRATEGY, IDX_ROUTING_STYLE]],
                a2d[:, SLICE_FANOUT_CONT],
            ],
            axis=-1,
        )
        lp_p, ent_p, _ = self.placement_head.log_prob_and_entropy(h2, a2d[:, SLICE_PLACEMENT])
        lp_c, ent_c, _ = self.channel_plan_head.log_prob_and_entropy(h2, a2d[:, SLICE_CHANNEL])
        lp_fr, ent_fr, _ = self.fanout_route_head.log_prob_and_entropy(h2, sub_fr)
        vals = self.value_head.forward(h2)
        return lp_p + lp_c + lp_fr, ent_p + ent_c + ent_fr, vals

    def evaluate_log_prob(
        self,
        states: Union[np.ndarray, Sequence[float], RLStateFeatures],
        raw_actions: Union[np.ndarray, Sequence[float]],
    ) -> np.ndarray:
        """Return joint action log-probabilities ``(B,)``."""
        lp, _, _ = self.evaluate_actions(states, raw_actions)
        return lp

    def policy_distribution_summary(
        self,
        state: Union[np.ndarray, Sequence[float], RLStateFeatures],
        *,
        placement_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    ) -> Dict[str, Any]:
        """Summarize deterministic policy mean physical action & discrete softmax probabilities."""
        s2d = self._ensure_2d_states(state)[:1]
        fwd = self.forward(s2d)
        raw_det, _, val, dec = self.sample_action(
            s2d[0],
            deterministic=True,
            placement_bounds=placement_bounds,
        )
        pf = fwd["fanout_route"]["probs_fanout"][0]
        ps = fwd["fanout_route"]["probs_style"][0]
        return {
            "value_estimate": round(float(val), 4),
            "mean_action": dec.to_dict(),
            "fanout_strategy_probs": {
                name: round(float(pf[i]), 4) for i, name in enumerate(FANOUT_STRATEGIES)
            },
            "routing_style_probs": {
                name: round(float(ps[i]), 4) for i, name in enumerate(ROUTING_STYLES)
            },
            "placement_std_latent": [round(float(x), 4) for x in fwd["placement_std"]],
            "channel_std_latent": [round(float(x), 4) for x in fwd["channel_std"]],
            "fanout_cont_std_latent": [round(float(x), 4) for x in fwd["fanout_route"]["std_cont"]],
            "mean_raw_action": [round(float(x), 6) for x in raw_det],
        }

    def compute_loss_and_grads(
        self,
        states: np.ndarray,
        raw_actions: np.ndarray,
        old_log_probs: np.ndarray,
        advantages: np.ndarray,
        returns: np.ndarray,
        *,
        clip_eps: float = 0.20,
        entropy_coef: float = 0.015,
        vf_coef: float = 0.5,
        elite_states: Optional[np.ndarray] = None,
        elite_actions: Optional[np.ndarray] = None,
        elite_weight: float = 0.25,
    ) -> Tuple[float, Dict[str, float], Dict[str, np.ndarray]]:
        """Compute exact clipped PPO + entropy + MSE value + Elite-Replay loss and analytical gradients."""
        s2d = self._ensure_2d_states(states)
        a2d = self._ensure_2d_actions(raw_actions)
        bsz = s2d.shape[0]
        old_lp = np.asarray(old_log_probs, dtype=np.float64).reshape(bsz)
        adv = np.asarray(advantages, dtype=np.float64).reshape(bsz)
        ret = np.asarray(returns, dtype=np.float64).reshape(bsz)

        h2, trunk_cache = self._forward_trunk(s2d)
        sub_fr = np.concatenate(
            [
                a2d[:, [IDX_FANOUT_STRATEGY, IDX_ROUTING_STYLE]],
                a2d[:, SLICE_FANOUT_CONT],
            ],
            axis=-1,
        )
        lp_p, ent_p, cache_p = self.placement_head.log_prob_and_entropy(h2, a2d[:, SLICE_PLACEMENT])
        lp_c, ent_c, cache_c = self.channel_plan_head.log_prob_and_entropy(h2, a2d[:, SLICE_CHANNEL])
        lp_fr, ent_fr, cache_fr = self.fanout_route_head.log_prob_and_entropy(h2, sub_fr)
        vals = self.value_head.forward(h2)

        new_lp = lp_p + lp_c + lp_fr
        ent = ent_p + ent_c + ent_fr

        log_ratio = np.clip(new_lp - old_lp, -20.0, 20.0)
        ratios = np.exp(log_ratio)
        clipped_ratios = np.clip(ratios, 1.0 - float(clip_eps), 1.0 + float(clip_eps))
        surr1 = ratios * adv
        surr2 = clipped_ratios * adv
        ppo_obj = np.minimum(surr1, surr2)

        policy_loss = -float(np.mean(ppo_obj))
        entropy_mean = float(np.mean(ent))
        entropy_loss = -float(entropy_coef) * entropy_mean
        val_diff = vals - ret
        value_mse = float(np.mean(val_diff * val_diff))
        value_loss = float(vf_coef) * value_mse

        # Active (unclipped) mask for min(r * A, clip(r, 1-eps, 1+eps) * A):
        #   If A >= 0: unclipped iff r <= 1 + eps
        #   If A <  0: unclipped iff r >= 1 - eps
        unclipped = ((adv >= 0.0) & (ratios <= 1.0 + float(clip_eps))) | (
            (adv < 0.0) & (ratios >= 1.0 - float(clip_eps))
        )
        inv_b = 1.0 / float(bsz)
        d_new_lp = np.where(unclipped, -inv_b * ratios * adv, 0.0)
        d_ent = np.full(bsz, -float(entropy_coef) * inv_b, dtype=np.float64)
        d_vals = (2.0 * float(vf_coef) * inv_b) * val_diff

        dh2_p, grads_p = self.placement_head.backward(d_new_lp, d_ent, cache_p)
        dh2_c, grads_c = self.channel_plan_head.backward(d_new_lp, d_ent, cache_c)
        dh2_fr, grads_fr = self.fanout_route_head.backward(d_new_lp, d_ent, cache_fr)
        dh2_v, grads_v = self.value_head.backward(d_vals, h2)
        grads_trunk = self._backward_trunk(dh2_p + dh2_c + dh2_fr + dh2_v, trunk_cache)

        grads: Dict[str, np.ndarray] = {}
        grads.update(grads_trunk)
        grads.update(grads_p)
        grads.update(grads_c)
        grads.update(grads_fr)
        grads.update(grads_v)

        # Optional Elite Replay anchor: -elite_weight * mean(log pi(a_elite | s_elite))
        elite_bc_loss = 0.0
        if (
            elite_states is not None
            and elite_actions is not None
            and float(elite_weight) > 0.0
            and len(elite_states) > 0
        ):
            es2d = self._ensure_2d_states(elite_states)
            ea2d = self._ensure_2d_actions(elite_actions)
            ebsz = es2d.shape[0]
            eh2, etrunk_cache = self._forward_trunk(es2d)
            esub_fr = np.concatenate(
                [
                    ea2d[:, [IDX_FANOUT_STRATEGY, IDX_ROUTING_STYLE]],
                    ea2d[:, SLICE_FANOUT_CONT],
                ],
                axis=-1,
            )
            elp_p, _, ecache_p = self.placement_head.log_prob_and_entropy(eh2, ea2d[:, SLICE_PLACEMENT])
            elp_c, _, ecache_c = self.channel_plan_head.log_prob_and_entropy(eh2, ea2d[:, SLICE_CHANNEL])
            elp_fr, _, ecache_fr = self.fanout_route_head.log_prob_and_entropy(eh2, esub_fr)
            elp_total = elp_p + elp_c + elp_fr

            elite_bc_loss = -float(elite_weight) * float(np.mean(elp_total))
            ed_lp = np.full(ebsz, -float(elite_weight) / float(ebsz), dtype=np.float64)
            ed_ent = np.zeros(ebsz, dtype=np.float64)

            edh2_p, egrads_p = self.placement_head.backward(ed_lp, ed_ent, ecache_p)
            edh2_c, egrads_c = self.channel_plan_head.backward(ed_lp, ed_ent, ecache_c)
            edh2_fr, egrads_fr = self.fanout_route_head.backward(ed_lp, ed_ent, ecache_fr)
            egrads_trunk = self._backward_trunk(edh2_p + edh2_c + edh2_fr, etrunk_cache)

            for gdict in (egrads_trunk, egrads_p, egrads_c, egrads_fr):
                for k, g_arr in gdict.items():
                    grads[k] = grads[k] + g_arr

        total_loss = policy_loss + entropy_loss + value_loss + elite_bc_loss
        approx_kl = float(np.mean((ratios - 1.0) - log_ratio))
        clip_frac = float(np.mean(np.abs(ratios - 1.0) > float(clip_eps)))
        metrics = {
            "total_loss": total_loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "value_mse": value_mse,
            "entropy": entropy_mean,
            "elite_bc_loss": elite_bc_loss,
            "approx_kl": approx_kl,
            "clip_fraction": clip_frac,
        }
        return total_loss, metrics, grads

    def ppo_update(
        self,
        states: np.ndarray,
        raw_actions: np.ndarray,
        old_log_probs: np.ndarray,
        rewards: np.ndarray,
        *,
        clip_eps: float = 0.20,
        entropy_coef: float = 0.015,
        vf_coef: float = 0.5,
        epochs: int = 6,
        elite_states: Optional[np.ndarray] = None,
        elite_actions: Optional[np.ndarray] = None,
        elite_weight: float = 0.25,
        advantages: Optional[np.ndarray] = None,
        lr_override: Optional[float] = None,
        target_kl: float = 0.50,
    ) -> Dict[str, Any]:
        """Run ``epochs`` of clipped PPO + entropy + scale-normalized value + Elite-Replay optimization."""
        s2d = self._ensure_2d_states(states)
        a2d = self._ensure_2d_actions(raw_actions)
        bsz = s2d.shape[0]
        old_lp = np.asarray(old_log_probs, dtype=np.float64).reshape(bsz)
        rew = np.asarray(rewards, dtype=np.float64).reshape(bsz)

        v_before = self.predict_value(s2d)
        raw_td = rew - v_before
        if advantages is not None:
            adv = np.asarray(advantages, dtype=np.float64).reshape(bsz)
        else:
            # Preserve exact sign when single-sample or uniform-reward/uniform-advantage batch is supplied
            if bsz == 1 or float(np.std(raw_td)) <= 1e-5 or float(np.std(rew)) <= 1e-5:
                rms = math.sqrt(float(np.mean(raw_td * raw_td)))
                adv = raw_td / max(rms, 1e-6)
            else:
                adv = (raw_td - float(np.mean(raw_td))) / (float(np.std(raw_td)) + 1e-8)

        # Normalize value-loss weight by initial TD-error variance so large PCB rewards ([-150, +250])
        # never overwhelm unit-variance policy advantages on the shared tanh trunk.
        td_rms = max(1.0, math.sqrt(float(np.mean(raw_td * raw_td))))
        eff_vf_coef = float(vf_coef) / (td_rms * td_rms)

        params = self.named_parameters()
        last_metrics: Dict[str, float] = {}
        grad_norms: List[float] = []
        epochs_ran = 0

        for ep_idx in range(max(1, int(epochs))):
            _loss, last_metrics, grads = self.compute_loss_and_grads(
                s2d,
                a2d,
                old_lp,
                adv,
                rew,
                clip_eps=clip_eps,
                entropy_coef=entropy_coef,
                vf_coef=eff_vf_coef,
                elite_states=elite_states,
                elite_actions=elite_actions,
                elite_weight=elite_weight,
            )
            if ep_idx >= 1 and float(target_kl) > 0.0 and last_metrics["approx_kl"] > 1.5 * float(target_kl):
                break
            gnorm = self.optimizer.step(params, grads, lr_override=lr_override)
            grad_norms.append(gnorm)
            epochs_ran += 1
            # Keep Gaussian exploration log_std within numerically healthy physical bounds after update
            np.clip(self.placement_head.log_std, -2.2, 0.65, out=self.placement_head.log_std)
            np.clip(self.channel_plan_head.log_std, -2.2, 0.65, out=self.channel_plan_head.log_std)
            np.clip(self.fanout_route_head.log_std_cont, -2.2, 0.65, out=self.fanout_route_head.log_std_cont)

        new_lp = self.evaluate_log_prob(s2d, a2d)
        pos_mask = adv > 0.0
        mean_pos_lp_delta = (
            float(np.mean(new_lp[pos_mask] - old_lp[pos_mask])) if np.any(pos_mask) else 0.0
        )

        out: Dict[str, Any] = {k: round(float(v), 6) for k, v in last_metrics.items()}
        out["epochs"] = int(epochs_ran)
        out["batch_size"] = int(bsz)
        out["td_rms_scale"] = round(td_rms, 4)
        out["mean_grad_norm"] = round(float(np.mean(grad_norms)), 6) if grad_norms else 0.0
        out["mean_pos_adv_log_prob_delta"] = round(mean_pos_lp_delta, 6)
        return out

    def verify_gradients_finite_diff(
        self,
        *,
        batch_size: int = 6,
        eps: float = 1e-6,
        tol: float = 1e-5,
        seed: int = 123,
        include_elite: bool = True,
    ) -> Dict[str, Any]:
        """Verify analytical backprop against central finite differences across every parameter.

        Checks every scalar entry of ``trunk``, ``placement_head``, ``channel_plan_head``,
        ``fanout_route_head`` (both discrete Categorical heads + continuous Gaussian head),
        and ``value_head`` under the full PPO + entropy + value + Elite-Replay loss.
        """
        rng = np.random.default_rng(int(seed))
        bsz = max(2, int(batch_size))
        states = self.state_mean[None, :] + rng.standard_normal((bsz, self.state_dim)) * self.state_std[None, :]
        raw_actions, curr_lp, curr_vals, _ = self.sample_actions(states, deterministic=False, rng=rng)
        # Keep ratios strictly inside (1 - clip_eps, 1 + clip_eps) smooth interior for exact differentiation
        old_lp = curr_lp - rng.uniform(-0.08, 0.08, size=bsz)
        advantages = rng.normal(0.2, 1.0, size=bsz)
        returns = curr_vals + rng.normal(0.5, 1.5, size=bsz)

        if include_elite:
            ebsz = 3
            elite_states = (
                self.state_mean[None, :] + rng.standard_normal((ebsz, self.state_dim)) * self.state_std[None, :]
            )
            elite_actions, _, _, _ = self.sample_actions(elite_states, deterministic=False, rng=rng)
            ew = 0.25
        else:
            elite_states = None
            elite_actions = None
            ew = 0.0

        def _eval_loss() -> float:
            loss_val, _, _ = self.compute_loss_and_grads(
                states,
                raw_actions,
                old_lp,
                advantages,
                returns,
                clip_eps=0.20,
                entropy_coef=0.015,
                vf_coef=0.5,
                elite_states=elite_states,
                elite_actions=elite_actions,
                elite_weight=ew,
            )
            return loss_val

        _, _, analytical_grads = self.compute_loss_and_grads(
            states,
            raw_actions,
            old_lp,
            advantages,
            returns,
            clip_eps=0.20,
            entropy_coef=0.015,
            vf_coef=0.5,
            elite_states=elite_states,
            elite_actions=elite_actions,
            elite_weight=ew,
        )

        params = self.named_parameters()
        per_param_err: Dict[str, float] = {}
        per_head_err: Dict[str, float] = {
            "trunk": 0.0,
            "placement_head": 0.0,
            "channel_plan_head": 0.0,
            "fanout_route_head": 0.0,
            "value_head": 0.0,
        }
        max_abs_err = 0.0
        max_rel_err = 0.0
        total_checked = 0

        for pname, arr in params.items():
            agrad = analytical_grads[pname]
            fd_grad = np.empty_like(arr, dtype=np.float64)
            flat_arr = arr.reshape(-1)
            flat_fd = fd_grad.reshape(-1)
            for idx in range(flat_arr.size):
                orig = float(flat_arr[idx])
                flat_arr[idx] = orig + float(eps)
                lp_plus = _eval_loss()
                flat_arr[idx] = orig - float(eps)
                lp_minus = _eval_loss()
                flat_arr[idx] = orig
                flat_fd[idx] = (lp_plus - lp_minus) / (2.0 * float(eps))
                total_checked += 1

            abs_diff = np.abs(agrad - fd_grad)
            p_max_abs = float(np.max(abs_diff))
            denom = np.maximum(np.maximum(np.abs(agrad), np.abs(fd_grad)), 1e-8)
            p_max_rel = float(np.max(abs_diff / denom))

            per_param_err[pname] = p_max_abs
            head_key = pname.split(".")[0]
            if head_key in per_head_err:
                per_head_err[head_key] = max(per_head_err[head_key], p_max_abs)
            max_abs_err = max(max_abs_err, p_max_abs)
            max_rel_err = max(max_rel_err, p_max_rel)

        return {
            "passed": bool(max_abs_err < float(tol)),
            "max_abs_err": max_abs_err,
            "max_rel_err": max_rel_err,
            "tol": float(tol),
            "eps": float(eps),
            "num_scalar_params_checked": total_checked,
            "per_head_max_abs_err": per_head_err,
            "per_param_max_abs_err": per_param_err,
        }

    def pretrain_from_offline_dataset(
        self,
        jsonl_path: Union[str, Path],
        *,
        epochs: int = 45,
        lr: float = 4e-3,
        batch_size: int = 32,
        temperature: float = 35.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Warm-start shared trunk + channel/fan-out/value/placement heads via advantage-weighted BC.

        Loads trajectories from ``rl_routing_dataset.jsonl``, fits the state normalizer, maps
        compatible channel/routing hyperparameters onto ``ChannelPlanHead`` and ``FanoutRouteHead``
        targets (while anchoring newly controllable 4-layer placement/softbox dimensions to compact
        feasible 4-layer priors), and minimizes advantage-weighted negative log-likelihood + scaled
        value MSE with exact analytical gradients.
        """
        records = load_trajectories_jsonl(jsonl_path)
        if not records:
            raise ValueError(f"Offline RL dataset at {jsonl_path} is empty")
        if self.state_dim != DEFAULT_STATE_DIM:
            raise ValueError(
                f"Offline dataset has state_dim={DEFAULT_STATE_DIM}, but policy state_dim={self.state_dim}"
            )

        obs_states = np.array([rec.state.to_vector() for rec in records], dtype=np.float64)
        # Augment normalizer & BC anchor set with full-size & compact 4L Zynq-7020 / Kintex-7 states
        # so uncompacted source PCBs (72x64, 108x80) are strictly in-distribution for the shared trunk.
        anchor_4l_states = np.array(
            [
                [
                    4.0, 2.0, 2.0, 72.0, 64.0, 4608.0, 1.125, 16.5, 13.8, 13.8,
                    71.0, 5.0, 4.0, 27.0, 0.24, 29.5, 90.0, 0.42, 0.14, 0.09, 1.50, 40.0,
                ],
                [
                    4.0, 2.0, 2.0, 40.0, 43.0, 1720.0, 0.93, 43.3, 2.15, 2.15,
                    71.0, 5.0, 4.0, 27.0, 0.24, 18.5, 90.0, 0.42, 0.14, 0.09, 0.37, 10.0,
                ],
                [
                    4.0, 2.0, 2.0, 108.0, 80.0, 8640.0, 1.35, 18.2, 16.5, 8.9,
                    115.0, 9.0, 8.0, 28.0, 0.26, 38.0, 0.0, 0.42, 0.14, 0.09, 1.28, 56.0,
                ],
                [
                    4.0, 2.0, 2.0, 74.0, 71.0, 5254.0, 1.04, 30.0, 8.5, 2.8,
                    115.0, 9.0, 8.0, 28.0, 0.26, 28.0, 0.0, 0.42, 0.14, 0.09, 0.55, 24.0,
                ],
            ],
            dtype=np.float64,
        )
        states = np.vstack([obs_states, anchor_4l_states])
        self.fit_state_normalizer(states)

        n_rec = len(records)
        n_anc = anchor_4l_states.shape[0]
        n = n_rec + n_anc
        target_raw = np.zeros((n, RAW_ACTION_DIM), dtype=np.float64)
        sample_weights = np.zeros(n, dtype=np.float64)
        scaled_returns = np.zeros(n, dtype=np.float64)

        # Compact feasible 4-layer placement & softbox anchor priors (strictly < 43x43 = 1849 mm^2)
        prior_placement = {
            "dram_c2c_mm": 18.5,
            "ctrl_to_dram_dy_mm": 19.2,
            "ctrl_lateral_dx_mm": -0.4,
            "dram_stagger_dy_mm": 0.0,
            "edge_clearance_mm": 0.58,
        }
        prior_channel_base = {
            "softbox_pad_lateral_mm": 4.5,
            "softbox_pad_far_mm": 8.6,
            "softbox_out_penalty": 12.0,
            "hub_normal_offset_ratio": 0.50,
            "corridor_penalty_scale": 1.00,
            "in2_void_penalty": 12.0,
        }

        rewards_raw = np.array([float(r.outcome.rl_reward) for r in records], dtype=np.float64)
        advs_raw = np.array([float(r.counterfactual_advantage_vs_pass1) for r in records], dtype=np.float64)
        temp = max(5.0, float(temperature))

        for i, rec in enumerate(records):
            act = rec.action
            st = rec.state

            # Map offline RLActionParams -> 4-layer FanoutRouteHead discrete & continuous targets.
            # Note: 6L/8L stripline and 2L micro-bus runs set use_coupled_diff_backbones=False only
            # because coupled 4L outer-microstrip diff backbones target 4L (2-sig + 2-plane) DDR buses.
            if act.use_coupled_diff_backbones or (st.num_copper_layers != 4 and st.diff_pair_count >= 1):
                if act.exact_data_vias == 2:
                    fo_strat = "coupled_2via"
                else:
                    fo_strat = "coupled_flex0via"
            else:
                fo_strat = "oer_pinswap"

            r_style = "compact"
            chan_vals = dict(prior_channel_base)
            chan_vals["dqs_margin_mm"] = float(
                np.clip(act.dqs_margin_mm, *CHANNEL_PLAN_BOUNDS["dqs_margin_mm"])
            )
            chan_vals["max_accordion_amplitude_mm"] = float(
                np.clip(act.max_accordion_amplitude_mm, *CHANNEL_PLAN_BOUNDS["max_accordion_amplitude_mm"])
            )

            # For 4L condensed trajectories, prefer spread in [2.0, 3.0], ortho_bias=0, via_cost in [320, 380]
            eff_spread = float(act.spread_cost)
            eff_ortho = float(act.ortho_layer_bias)
            if st.num_copper_layers == 4:
                eff_spread = float(np.clip(eff_spread, 2.0, 3.0))
                eff_ortho = 0.0
            cont_vals = {
                "neck_collar_scale": 1.00,
                "via_cost": float(np.clip(act.via_cost, *FANOUT_ROUTE_CONT_BOUNDS["via_cost"])),
                "spread_cost": float(np.clip(eff_spread, *FANOUT_ROUTE_CONT_BOUNDS["spread_cost"])),
                "ortho_layer_bias": float(
                    np.clip(eff_ortho, *FANOUT_ROUTE_CONT_BOUNDS["ortho_layer_bias"])
                ),
                "elastic_tauten_rounds": float(
                    np.clip(act.elastic_tauten_rounds, *FANOUT_ROUTE_CONT_BOUNDS["elastic_tauten_rounds"])
                ),
            }

            target_raw[i] = self.encode_physical_action(
                placement=prior_placement,
                channel_plan=chan_vals,
                fanout_strategy=fo_strat,
                routing_style=r_style,
                fanout_cont=cont_vals,
            )

            # Advantage-weighted BC weight emphasizing multi-layer (>=4L) & positive-advantage clean runs
            adv_term = math.exp(float(np.clip(advs_raw[i] / temp, -1.5, 2.5)))
            rew_term = math.exp(float(np.clip((rewards_raw[i] - 80.0) / 80.0, -1.5, 2.0)))
            layer_boost = 3.0 if st.num_copper_layers == 4 else (1.5 if st.num_copper_layers >= 6 else 0.45)
            clean_boost = 1.6 if rec.outcome.drc_clean else 0.65
            sample_weights[i] = adv_term * rew_term * layer_boost * clean_boost
            scaled_returns[i] = float(rewards_raw[i])

        # Populate the 4 canonical 4L subsystem anchors (spread=2.3, via_cost=340, ortho_bias=0.0, compact)
        anc_chan = dict(prior_channel_base)
        anc_chan["dqs_margin_mm"] = 0.52
        anc_chan["max_accordion_amplitude_mm"] = 4.55
        anc_cont = {
            "neck_collar_scale": 1.00,
            "via_cost": 340.0,
            "spread_cost": 2.30,
            "ortho_layer_bias": 0.05,
            "elastic_tauten_rounds": 4.0,
        }
        for k in range(n_anc):
            idx_a = n_rec + k
            fo_a = "coupled_flex0via" if (k % 2 == 0) else "coupled_2via"
            target_raw[idx_a] = self.encode_physical_action(
                placement=prior_placement,
                channel_plan=anc_chan,
                fanout_strategy=fo_a,
                routing_style="compact",
                fanout_cont=anc_cont,
            )
            sample_weights[idx_a] = 28.0 * float(np.mean(sample_weights[:n_rec]))
            scaled_returns[idx_a] = 195.0

        sample_weights = sample_weights / max(float(np.mean(sample_weights)), 1e-8)

        rng = np.random.default_rng(int(seed))
        params = self.named_parameters()
        bsz = max(4, min(int(batch_size), n))

        init_lp = self.evaluate_log_prob(states, target_raw)
        init_weighted_nll = float(-np.mean(sample_weights * init_lp))
        final_weighted_nll = init_weighted_nll
        final_val_mse = 0.0

        for _ep in range(max(1, int(epochs))):
            perm = rng.permutation(n)
            for start in range(0, n, bsz):
                idx = perm[start : start + bsz]
                sb = states[idx]
                ab = target_raw[idx]
                wb = sample_weights[idx]
                rb = scaled_returns[idx]
                mb = len(idx)

                h2, trunk_cache = self._forward_trunk(sb)
                sub_fr = np.concatenate(
                    [
                        ab[:, [IDX_FANOUT_STRATEGY, IDX_ROUTING_STYLE]],
                        ab[:, SLICE_FANOUT_CONT],
                    ],
                    axis=-1,
                )
                # Freeze log_std during BC pretraining so exploration width stays healthy for online RL!
                _, _, cache_p = self.placement_head.log_prob_and_entropy(h2, ab[:, SLICE_PLACEMENT])
                _, _, cache_c = self.channel_plan_head.log_prob_and_entropy(h2, ab[:, SLICE_CHANNEL])
                _, _, cache_fr = self.fanout_route_head.log_prob_and_entropy(h2, sub_fr)
                vals = self.value_head.forward(h2)

                inv_m = 1.0 / float(mb)
                # Gently anchor placement head (0.25x weight) while training channel/fanout heads at full weight
                d_lp_p = -0.25 * inv_m * wb
                d_lp_full = -1.0 * inv_m * wb
                d_ent_zero = np.zeros(mb, dtype=np.float64)
                d_vals = (0.02 * inv_m) * (vals - rb)

                dh2_p, grads_p = self.placement_head.backward(d_lp_p, d_ent_zero, cache_p)
                dh2_c, grads_c = self.channel_plan_head.backward(d_lp_full, d_ent_zero, cache_c)
                dh2_fr, grads_fr = self.fanout_route_head.backward(d_lp_full, d_ent_zero, cache_fr)
                dh2_v, grads_v = self.value_head.backward(d_vals, h2)
                grads_trunk = self._backward_trunk(dh2_p + dh2_c + dh2_fr + dh2_v, trunk_cache)

                # Zero out log_std grads during offline BC so initial Gaussian std is preserved
                grads_p["placement_head.log_std"] = np.zeros_like(self.placement_head.log_std)
                grads_c["channel_plan_head.log_std"] = np.zeros_like(self.channel_plan_head.log_std)
                grads_fr["fanout_route_head.log_std_cont"] = np.zeros_like(
                    self.fanout_route_head.log_std_cont
                )

                grads: Dict[str, np.ndarray] = {}
                grads.update(grads_trunk)
                grads.update(grads_p)
                grads.update(grads_c)
                grads.update(grads_fr)
                grads.update(grads_v)
                self.optimizer.step(params, grads, lr_override=lr)

        post_lp = self.evaluate_log_prob(states, target_raw)
        post_vals = self.predict_value(states)
        final_weighted_nll = float(-np.mean(sample_weights * post_lp))
        final_val_mse = float(np.mean((post_vals - scaled_returns) ** 2))

        # Reset Adam moment buffers cleanly after offline BC so online PPO starts without stale BC momentum
        self.placement_head.log_std[:] = np.array([-0.40, -0.45, -0.70, -0.75, -0.50], dtype=np.float64)
        self.optimizer = AdamOptimizer(
            self.named_parameters(),
            lr=self.optimizer.lr,
            max_grad_norm=self.optimizer.max_grad_norm,
        )

        return {
            "dataset_path": str(Path(jsonl_path).resolve()),
            "num_records": n_rec,
            "epochs": int(epochs),
            "initial_weighted_nll": round(init_weighted_nll, 4),
            "final_weighted_nll": round(final_weighted_nll, 4),
            "nll_improvement": round(init_weighted_nll - final_weighted_nll, 4),
            "final_value_mse": round(final_val_mse, 4),
        }

    def save_checkpoint(
        self,
        npz_path: Union[str, Path],
        json_path: Optional[Union[str, Path]] = None,
        *,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[Path, Path]:
        """Save all network weights, normalizer stats, Adam buffers (``.npz``) & metadata (``.json``)."""
        out_npz = Path(npz_path)
        out_json = Path(json_path) if json_path is not None else out_npz.with_suffix(".json")
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        out_json.parent.mkdir(parents=True, exist_ok=True)

        arrays: Dict[str, np.ndarray] = {
            "norm.state_mean": self.state_mean.copy(),
            "norm.state_std": self.state_std.copy(),
        }
        for k, v in self.named_parameters().items():
            arrays[f"param.{k}"] = v.copy()
        arrays.update(self.optimizer.to_arrays())
        np.savez(out_npz, **arrays)

        meta: Dict[str, Any] = {
            "schema_version": "rl_4layer_actor_critic_v1",
            "state_dim": self.state_dim,
            "hidden_dim": self.hidden_dim,
            "raw_action_dim": RAW_ACTION_DIM,
            "num_parameters": self.num_parameters(),
            "init_mode": self.init_mode,
            "seed": self.seed,
            "lr": self.optimizer.lr,
            "max_grad_norm": self.optimizer.max_grad_norm,
            "adam_step_count": self.optimizer.step_count,
            "placement_bounds": {k: list(v) for k, v in self.placement_head.bounds_dict.items()},
            "channel_plan_bounds": {k: list(v) for k, v in self.channel_plan_head.bounds_dict.items()},
            "fanout_route_cont_bounds": {
                k: list(v) for k, v in self.fanout_route_head.cont_bounds_dict.items()
            },
            "fanout_strategies": list(FANOUT_STRATEGIES),
            "routing_styles": list(ROUTING_STYLES),
        }
        if extra_metadata:
            meta["extra_metadata"] = dict(extra_metadata)
        out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return out_npz, out_json

    @classmethod
    def load_checkpoint(
        cls,
        npz_path: Union[str, Path],
        json_path: Optional[Union[str, Path]] = None,
    ) -> "MLPActorCritic":
        """Restore an ``MLPActorCritic`` (including normalizer and Adam state) from ``.npz`` + ``.json``."""
        in_npz = Path(npz_path)
        in_json = Path(json_path) if json_path is not None else in_npz.with_suffix(".json")

        meta: Dict[str, Any] = {}
        if in_json.is_file():
            meta = json.loads(in_json.read_text(encoding="utf-8"))

        with np.load(in_npz, allow_pickle=False) as data:
            arrays = {k: np.asarray(data[k]) for k in data.files}

        if "state_dim" in meta and "hidden_dim" in meta:
            state_dim = int(meta["state_dim"])
            hidden_dim = int(meta["hidden_dim"])
        else:
            w1 = arrays["param.trunk.W1"]
            state_dim, hidden_dim = int(w1.shape[0]), int(w1.shape[1])

        p_bounds_raw = meta.get("placement_bounds")
        p_bounds = (
            {k: (float(v[0]), float(v[1])) for k, v in p_bounds_raw.items()}
            if isinstance(p_bounds_raw, Mapping)
            else None
        )

        net = cls(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            placement_bounds=p_bounds,
            lr=float(meta.get("lr", 3e-3)),
            max_grad_norm=float(meta.get("max_grad_norm", 1.0)),
            init_mode=str(meta.get("init_mode", "orthogonal")),
            seed=int(meta.get("seed", 42)),
        )

        if "norm.state_mean" in arrays:
            net.state_mean = np.asarray(arrays["norm.state_mean"], dtype=np.float64).copy()
        if "norm.state_std" in arrays:
            net.state_std = np.asarray(arrays["norm.state_std"], dtype=np.float64).copy()

        params = net.named_parameters()
        for name, target_arr in params.items():
            key = f"param.{name}"
            if key not in arrays:
                raise KeyError(f"Checkpoint {in_npz} missing parameter {key!r}")
            if arrays[key].shape != target_arr.shape:
                raise ValueError(
                    f"Shape mismatch for {key}: checkpoint={arrays[key].shape} vs model={target_arr.shape}"
                )
            target_arr[...] = np.asarray(arrays[key], dtype=np.float64)

        net.optimizer.load_arrays(arrays)
        return net
