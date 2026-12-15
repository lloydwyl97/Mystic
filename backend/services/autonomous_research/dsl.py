"""Safe AST-whitelisted causal strategy DSL for crypto spot DAY_V2 and SCALP_V2 discovery.

Adapts and extends the safe expression concept from `ai-trading-strategy-agents` with:
  1. Strict AST whitelist (never executes code; no attributes, imports, subscripts, lambdas, or kwargs).
  2. Strictly causal rolling indicators (`output[t]` depends exclusively on `bars[:t+1]`).
  3. Cross-asset BTC-to-altcoin lead-lag, rolling correlation, and 4-coin breadth/dispersion series.
  4. Intraday liquidity, wick-absorption, range-expansion, and Amihud illiquidity proxies.
  5. Long-only spot semantics (`entry_long`, `exit_long`, `stop_loss_pct`, `take_profit_pct`, `max_hold_bars`).
"""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

MAX_EXPR_CHARS = 640
MAX_FUNC_CALLS = 36
MAX_LOOKBACK_PERIOD = 600


class ExprValidationError(ValueError):
    """Raised when a strategy expression violates syntax, whitelist, or parameter bounds."""


@dataclass(frozen=True)
class StrategyCandidateSpec:
    """Immutable long-only spot strategy specification for DAY_V2 or SCALP_V2."""

    name: str
    family: str
    engine_id: str  # "DAY_V2" or "SCALP_V2"
    symbol: str  # "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"
    interval: str  # e.g. "15m" for DAY_V2, "5m" or "1m" for SCALP_V2
    entry_long: str
    exit_long: str | None = None
    stop_loss_pct: float = 0.020
    take_profit_pct: float | None = None
    max_hold_bars: int = 6
    generation: int = 1
    parent_ids: tuple[str, ...] = ()
    thesis: str = ""

    def __post_init__(self) -> None:
        eng = str(self.engine_id or "").strip().upper()
        if eng not in {"DAY_V2", "SCALP_V2"}:
            raise ExprValidationError(f"Unsupported engine_id: {self.engine_id!r}")
        sym = str(self.symbol or "").strip().upper().replace("-", "").replace("/", "")
        if sym not in {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"}:
            raise ExprValidationError(f"Unsupported symbol: {self.symbol!r}")
        if not self.entry_long or not str(self.entry_long).strip():
            raise ExprValidationError("entry_long expression is required")
        parse_safe_expr(self.entry_long)
        if self.exit_long is not None and str(self.exit_long).strip():
            parse_safe_expr(self.exit_long)
        max_stop = 0.025 if eng == "DAY_V2" else 0.030
        if not (0.002 <= float(self.stop_loss_pct) <= max_stop + 1e-9):
            raise ExprValidationError(f"stop_loss_pct {self.stop_loss_pct} outside [0.002, {max_stop}]")
        if self.take_profit_pct is not None and not (0.0015 <= float(self.take_profit_pct) <= 0.20):
            raise ExprValidationError(f"take_profit_pct {self.take_profit_pct} outside [0.0015, 0.20]")
        if int(self.max_hold_bars) < 1 or int(self.max_hold_bars) > 120:
            raise ExprValidationError(f"max_hold_bars {self.max_hold_bars} outside [1, 120]")

    @property
    def strategy_id(self) -> str:
        core = {
            "engine_id": self.engine_id,
            "symbol": self.symbol,
            "interval": self.interval,
            "entry_long": self.entry_long.strip(),
            "exit_long": (self.exit_long or "").strip() or None,
            "stop_loss_pct": round(float(self.stop_loss_pct), 5),
            "take_profit_pct": round(float(self.take_profit_pct), 5) if self.take_profit_pct is not None else None,
            "max_hold_bars": int(self.max_hold_bars),
        }
        return hashlib.sha1(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]

    @property
    def setup_name(self) -> str:
        fam_tag = "".join(ch if ch.isalnum() else "_" for ch in self.family.upper()).strip("_")[:18]
        return f"AUTO_{fam_tag}_{self.strategy_id[:6].upper()}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "setup_name": self.setup_name,
            "name": self.name,
            "family": self.family,
            "engine_id": self.engine_id,
            "symbol": self.symbol,
            "interval": self.interval,
            "entry_long": self.entry_long,
            "exit_long": self.exit_long,
            "stop_loss_pct": float(self.stop_loss_pct),
            "take_profit_pct": float(self.take_profit_pct) if self.take_profit_pct is not None else None,
            "max_hold_bars": int(self.max_hold_bars),
            "generation": int(self.generation),
            "parent_ids": list(self.parent_ids),
            "thesis": self.thesis,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StrategyCandidateSpec:
        return cls(
            name=str(payload.get("name") or "autonomous_candidate"),
            family=str(payload.get("family") or "momentum"),
            engine_id=str(payload["engine_id"]),
            symbol=str(payload["symbol"]),
            interval=str(payload.get("interval") or ("15m" if payload["engine_id"] == "DAY_V2" else "5m")),
            entry_long=str(payload["entry_long"]),
            exit_long=payload.get("exit_long") or None,
            stop_loss_pct=float(payload.get("stop_loss_pct") or 0.020),
            take_profit_pct=float(payload["take_profit_pct"]) if payload.get("take_profit_pct") is not None else None,
            max_hold_bars=int(payload.get("max_hold_bars") or 6),
            generation=int(payload.get("generation") or 1),
            parent_ids=tuple(payload.get("parent_ids") or ()),
            thesis=str(payload.get("thesis") or ""),
        )


# ---------------------------------------------------------------------------
# Strictly Causal Vectorized Indicator Primitives (`out[i]` uses only `[:i+1]`)
# ---------------------------------------------------------------------------


def causal_lag(x: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if 0 < n < len(arr):
        out[n:] = arr[:-n]
    elif n == 0:
        out[:] = arr
    return out


def causal_sma(x: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    m = len(arr)
    out = np.full(m, np.nan, dtype=np.float64)
    if n < 1 or m < n:
        return out
    finite = np.isfinite(arr)
    clean = np.where(finite, arr, 0.0)
    csum = np.concatenate(([0.0], np.cumsum(clean)))
    ccnt = np.concatenate(([0], np.cumsum(finite.astype(np.int64))))
    win_sum = csum[n:] - csum[:-n]
    win_cnt = ccnt[n:] - ccnt[:-n]
    valid = win_cnt == n
    out_slice = np.full(m - n + 1, np.nan, dtype=np.float64)
    out_slice[valid] = win_sum[valid] / float(n)
    out[n - 1 :] = out_slice
    return out


def causal_rolling_std(x: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    m = len(arr)
    out = np.full(m, np.nan, dtype=np.float64)
    if n < 2 or m < n:
        return out
    for i in range(n - 1, m):
        w = arr[i - n + 1 : i + 1]
        if np.all(np.isfinite(w)):
            out[i] = float(np.std(w, ddof=1))
    return out


def causal_ema(x: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    m = len(arr)
    out = np.full(m, np.nan, dtype=np.float64)
    if n < 1 or m == 0:
        return out
    alpha = 2.0 / (float(n) + 1.0)
    started = False
    val = 0.0
    seen = 0
    for i in range(m):
        v = arr[i]
        if not np.isfinite(v):
            continue
        if not started:
            val = float(v)
            started = True
        else:
            val = alpha * float(v) + (1.0 - alpha) * val
        seen += 1
        if seen >= n:
            out[i] = val
    return out


def causal_wilder(x: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    m = len(arr)
    out = np.full(m, np.nan, dtype=np.float64)
    if n < 1 or m == 0:
        return out
    acc = 0.0
    seen = 0
    for i in range(m):
        v = arr[i]
        if not np.isfinite(v):
            continue
        seen += 1
        if seen <= n:
            acc += float(v) / float(n)
            if seen == n:
                out[i] = acc
        else:
            acc = (acc * (n - 1) + float(v)) / float(n)
            out[i] = acc
    return out


def causal_rsi(x: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    m = len(arr)
    out = np.full(m, np.nan, dtype=np.float64)
    if n < 2 or m <= n:
        return out
    avg_g = 0.0
    avg_l = 0.0
    seen = 0
    for i in range(1, m):
        if not (np.isfinite(arr[i]) and np.isfinite(arr[i - 1])):
            continue
        ch = float(arr[i] - arr[i - 1])
        g = ch if ch > 0.0 else 0.0
        lo = -ch if ch < 0.0 else 0.0
        seen += 1
        if seen <= n:
            avg_g += g / float(n)
            avg_l += lo / float(n)
            if seen < n:
                continue
        else:
            avg_g = (avg_g * (n - 1) + g) / float(n)
            avg_l = (avg_l * (n - 1) + lo) / float(n)
        if avg_l <= 1e-15:
            out[i] = 100.0 if avg_g > 0.0 else 50.0
        else:
            out[i] = 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return out


def causal_true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    m = len(close)
    out = np.full(m, np.nan, dtype=np.float64)
    if m == 0:
        return out
    out[0] = float(high[0] - low[0])
    prev_c = close[:-1]
    a = high[1:] - low[1:]
    b = np.abs(high[1:] - prev_c)
    c = np.abs(low[1:] - prev_c)
    out[1:] = np.maximum(a, np.maximum(b, c))
    return out


def causal_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int) -> np.ndarray:
    return causal_wilder(causal_true_range(high, low, close), n)


def causal_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int) -> np.ndarray:
    m = len(close)
    if m <= n * 2:
        return np.full(m, np.nan, dtype=np.float64)
    up = np.zeros(m, dtype=np.float64)
    dn = np.zeros(m, dtype=np.float64)
    du = high[1:] - high[:-1]
    dd = low[:-1] - low[1:]
    up[1:] = np.where((du > dd) & (du > 0.0), du, 0.0)
    dn[1:] = np.where((dd > du) & (dd > 0.0), dd, 0.0)
    atr_v = causal_atr(high, low, close, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = 100.0 * causal_wilder(up, n) / atr_v
        mdi = 100.0 * causal_wilder(dn, n) / atr_v
        denom = pdi + mdi
        dx = np.where(denom > 1e-12, 100.0 * np.abs(pdi - mdi) / denom, np.nan)
    return causal_wilder(dx, n)


def causal_rolling_max(x: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    m = len(arr)
    out = np.full(m, np.nan, dtype=np.float64)
    if n < 1 or m < n:
        return out
    for i in range(n - 1, m):
        w = arr[i - n + 1 : i + 1]
        if np.all(np.isfinite(w)):
            out[i] = float(np.max(w))
    return out


def causal_rolling_min(x: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    m = len(arr)
    out = np.full(m, np.nan, dtype=np.float64)
    if n < 1 or m < n:
        return out
    for i in range(n - 1, m):
        w = arr[i - n + 1 : i + 1]
        if np.all(np.isfinite(w)):
            out[i] = float(np.min(w))
    return out


def causal_zscore(x: np.ndarray, n: int) -> np.ndarray:
    mu = causal_sma(x, n)
    sd = causal_rolling_std(x, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.asarray(x, dtype=np.float64) - mu) / sd
    return np.where(np.isfinite(z) & (sd > 1e-12), z, np.nan)


def causal_roc(x: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    prev = causal_lag(arr, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = arr / prev - 1.0
    return np.where(np.isfinite(r) & (prev > 0.0), r, np.nan)


def causal_linreg(x: np.ndarray, n: int, want_slope: bool) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    m = len(arr)
    out = np.full(m, np.nan, dtype=np.float64)
    if n < 2 or m < n:
        return out
    idx = np.arange(n, dtype=np.float64)
    sx = float(idx.sum())
    sxx = float((idx * idx).sum())
    den = n * sxx - sx * sx
    if abs(den) <= 1e-12:
        return out
    for i in range(n - 1, m):
        w = arr[i - n + 1 : i + 1]
        if not np.all(np.isfinite(w)):
            continue
        sy = float(w.sum())
        sxy = float((idx * w).sum())
        slope = (n * sxy - sx * sy) / den
        out[i] = slope if want_slope else ((sy - slope * sx) / n + slope * (n - 1))
    return out


def causal_fv_gap(x: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    fv = causal_linreg(arr, n, False)
    resid = arr - fv
    sd = causal_rolling_std(resid, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = resid / sd
    return np.where(np.isfinite(z) & (sd > 1e-12), z, np.nan)


def causal_vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray, n: int) -> np.ndarray:
    tp = (high + low + close) / 3.0
    pv = causal_sma(tp * volume, n)
    vv = causal_sma(volume, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = pv / vv
    return np.where(np.isfinite(out) & (vv > 1e-12), out, np.nan)


def causal_stoch_k(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int) -> np.ndarray:
    hh = causal_rolling_max(high, n)
    ll = causal_rolling_min(low, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 100.0 * (close - ll) / (hh - ll)
    return np.where(np.isfinite(k) & ((hh - ll) > 1e-12), k, np.nan)


def causal_pct_rank(x: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    m = len(arr)
    out = np.full(m, np.nan, dtype=np.float64)
    if n < 2 or m < n:
        return out
    for i in range(n - 1, m):
        w = arr[i - n + 1 : i + 1]
        if np.all(np.isfinite(w)):
            out[i] = float(np.mean(w <= w[-1]))
    return out


def causal_rolling_corr(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    m = min(len(xa), len(xb))
    out = np.full(m, np.nan, dtype=np.float64)
    if n < 4 or m < n:
        return out
    for i in range(n - 1, m):
        wa = xa[i - n + 1 : i + 1]
        wb = xb[i - n + 1 : i + 1]
        if not (np.all(np.isfinite(wa)) and np.all(np.isfinite(wb))):
            continue
        sda = float(np.std(wa, ddof=1))
        sdb = float(np.std(wb, ddof=1))
        if sda > 1e-12 and sdb > 1e-12:
            out[i] = float(np.corrcoef(wa, wb)[0, 1])
    return out


def _as_bool(v: Any) -> np.ndarray:
    arr = np.asarray(v)
    if arr.dtype == np.bool_:
        return arr
    f = arr.astype(np.float64)
    return (f != 0.0) & np.isfinite(f)


def _cross_above(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    xa, xb = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    la, lb = causal_lag(xa, 1), causal_lag(xb, 1)
    return (xa > xb) & (la <= lb)


def _cross_below(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    xa, xb = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    la, lb = causal_lag(xa, 1), causal_lag(xb, 1)
    return (xa < xb) & (la >= lb)


@dataclass(frozen=True)
class _FnDef:
    fn: Callable[..., Any]
    sig: str  # s=series, i=int literal, f=float literal
    needs_ctx: bool = False


FUNCTIONS: dict[str, _FnDef] = {
    "sma": _FnDef(causal_sma, "si"),
    "ema": _FnDef(causal_ema, "si"),
    "wilder": _FnDef(causal_wilder, "si"),
    "rsi": _FnDef(causal_rsi, "si"),
    "zscore": _FnDef(causal_zscore, "si"),
    "roc": _FnDef(causal_roc, "si"),
    "pct_rank": _FnDef(causal_pct_rank, "si"),
    "stdev": _FnDef(causal_rolling_std, "si"),
    "highest": _FnDef(causal_rolling_max, "si"),
    "lowest": _FnDef(causal_rolling_min, "si"),
    "bb_upper": _FnDef(lambda x, n, k: causal_sma(x, n) + k * causal_rolling_std(x, n), "sif"),
    "bb_lower": _FnDef(lambda x, n, k: causal_sma(x, n) - k * causal_rolling_std(x, n), "sif"),
    "fair_value": _FnDef(lambda x, n: causal_linreg(x, n, False), "si"),
    "fv_gap": _FnDef(causal_fv_gap, "si"),
    "linreg_slope": _FnDef(lambda x, n: causal_linreg(x, n, True), "si"),
    "atr": _FnDef(lambda ctx, n: causal_atr(ctx.high, ctx.low, ctx.close, n), "i", True),
    "adx": _FnDef(lambda ctx, n: causal_adx(ctx.high, ctx.low, ctx.close, n), "i", True),
    "stoch_k": _FnDef(lambda ctx, n: causal_stoch_k(ctx.high, ctx.low, ctx.close, n), "i", True),
    "vwap": _FnDef(lambda ctx, n: causal_vwap(ctx.high, ctx.low, ctx.close, ctx.volume, n), "i", True),
    "lag": _FnDef(causal_lag, "si"),
    "diff": _FnDef(lambda x, n: np.asarray(x, dtype=np.float64) - causal_lag(x, n), "si"),
    "rising": _FnDef(lambda x, n: np.asarray(x, dtype=np.float64) > causal_lag(x, n), "si"),
    "falling": _FnDef(lambda x, n: np.asarray(x, dtype=np.float64) < causal_lag(x, n), "si"),
    "streak": _FnDef(lambda c, n: causal_sma(_as_bool(c).astype(np.float64), n) >= 1.0 - 1e-9, "si"),
    "corr": _FnDef(causal_rolling_corr, "ssi"),
    "cross_above": _FnDef(_cross_above, "ss"),
    "cross_below": _FnDef(_cross_below, "ss"),
    "abs": _FnDef(lambda x: np.abs(np.asarray(x, dtype=np.float64)), "s"),
    "max": _FnDef(lambda a, b: np.fmax(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)), "ss"),
    "min": _FnDef(lambda a, b: np.fmin(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)), "ss"),
}

VARIABLES: frozenset[str] = frozenset(
    {
        # Single-asset OHLCV & bar geometry
        "open",
        "high",
        "low",
        "close",
        "volume",
        "hl2",
        "hlc3",
        "ret",
        "range_bps",
        "wick_low_ratio",
        "wick_high_ratio",
        # Calendar / session seasonality
        "dow",
        "hour",
        # Liquidity & order-flow proxies
        "vol_surge",
        "illiq_z",
        "flow_imb",
        # Cross-asset BTC leadership, lead-lag & universe correlation/breadth
        "btc_ret",
        "btc_roc_3",
        "btc_roc_5",
        "btc_roc_12",
        "btc_lag_1",
        "btc_lag_3",
        "btc_lag_6",
        "btc_corr_24",
        "univ_breadth",
        "univ_disp",
    }
)

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.UnaryOp,
    ast.Not,
    ast.USub,
    ast.UAdd,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Compare,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
)


@lru_cache(maxsize=8192)
def parse_safe_expr(expr: str) -> ast.Expression:
    if not isinstance(expr, str) or not expr.strip():
        raise ExprValidationError("Expression cannot be empty")
    cleaned = expr.strip().replace("&&", " and ").replace("||", " or ")
    if len(cleaned) > MAX_EXPR_CHARS:
        raise ExprValidationError(f"Expression exceeds {MAX_EXPR_CHARS} chars")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ExprValidationError(f"Syntax error: {exc.msg}") from None

    calls = 0
    fn_name_ids = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if id(node) in fn_name_ids:
            continue
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ExprValidationError(f"Disallowed AST node: {type(node).__name__}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool)):
            raise ExprValidationError("Only int/float/bool constants are allowed")
        if isinstance(node, ast.Name) and node.id not in VARIABLES and node.id not in {"True", "False"}:
            raise ExprValidationError(f"Unknown variable: {node.id!r}")
        if isinstance(node, ast.Call):
            calls += 1
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
                raise ExprValidationError(f"Unknown function: {getattr(node.func, 'id', '?')!r}")
            if node.keywords:
                raise ExprValidationError("Keyword arguments are disallowed")
            spec = FUNCTIONS[node.func.id]
            if len(node.args) != len(spec.sig):
                raise ExprValidationError(f"{node.func.id}() expects {len(spec.sig)} args, got {len(node.args)}")
            for arg, kind in zip(node.args, spec.sig, strict=True):
                if kind == "i":
                    if not (isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and not isinstance(arg.value, bool) and float(arg.value).is_integer()):
                        raise ExprValidationError(f"{node.func.id}() period must be an integer literal")
                    if not (1 <= int(arg.value) <= MAX_LOOKBACK_PERIOD):
                        raise ExprValidationError(f"{node.func.id}() period must be in 1..{MAX_LOOKBACK_PERIOD}")
                elif kind == "f":
                    if not (isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and not isinstance(arg.value, bool)):
                        raise ExprValidationError(f"{node.func.id}() threshold must be a numeric literal")
    if calls > MAX_FUNC_CALLS:
        raise ExprValidationError(f"Too many function calls ({calls} > {MAX_FUNC_CALLS})")
    return tree


@lru_cache(maxsize=8192)
def max_expr_lookback(expr: str | None) -> int:
    if not expr or not expr.strip():
        return 1
    tree = parse_safe_expr(expr)

    def _walk(node: ast.AST) -> int:
        if isinstance(node, ast.Name):
            if node.id in {"btc_corr_24", "vol_surge", "illiq_z"}:
                return 25
            if node.id == "btc_roc_12":
                return 13
            if node.id in {"btc_lag_6", "btc_roc_5"}:
                return 7
            return 2
        if isinstance(node, ast.Call):
            spec = FUNCTIONS[node.func.id]
            own = sum(int(a.value) for a, k in zip(node.args, spec.sig, strict=True) if k == "i")
            sub = max([_walk(a) for a, k in zip(node.args, spec.sig, strict=True) if k == "s"] or [0])
            return own + sub
        return max([_walk(c) for c in ast.iter_child_nodes(node)] or [0])

    return max(2, _walk(tree))


class CausalEvaluator:
    """Dataset-scoped causal expression evaluator with shared indicator memoization."""

    def __init__(
        self,
        *,
        ts_sec: np.ndarray,
        open_: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        volume: np.ndarray,
        btc_close: np.ndarray | None = None,
        universe_closes: dict[str, np.ndarray] | None = None,
        flow_imbalance: np.ndarray | None = None,
    ) -> None:
        self.ts_sec = np.asarray(ts_sec, dtype=np.float64)
        self.open = np.asarray(open_, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        self.low = np.asarray(low, dtype=np.float64)
        self.close = np.asarray(close, dtype=np.float64)
        self.volume = np.asarray(volume, dtype=np.float64)
        self.btc_close = np.asarray(btc_close, dtype=np.float64) if btc_close is not None else self.close
        self.universe_closes = universe_closes or {}
        self.flow_imbalance = np.asarray(flow_imbalance, dtype=np.float64) if flow_imbalance is not None else None
        self.n = len(self.close)
        self._vars: dict[str, np.ndarray] = {}
        self._cache: dict[str, np.ndarray] = {}
        self._cond_cache: dict[str, np.ndarray] = {}

    def var(self, name: str) -> np.ndarray:
        hit = self._vars.get(name)
        if hit is not None:
            return hit
        n = self.n
        if name in {"open", "high", "low", "close", "volume"}:
            v = getattr(self, name)
        elif name == "hl2":
            v = (self.high + self.low) * 0.5
        elif name == "hlc3":
            v = (self.high + self.low + self.close) / 3.0
        elif name == "ret":
            v = causal_roc(self.close, 1)
        elif name == "range_bps":
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.where(self.close > 0, (self.high - self.low) / self.close * 1e4, np.nan)
        elif name == "wick_low_ratio":
            span = np.maximum(self.high - self.low, self.close * 1e-5)
            body_lo = np.minimum(self.open, self.close)
            v = np.clip((body_lo - self.low) / span, 0.0, 1.0)
        elif name == "wick_high_ratio":
            span = np.maximum(self.high - self.low, self.close * 1e-5)
            body_hi = np.maximum(self.open, self.close)
            v = np.clip((self.high - body_hi) / span, 0.0, 1.0)
        elif name == "dow":
            days = np.floor(self.ts_sec / 86400.0).astype(np.int64)
            v = ((days + 3) % 7).astype(np.float64)
        elif name == "hour":
            hrs = (np.floor(self.ts_sec / 3600.0).astype(np.int64)) % 24
            v = hrs.astype(np.float64)
        elif name == "vol_surge":
            v_avg = causal_sma(self.volume, 20)
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.where(v_avg > 1e-12, np.clip(self.volume / v_avg, 0.0, 10.0), 1.0)
        elif name == "illiq_z":
            ret_abs = np.abs(self.var("ret"))
            dollar_vol = np.maximum(self.close * self.volume, 1.0)
            amihud = ret_abs / dollar_vol
            v = np.nan_to_num(causal_zscore(amihud, 24), nan=0.0)
        elif name == "flow_imb":
            if self.flow_imbalance is not None and len(self.flow_imbalance) == n:
                v = self.flow_imbalance
            else:
                # Causal signed-body * volume-surge order-flow proxy when raw aggTrade tape is absent
                span = np.maximum(self.high - self.low, self.close * 1e-5)
                signed_body = (self.close - self.open) / span
                v = np.clip(signed_body * np.minimum(self.var("vol_surge"), 3.0) / 3.0, -1.0, 1.0)
        elif name == "btc_ret":
            v = causal_roc(self.btc_close, 1)
        elif name == "btc_roc_3":
            v = causal_roc(self.btc_close, 3)
        elif name == "btc_roc_5":
            v = causal_roc(self.btc_close, 5)
        elif name == "btc_roc_12":
            v = causal_roc(self.btc_close, 12)
        elif name == "btc_lag_1":
            v = self.var("btc_ret") - self.var("ret")
        elif name == "btc_lag_3":
            v = causal_roc(self.btc_close, 3) - causal_roc(self.close, 3)
        elif name == "btc_lag_6":
            v = causal_roc(self.btc_close, 6) - causal_roc(self.close, 6)
        elif name == "btc_corr_24":
            v = causal_rolling_corr(self.var("ret"), self.var("btc_ret"), 24)
        elif name in {"univ_breadth", "univ_disp"}:
            rets_list = []
            for u_arr in self.universe_closes.values():
                if len(u_arr) == n:
                    rets_list.append(causal_roc(u_arr, 3))
            if len(rets_list) >= 2:
                mat = np.vstack(rets_list)
                valid_cols = np.all(np.isfinite(mat), axis=0)
                b_out = np.full(n, np.nan, dtype=np.float64)
                d_out = np.full(n, np.nan, dtype=np.float64)
                if np.any(valid_cols):
                    b_out[valid_cols] = np.mean(mat[:, valid_cols] > 0.0, axis=0)
                    d_out[valid_cols] = np.std(mat[:, valid_cols], axis=0)
                self._vars["univ_breadth"] = b_out
                self._vars["univ_disp"] = d_out
                v = self._vars[name]
            else:
                v = np.where(np.isfinite(self.var("btc_roc_3")), (self.var("btc_roc_3") > 0.0).astype(np.float64), np.nan) if name == "univ_breadth" else np.zeros(n, dtype=np.float64)
        else:
            raise ExprValidationError(f"Unhandled variable: {name}")
        self._vars[name] = v
        return v

    def evaluate_condition(self, expr: str | None) -> np.ndarray | None:
        if expr is None or not expr.strip():
            return None
        cached = self._cond_cache.get(expr)
        if cached is not None:
            return cached
        tree = parse_safe_expr(expr)
        raw = self._eval_node(tree.body)
        if np.ndim(raw) == 0:
            raw = np.full(self.n, float(raw), dtype=np.float64)
        res = np.ascontiguousarray(_as_bool(raw))
        if len(self._cond_cache) > 8192:
            self._cond_cache.clear()
        self._cond_cache[expr] = res
        return res

    def _eval_node(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "True":
                return 1.0
            if node.id == "False":
                return 0.0
            return self.var(node.id)
        if isinstance(node, ast.BoolOp):
            parts = [_as_bool(self._eval_node(v)) for v in node.values]
            acc = parts[0]
            for p in parts[1:]:
                acc = np.logical_and(acc, p) if isinstance(node.op, ast.And) else np.logical_or(acc, p)
            return acc
        if isinstance(node, ast.UnaryOp):
            val = self._eval_node(node.operand)
            if isinstance(node.op, ast.Not):
                return np.logical_not(_as_bool(val))
            if isinstance(node.op, ast.USub):
                return -np.asarray(val, dtype=np.float64)
            return val
        if isinstance(node, ast.BinOp):
            left = np.asarray(self._eval_node(node.left), dtype=np.float64)
            right = np.asarray(self._eval_node(node.right), dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                if isinstance(node.op, ast.Add):
                    out = left + right
                elif isinstance(node.op, ast.Sub):
                    out = left - right
                elif isinstance(node.op, ast.Mult):
                    out = left * right
                else:
                    out = left / right
            if np.ndim(out):
                out = np.where(np.isfinite(out), out, np.nan)
            return out
        if isinstance(node, ast.Compare):
            left = np.asarray(self._eval_node(node.left), dtype=np.float64)
            res = None
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = np.asarray(self._eval_node(comp), dtype=np.float64)
                with np.errstate(invalid="ignore"):
                    if isinstance(op, ast.Lt):
                        cur = left < right
                    elif isinstance(op, ast.LtE):
                        cur = left <= right
                    elif isinstance(op, ast.Gt):
                        cur = left > right
                    elif isinstance(op, ast.GtE):
                        cur = left >= right
                    elif isinstance(op, ast.Eq):
                        cur = np.isclose(left, right) & np.isfinite(left) & np.isfinite(right)
                    else:
                        cur = ~np.isclose(left, right) & np.isfinite(left) & np.isfinite(right)
                res = cur if res is None else np.logical_and(res, cur)
                left = right
            return res
        if isinstance(node, ast.Call):
            key = ast.dump(node)
            hit = self._cache.get(key)
            if hit is not None:
                return hit
            spec = FUNCTIONS[node.func.id]
            args: list[Any] = []
            for arg, kind in zip(node.args, spec.sig, strict=True):
                if kind == "i":
                    args.append(int(arg.value))
                elif kind == "f":
                    args.append(float(arg.value))
                else:
                    val = self._eval_node(arg)
                    if np.ndim(val) == 0:
                        val = np.full(self.n, float(val), dtype=np.float64)
                    args.append(np.ascontiguousarray(val, dtype=np.float64))
            computed = np.asarray(spec.fn(self, *args) if spec.needs_ctx else spec.fn(*args), dtype=np.float64)
            if len(self._cache) > 8192:
                self._cache.clear()
            self._cache[key] = computed
            return computed
        raise ExprValidationError(f"Unsupported AST node: {type(node).__name__}")
