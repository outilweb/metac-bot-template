"""
Statistical forecasts for market questions, with no LLM call.

Market questions (Market Pulse, and FutureEval questions on a stock's closing
price) ask about prices, yields and volatility over a few days or weeks. Over
such horizons markets are close to a random walk, so the best forecast is a
well-calibrated spread around today's value. An LLM guesses that spread badly;
this module measures it from free daily data:
  - Yahoo Finance daily prices (stocks, futures, ^TNX for the 10-year yield);
  - the Cboe VIX history CSV (daily high and close).

Supported question families (recognised from the question's own resolution
criteria, so new quarters with other assets work without code changes):
  - "return_diff": percent return of asset A minus asset B over a period
    (two Yahoo Finance links in the resolution criteria);
  - "level": value of a yield (FRED DGS10, proxied by Yahoo ^TNX) or a stock's
    closing price at the end of a period or on a date;
  - "vix_max": highest intraday VIX value over a period.

Method ("filtered historical simulation"):
  1. take every historical window with the same number of trading days as the
     question's horizon and measure the outcome over it (about 8 years);
  2. remove the average drift (no view on direction);
  3. rescale to today's volatility (a blend of recent and long-run volatility);
  4. smooth the resulting samples into the CDF Metaculus expects.
For the VIX, windows are weighted toward days when the VIX was near its
current level, because VIX spikes depend strongly on its starting level.

Everything here only needs httpx and numpy, so it runs at almost no CPU cost.
Any failure returns None and the question falls back to the LLM pipeline.
"""
from __future__ import annotations

import csv
import io
import logging
import math
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from urllib.parse import unquote

import httpx
import numpy as np

logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) metaculus-forecasting-bot"}
YAHOO_CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
CBOE_VIX_CSV = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
FRED_API = "https://api.stlouisfed.org/fred/series/observations"
# FRED series modelled with relative (log) changes: credit spreads move in
# proportion to their level (backtest on the high-yield spread BAMLH0A0HYM2:
# log score -0.03 with log changes vs -0.08 with absolute changes). Yields use
# absolute changes.
FRED_LOG_SCALE_PREFIXES = ("BAML",)

HISTORY_YEARS = 8  # windows used for the return and level models
RECENT_VOL_WEIGHT = 0.6  # weight of recent (EWMA) variance vs long-run variance
EWMA_LAMBDA = 0.94
# Backtests (backtest_market_model.py) showed the raw windows slightly too
# narrow (volatility clusters more than a blend of two estimates captures),
# so every spread is widened by this factor.
SPREAD_INFLATION = 1.1
# Days further than this many (robust) standard deviations from the median
# are clipped when measuring volatility.
WINSOR_SIGMAS = 5.0

# NYSE full-day closures (the futures used here follow the same calendar for
# these days). Used to count trading days in a period.
NYSE_HOLIDAYS = {
    date(2025, 1, 1), date(2025, 1, 9), date(2025, 1, 20), date(2025, 2, 17),
    date(2025, 4, 18), date(2025, 5, 26), date(2025, 6, 19), date(2025, 7, 4),
    date(2025, 9, 1), date(2025, 11, 27), date(2025, 12, 25),
    date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3),
    date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7),
    date(2026, 11, 26), date(2026, 12, 25),
    date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26),
    date(2027, 5, 31), date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6),
    date(2027, 11, 25), date(2027, 12, 24),
    date(2028, 1, 17), date(2028, 2, 21), date(2028, 4, 14), date(2028, 5, 29),
    date(2028, 6, 19), date(2028, 7, 4), date(2028, 9, 4), date(2028, 11, 23),
    date(2028, 12, 25),
}

# Equity-index futures roll every quarter (third Friday of Mar/Jun/Sep/Dec).
# Yahoo's continuous series (ES=F, NQ=F...) jumps by roughly 0.5-1.5% around
# that day, which shows up in the question's outcome. Measured on 2024-2026
# data; added as extra noise when a period contains the roll.
INDEX_FUTURES_ROLL_NOISE = {"ES=F": 0.9, "NQ=F": 1.1, "YM=F": 0.9, "RTY=F": 1.0}  # percent
INDEX_FUTURES_ROLL_CORRELATION = 0.9

# Proxy mismatch: Yahoo ^TNX vs the FRED DGS10 value used for resolution
# (both are 10-year yields, measured slightly differently). Measured on 500
# days to 2026-12: mean gap 0.003 pp, std 0.010 pp; doubled for safety
# (Yahoo's last bar can be an intraday value).
TNX_PROXY_NOISE = 0.02  # percentage points

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


# ---------------------------------------------------------------- calendar

def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in NYSE_HOLIDAYS


def trading_days(start: date, end: date) -> list[date]:
    """Trading days d with start <= d <= end."""
    out, d = [], start
    while d <= end:
        if is_trading_day(d):
            out.append(d)
        d += timedelta(days=1)
    return out


def third_friday(year: int, month: int) -> date:
    d = date(year, month, 15)
    return d + timedelta(days=(4 - d.weekday()) % 7)


def contains_index_roll(start: date, end: date) -> bool:
    for y in {start.year, end.year}:
        for m in (3, 6, 9, 12):
            if start - timedelta(days=1) <= third_friday(y, m) <= end:
                return True
    return False


# ---------------------------------------------------------------- data

@dataclass
class Series:
    dates: list[date]
    close: np.ndarray
    high: np.ndarray | None = None
    adjclose: np.ndarray | None = None
    source: str = ""


_cache: dict[str, Series] = {}


def yahoo(symbol: str, years: int = 10) -> Series:
    key = f"yahoo:{symbol}:{years}"
    if key in _cache:
        return _cache[key]
    resp = httpx.get(
        YAHOO_CHART.format(symbol=symbol),
        params={"range": f"{years}y", "interval": "1d"},
        headers=HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    result = resp.json()["chart"]["result"][0]
    offset = int(result["meta"].get("gmtoffset") or 0)
    quote = result["indicators"]["quote"][0]
    close = np.array(quote["close"], dtype=float)
    high = np.array(quote["high"], dtype=float)
    adj = result["indicators"].get("adjclose")
    adjclose = np.array(adj[0]["adjclose"], dtype=float) if adj else close.copy()
    dates = [
        (datetime.fromtimestamp(ts + offset, tz=timezone.utc)).date()
        for ts in result["timestamp"]
    ]
    ok = ~(np.isnan(close) | np.isnan(adjclose))
    # keep one bar per date (Yahoo sometimes repeats the live bar)
    rows: dict[date, tuple[float, float, float]] = {}
    for d, c, h, a, good in zip(dates, close, high, adjclose, ok):
        if good:
            rows[d] = (c, h, a)
    ds = sorted(rows)
    series = Series(
        dates=ds,
        close=np.array([rows[d][0] for d in ds]),
        high=np.array([rows[d][1] for d in ds]),
        adjclose=np.array([rows[d][2] for d in ds]),
        source=f"Yahoo Finance {symbol}",
    )
    if len(ds) < 300:
        raise ValueError(f"Too little Yahoo data for {symbol}: {len(ds)} days")
    _cache[key] = series
    return series


def cboe_vix() -> Series:
    if "cboe:vix" in _cache:
        return _cache["cboe:vix"]
    resp = httpx.get(CBOE_VIX_CSV, headers=HEADERS, timeout=30, follow_redirects=True)
    resp.raise_for_status()
    rows = []
    for r in csv.DictReader(io.StringIO(resp.text)):
        try:
            d = datetime.strptime(r["DATE"], "%m/%d/%Y").date()
            rows.append((d, float(r["HIGH"]), float(r["CLOSE"])))
        except (KeyError, ValueError):
            continue
    rows.sort()
    series = Series(
        dates=[r[0] for r in rows],
        high=np.array([r[1] for r in rows]),
        close=np.array([r[2] for r in rows]),
        source="Cboe VIX history",
    )
    # The Cboe file is published after the close; add today's live value
    # from Yahoo when it is newer.
    try:
        live = yahoo("^VIX", years=1)
        if live.dates[-1] > series.dates[-1]:
            series.dates.append(live.dates[-1])
            series.high = np.append(series.high, live.high[-1])
            series.close = np.append(series.close, live.close[-1])
    except Exception as e:  # the Cboe data alone is fine
        logger.debug(f"No live VIX from Yahoo: {e}")
    _cache["cboe:vix"] = series
    return series


def fred(series_id: str) -> Series:
    """
    A FRED series through the official API. Needs a free FRED_API_KEY in the
    environment (https://fred.stlouisfed.org/docs/api/api_key.html); the
    fred.stlouisfed.org website itself often blocks automated downloads.
    """
    key = f"fred:{series_id}"
    if key in _cache:
        return _cache[key]
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise ValueError("No FRED_API_KEY")
    start = (datetime.now(timezone.utc).date() - timedelta(days=365 * 10)).isoformat()
    resp = httpx.get(
        FRED_API,
        params={"series_id": series_id, "api_key": api_key, "file_type": "json", "observation_start": start},
        headers=HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    rows = []
    for o in resp.json().get("observations", []):
        try:
            rows.append((date.fromisoformat(o["date"]), float(o["value"])))
        except (KeyError, ValueError):  # "." marks a missing day
            continue
    if len(rows) < 300:
        raise ValueError(f"Too little FRED data for {series_id}: {len(rows)} days")
    values = np.array([r[1] for r in rows])
    series = Series(dates=[r[0] for r in rows], close=values, high=values, adjclose=values,
                    source=f"FRED {series_id}")
    _cache[key] = series
    return series


def load(symbol: str) -> Series:
    """'FRED:XXX' -> FRED series, anything else -> Yahoo Finance symbol."""
    if symbol.startswith("FRED:"):
        return fred(symbol.removeprefix("FRED:"))
    return yahoo(symbol)


# ---------------------------------------------------------------- question spec

@dataclass
class MarketSpec:
    kind: str  # "return_diff" | "level" | "vix_max"
    symbols: tuple[str, ...]
    end: date
    start: date | None = None
    log_scale: bool = False  # level of a price (log changes) vs a yield (absolute changes)
    use_adjclose: bool = False
    notes: list[str] = field(default_factory=list)


def _text_of(post: dict, question: dict) -> str:
    group = post.get("group_of_questions") or {}
    parts = [
        post.get("title") or "",
        question.get("title") or "",
        question.get("resolution_criteria") or group.get("resolution_criteria") or "",
        question.get("fine_print") or group.get("fine_print") or "",
    ]
    return "\n".join(parts)


def _parse_period(label: str, resolve_time: str | None) -> tuple[date, date] | None:
    """'Dec 7 - Dec 18', 'Nov 9-20 (wider range)', 'Dec 21 - Jan 1' -> dates."""
    m = re.search(
        r"\b([A-Z][a-z]{2})[a-z]*\.?\s*(\d{1,2})\s*[-–]\s*(?:([A-Z][a-z]{2})[a-z]*\.?\s*)?(\d{1,2})\b",
        label or "",
    )
    if not m or not resolve_time:
        return None
    m1 = MONTHS.get(m.group(1).lower())
    m2 = MONTHS.get((m.group(3) or m.group(1)).lower())
    if not m1 or not m2:
        return None
    resolve = datetime.fromisoformat(resolve_time.replace("Z", "+00:00")).date()
    end_year = resolve.year if m2 <= resolve.month + 1 else resolve.year - 1
    end = date(end_year, m2, int(m.group(4)))
    start_year = end_year if m1 <= m2 else end_year - 1
    start = date(start_year, m1, int(m.group(2)))
    if not (start <= end and (end - start).days <= 40):
        return None
    return start, end


def _parse_date_in_title(title: str) -> date | None:
    m = re.search(r"\bon ([A-Z][a-z]+)\.? (\d{1,2}),? (\d{4})", title or "")
    if not m:
        return None
    month = MONTHS.get(m.group(1)[:3].lower())
    if not month:
        return None
    try:
        return date(int(m.group(3)), month, int(m.group(2)))
    except ValueError:
        return None


def parse_spec(post: dict, question: dict) -> MarketSpec | None:
    """Recognise a supported market question, or return None."""
    if question.get("type") not in ("numeric", "discrete"):
        return None
    text = _text_of(post, question)
    low = text.lower()
    # The period is in the subquestion label in Market Pulse groups, and in the
    # title when FutureEval reuses the question on its own ("... (Dec 7 - Dec 18)").
    label = question.get("label") or question.get("title") or post.get("title") or ""
    resolve_time = question.get("scheduled_resolve_time")
    links = []
    for raw in re.findall(r"finance\.yahoo\.com/quote/([^/\s\)\]\?]+)", text):
        sym = unquote(raw).upper()
        if sym not in links:
            links.append(sym)

    if "vix" in low and "maximum" in low and "intraday" in low:
        period = _parse_period(label, resolve_time)
        if period:
            return MarketSpec("vix_max", ("^VIX",), end=period[1], start=period[0])
        return None

    fred_link = re.search(r"fred\.stlouisfed\.org/series/([A-Za-z0-9]+)", text)
    if fred_link:
        series_id = fred_link.group(1).upper()
        period = _parse_period(label, resolve_time)
        end = period[1] if period else _parse_date_in_title(question.get("title") or post.get("title") or "")
        if not end:
            return None
        if series_id == "DGS10":
            # Yahoo ^TNX follows DGS10 within 0.01 pp and is a day or two more
            # recent than FRED, so it is used even when a FRED key is set.
            return MarketSpec("level", ("^TNX",), end=end, notes=["DGS10 proxied by Yahoo ^TNX"])
        if os.getenv("FRED_API_KEY"):
            return MarketSpec("level", (f"FRED:{series_id}",), end=end,
                              log_scale=series_id.startswith(FRED_LOG_SCALE_PREFIXES))
        return None  # no free data source without a FRED key: the LLM handles it

    if len(links) >= 2 and "return" in low:
        period = _parse_period(label, resolve_time)
        if period:
            return MarketSpec(
                "return_diff", (links[0], links[1]), end=period[1], start=period[0],
                use_adjclose="adj close" in low,
            )
        return None

    title = question.get("title") or post.get("title") or ""
    if not links:
        ticker = re.search(r"\b(?:NASDAQ|NYSE|NYSE American|AMEX)\s*:\s*([A-Z]{1,5}(?:\.[A-Z])?)\b", text)
        if ticker:
            links = [ticker.group(1).replace(".", "-")]
    if len(links) == 1 and re.search(r"clos\w*\s+(stock\s+)?price|stock price.*\bclose", title, re.I):
        end = _parse_date_in_title(title)
        if end:
            return MarketSpec("level", (links[0],), end=end, log_scale=True, use_adjclose=False)
    return None


# ---------------------------------------------------------------- models

def _ewma_std(x: np.ndarray, lam: float = EWMA_LAMBDA) -> float:
    var = float(np.var(x[:60])) if len(x) >= 60 else float(np.var(x))
    for v in x[60:]:
        var = lam * var + (1 - lam) * v * v
    return math.sqrt(var)


def _robust_std(x: np.ndarray) -> float:
    """Std after clipping values beyond WINSOR_SIGMAS robust standard deviations."""
    med = float(np.median(x))
    mad = 1.4826 * float(np.median(np.abs(x - med)))
    if mad <= 0:
        return float(np.std(x))
    return float(np.std(np.clip(x, med - WINSOR_SIGMAS * mad, med + WINSOR_SIGMAS * mad)))


def _vol_scale(daily: np.ndarray) -> tuple[float, float, float]:
    """
    (scale factor, long-run daily std, recent daily std).

    Both estimates clip single extreme days (an earnings jump, oil's negative
    price in April 2020): one such day otherwise dominates the recent estimate
    for weeks, and inflates the long-run one, which then shrinks every window.
    """
    daily = daily[np.isfinite(daily)]
    long_std = _robust_std(daily)
    med = float(np.median(daily))
    cap = WINSOR_SIGMAS * long_std
    recent_std = _ewma_std(np.clip(daily - med, -cap, cap))
    target = math.sqrt(RECENT_VOL_WEIGHT * recent_std**2 + (1 - RECENT_VOL_WEIGHT) * long_std**2)
    return (target / long_std if long_std > 0 else 1.0), long_std, recent_std


def _trim(series: Series, years: int) -> slice:
    cutoff = series.dates[-1] - timedelta(days=365 * years)
    first = next((i for i, d in enumerate(series.dates) if d >= cutoff), 0)
    return slice(first, len(series.dates))


MAX_DATA_AGE_DAYS = 6  # older data means the source stopped updating: no forecast


def _check_fresh(last_date: date, today: date, what: str) -> None:
    if (today - last_date).days > MAX_DATA_AGE_DAYS:
        raise ValueError(f"{what} data is stale (last value {last_date})")


@dataclass
class ModelResult:
    samples: np.ndarray
    weights: np.ndarray | None
    summary: str


def return_diff_model(spec: MarketSpec, today: date) -> ModelResult:
    a_sym, b_sym = spec.symbols
    a, b = yahoo(a_sym), yahoo(b_sym)
    common = sorted(set(a.dates) & set(b.dates))
    ia = {d: i for i, d in enumerate(a.dates)}
    ib = {d: i for i, d in enumerate(b.dates)}
    pa_all = a.adjclose if spec.use_adjclose else a.close
    pb_all = b.adjclose if spec.use_adjclose else b.close
    pa = np.array([pa_all[ia[d]] for d in common])
    pb = np.array([pb_all[ib[d]] for d in common])
    cutoff = common[-1] - timedelta(days=365 * HISTORY_YEARS)
    # Drop days with a non-positive price (oil futures on 2020-04-20).
    keep = np.array([d >= cutoff for d in common]) & (pa > 0) & (pb > 0)
    pa, pb = pa[keep], pb[keep]
    dates = [d for d, k in zip(common, keep) if k]
    _check_fresh(dates[-1], today, f"{a_sym}/{b_sym}")

    period_days = trading_days(spec.start, spec.end)
    observed = 0.0
    if today >= spec.start:
        # Inside the period: part of the outcome is already known.
        before = [d for d in dates if d < spec.start]
        inside = [d for d in dates if spec.start <= d <= min(today, spec.end)]
        if before and inside:
            i0, i1 = dates.index(before[-1]), dates.index(inside[-1])
            observed = 100 * ((pa[i1] / pa[i0] - 1) - (pb[i1] / pb[i0] - 1))
            period_days = [d for d in period_days if d > inside[-1]]
    n = len(period_days)
    if n == 0:
        samples = np.full(2000, observed)
        return ModelResult(samples, None, f"Period over: observed {observed:.2f} pp.")

    daily = 100 * ((pa[1:] / pa[:-1] - 1) - (pb[1:] / pb[:-1] - 1))
    scale, long_std, recent_std = _vol_scale(daily)
    windows = 100 * ((pa[n:] / pa[:-n] - 1) - (pb[n:] / pb[:-n] - 1))
    windows = (windows - np.median(windows)) * scale * SPREAD_INFLATION + observed

    extra = 0.0
    if contains_index_roll(spec.start, spec.end):
        na = INDEX_FUTURES_ROLL_NOISE.get(a_sym, 0.0)
        nb = INDEX_FUTURES_ROLL_NOISE.get(b_sym, 0.0)
        rho = INDEX_FUTURES_ROLL_CORRELATION if na and nb else 0.0
        extra = math.sqrt(max(0.0, na**2 + nb**2 - 2 * rho * na * nb))
    if extra > 0:
        rng = np.random.default_rng(0)
        windows = windows + rng.normal(0, extra, size=len(windows))

    summary = (
        f"{a_sym} minus {b_sym} percent return over {len(trading_days(spec.start, spec.end))} trading days "
        f"({spec.start:%b %d} to {spec.end:%b %d}, {n} still to come). "
        f"Daily std of the return difference: recent {recent_std:.2f} pp, {HISTORY_YEARS}-year {long_std:.2f} pp. "
        f"{len(windows)} historical {n}-day windows, demeaned and rescaled by {scale:.2f}"
        + (f", plus {extra:.2f} pp noise for the quarterly futures roll" if extra else "")
        + (f"; already observed {observed:+.2f} pp" if observed else "")
        + "."
    )
    return ModelResult(windows, None, summary)


def level_model(spec: MarketSpec, today: date) -> ModelResult:
    sym = spec.symbols[0]
    s = load(sym)
    sl = _trim(s, HISTORY_YEARS)
    values = (s.adjclose if spec.use_adjclose else s.close)[sl]
    dates = s.dates[sl]
    if spec.log_scale:
        ok = values > 0
        values, dates = values[ok], [d for d, k in zip(dates, ok) if k]
    last_date, v0 = dates[-1], float(values[-1])
    _check_fresh(last_date, today, sym)
    h = len([d for d in trading_days(last_date + timedelta(days=1), spec.end)])
    if spec.log_scale:
        daily = np.diff(np.log(values))
    else:
        daily = np.diff(values)
    scale, long_std, recent_std = _vol_scale(daily)
    if h == 0:
        changes = np.random.default_rng(0).normal(0, recent_std * 0.3, size=2000)
    else:
        if spec.log_scale:
            changes = np.log(values[h:] / values[:-h])
        else:
            changes = values[h:] - values[:-h]
        changes = (changes - np.median(changes)) * scale * SPREAD_INFLATION
    out = v0 * np.exp(changes) if spec.log_scale else v0 + changes
    if sym == "^TNX":
        out = out + np.random.default_rng(1).normal(0, TNX_PROXY_NOISE, size=len(out))
    unit = "log change" if spec.log_scale else "change"
    years = (dates[-1] - dates[0]).days / 365.25
    summary = (
        f"{sym} last value {v0:.4g} on {last_date}; {h} trading days to {spec.end}. "
        f"Daily {unit} std: recent {recent_std:.4g}, {years:.0f}-year {long_std:.4g}. "
        f"{len(out)} historical {h}-day windows, demeaned and rescaled by {scale:.2f}"
        + (f", plus {TNX_PROXY_NOISE} pp noise for ^TNX vs FRED DGS10" if sym == "^TNX" else "")
        + "."
    )
    return ModelResult(out, None, summary)


def vix_max_model(spec: MarketSpec, today: date) -> ModelResult:
    s = cboe_vix()
    dates, high, close = s.dates, s.high, s.close
    last_date, v0 = dates[-1], float(close[-1])
    _check_fresh(last_date, today, "VIX")
    observed_max = None
    if today >= spec.start:
        inside = [i for i, d in enumerate(dates) if spec.start <= d <= spec.end]
        if inside:
            observed_max = float(np.max(high[inside]))
    future = trading_days(max(spec.start, last_date + timedelta(days=1)), spec.end)
    n = len(future)
    if n == 0:
        value = observed_max if observed_max is not None else v0
        return ModelResult(np.full(2000, value), None, f"Period over: observed max {value:.2f}.")
    k = len(trading_days(last_date + timedelta(days=1), future[0]))  # >= 1
    # Ratio of the max high over the future window to the starting close.
    m = len(close) - (k - 1) - n
    ratios = np.empty(m)
    for t in range(m):
        ratios[t] = np.max(high[t + k: t + k + n]) / close[t]
    start_levels = close[:m]
    # Weight historical days by how close their VIX level was to today's.
    weights = np.exp(-0.5 * ((np.log(start_levels) - math.log(v0)) / 0.12) ** 2)
    weights = weights / weights.sum()
    out = v0 * ratios
    if observed_max is not None:
        out = np.maximum(out, observed_max)
    eff_n = 1.0 / float(np.sum(weights**2))
    summary = (
        f"VIX close {v0:.2f} on {last_date}; max intraday high over {n} trading days starting in {k}. "
        f"{m} historical windows since {dates[0].year}, weighted toward starting levels near {v0:.1f} "
        f"(effective sample {eff_n:.0f})"
        + (f"; already observed max {observed_max:.2f}" if observed_max is not None else "")
        + "."
    )
    return ModelResult(out, weights, summary)


def run_model(spec: MarketSpec, today: date | None = None) -> ModelResult:
    today = today or datetime.now(timezone.utc).date()
    if spec.kind == "return_diff":
        return return_diff_model(spec, today)
    if spec.kind == "level":
        return level_model(spec, today)
    if spec.kind == "vix_max":
        return vix_max_model(spec, today)
    raise ValueError(spec.kind)


# ---------------------------------------------------------------- CDF

def _erf(x: np.ndarray) -> np.ndarray:
    # Abramowitz-Stegun 7.1.26 (max error 1.5e-7), vectorised.
    sign = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return sign * y


def grid_for(question: dict) -> np.ndarray:
    s = question["scaling"]
    lo, hi, zp = float(s["range_min"]), float(s["range_max"]), s.get("zero_point")
    size = int(s.get("inbound_outcome_count") or 200) + 1
    loc = np.linspace(0, 1, size)
    if zp is None:
        return lo + (hi - lo) * loc
    zp = float(zp)
    ratio = (hi - zp) / (lo - zp)
    return lo + (hi - lo) * (ratio**loc - 1) / (ratio - 1)


def bandwidth(result: ModelResult) -> float:
    """Silverman's rule, robust version (a few extreme samples do not oversmooth)."""
    s = result.samples
    w = result.weights if result.weights is not None else np.full(len(s), 1.0 / len(s))
    mean = float(np.sum(w * s))
    std = math.sqrt(float(np.sum(w * (s - mean) ** 2)))
    q = _weighted_quantiles(s, w, (0.25, 0.75))
    spread = min(std, (q[1] - q[0]) / 1.34) if q[1] > q[0] else std
    eff_n = 1.0 / float(np.sum(w**2))
    return max(0.9 * spread * eff_n ** (-0.2), 1e-9)


def _weighted_quantiles(s: np.ndarray, w: np.ndarray, ps) -> list[float]:
    order = np.argsort(s)
    cw = np.cumsum(w[order])
    return [float(s[order][min(np.searchsorted(cw, p), len(s) - 1)]) for p in ps]


def raw_cdf(result: ModelResult, xs: np.ndarray) -> np.ndarray:
    """Kernel-smoothed CDF of the samples at the points xs."""
    s = result.samples
    w = result.weights if result.weights is not None else np.full(len(s), 1.0 / len(s))
    bw = bandwidth(result)
    z = (xs[:, None] - s[None, :]) / (bw * math.sqrt(2))
    return (0.5 * (1 + _erf(z))) @ w


MIN_STEP_MARGIN = 1.02


def standardize_cdf(cdf: np.ndarray, open_lower: bool, open_upper: bool) -> list[float]:
    """
    Make a CDF acceptable to Metaculus. Same rules as forecasting-tools'
    NumericDistribution._standardize_cdf (MIT licence), which follows the
    Metaculus API "CDF generation details": minimum mass outside open bounds,
    minimum step, maximum probability per bin.
    """
    cdf = np.array(cdf, dtype=float)
    scale_lower_to = 0.0 if open_lower else cdf[0]
    scale_upper_to = 1.0 if open_upper else cdf[-1]
    inbound = scale_upper_to - scale_lower_to
    loc = np.linspace(0, 1, len(cdf))
    rescaled = (cdf - scale_lower_to) / inbound
    # The uniform part sets the minimum step Metaculus requires (0.01 spread
    # over the bins); 2% extra so rounding never puts a step just below it.
    u = 0.01 * MIN_STEP_MARGIN
    if open_lower and open_upper:
        cdf = (0.998 - u) * rescaled + u * loc + 0.001
    elif open_lower:
        cdf = (0.999 - u) * rescaled + u * loc + 0.001
    elif open_upper:
        cdf = (0.999 - u) * rescaled + u * loc
    else:
        cdf = (1.0 - u) * rescaled + u * loc

    pmf = np.diff(cdf, prepend=0, append=1)
    cap = 0.2 * (200 / (len(cdf) - 1)) * 0.95

    def cap_pmf(scale: float) -> np.ndarray:
        return np.concatenate([pmf[:1], np.minimum(cap, scale * pmf[1:-1]), pmf[-1:]])

    lo = hi = 1.0
    for _ in range(100):
        if cap_pmf(hi).sum() >= 1.0:
            break
        hi *= 1.2
    else:
        raise ValueError("Could not standardize CDF")
    scale = hi
    for _ in range(100):
        scale = 0.5 * (lo + hi)
        s = cap_pmf(scale).sum()
        if s < 1.0:
            lo = scale
        else:
            hi = scale
        if s == 1.0 or (hi - lo) < 2e-5:
            break
    pmf = cap_pmf(scale)
    pmf[1:-1] *= (cdf[-1] - cdf[0]) / pmf[1:-1].sum()
    out = np.round(np.cumsum(pmf)[:-1], 10)
    min_step = 0.01 / (len(out) - 1)
    if not (np.all(np.diff(out) >= min_step) and 0 <= out[0] and out[-1] <= 1):
        raise ValueError("Standardized CDF is not valid")
    return out.tolist()


def metaculus_cdf(result: ModelResult, question: dict) -> list[float]:
    xs = grid_for(question)
    cdf = raw_cdf(result, xs)
    return standardize_cdf(
        cdf, bool(question.get("open_lower_bound")), bool(question.get("open_upper_bound"))
    )


def percentiles(result: ModelResult, ps=(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)) -> dict[float, float]:
    s = result.samples
    w = result.weights if result.weights is not None else np.full(len(s), 1.0 / len(s))
    return dict(zip(ps, _weighted_quantiles(s, w, ps)))


def _check_in_range(result: ModelResult, question: dict) -> None:
    """
    Guard against a misread question (wrong asset, wrong units): the model's
    median must fall near the range the question's authors chose.
    """
    s = question["scaling"]
    lo, hi = float(s["range_min"]), float(s["range_max"])
    median = percentiles(result, (0.5,))[0.5]
    margin = 0.5 * (hi - lo)
    if not (lo - margin <= median <= hi + margin):
        raise ValueError(f"model median {median:.4g} far outside the question range [{lo}, {hi}]")


def forecast(post: dict, question: dict, today: date | None = None) -> tuple[list[float], str] | None:
    """(Metaculus CDF, explanation) for a supported market question, else None."""
    spec = parse_spec(post, question)
    if spec is None:
        return None
    try:
        result = run_model(spec, today)
        _check_in_range(result, question)
        cdf = metaculus_cdf(result, question)
    except Exception as e:
        logger.warning(f"Market model not used on question {question.get('id')}: {e}")
        return None
    pct = percentiles(result)
    explanation = (
        "Statistical market model (no LLM): "
        + result.summary
        + " Percentiles: "
        + ", ".join(f"{int(p * 100)}%: {v:.3f}" for p, v in pct.items())
        + "."
        + (" " + " ".join(spec.notes) if spec.notes else "")
    )
    return cdf, explanation
