"""
Check that market_model.py is well calibrated, on past data (no LLM, no
Metaculus calls, nothing published).

For many past dates it rebuilds the forecast the bot would have made then,
using only data available at that time, and compares it with what happened:
  - coverage: share of outcomes inside the 10-90% and 25-75% intervals
    (should be close to 80% and 50%);
  - PIT spread: a well-calibrated forecast gives a uniform PIT (std 0.289);
  - log score of the model vs. a plain normal distribution with the same
    long-run volatility (higher is better).

Usage:  uv run python backtest_market_model.py
        (with FRED_API_KEY in the environment, the FRED series are checked too)
"""
from __future__ import annotations

import math
import os
from datetime import date, timedelta

import numpy as np

import market_model as mm


def truncated(series: mm.Series, until: date) -> mm.Series:
    k = sum(1 for d in series.dates if d <= until)
    return mm.Series(
        dates=series.dates[:k],
        close=series.close[:k],
        high=None if series.high is None else series.high[:k],
        adjclose=None if series.adjclose is None else series.adjclose[:k],
        source=series.source,
    )


def density_at(result: mm.ModelResult, x: float) -> float:
    s = result.samples
    w = result.weights if result.weights is not None else np.full(len(s), 1.0 / len(s))
    bw = mm.bandwidth(result)
    return float(np.sum(w * np.exp(-0.5 * ((x - s) / bw) ** 2)) / (bw * math.sqrt(2 * math.pi)))


def pit_of(result: mm.ModelResult, x: float) -> float:
    return float(mm.raw_cdf(result, np.array([x]))[0])


def evaluate(name, make_spec, outcome_of, full: dict[str, mm.Series], origins: list[date]):
    pits, log_model, log_normal = [], [], []
    for origin in origins:
        spec = make_spec(origin)
        try:
            truth = outcome_of(spec)
        except (ValueError, IndexError):
            continue
        if truth is None:
            continue
        mm._cache.clear()
        for key, s in full.items():
            mm._cache[key] = truncated(s, origin)
        try:
            res = mm.run_model(spec, today=origin)
        except Exception as e:
            print("  skip", origin, e)
            continue
        pits.append(pit_of(res, truth))
        log_model.append(math.log(max(density_at(res, truth), 1e-12)))
        mu = float(np.mean(res.samples))
        # benchmark: normal with the unscaled spread of the same samples' long-run std
        sd = float(np.std(res.samples))
        log_normal.append(-0.5 * ((truth - mu) / sd) ** 2 - math.log(sd * math.sqrt(2 * math.pi)))
    pits = np.array(pits)
    if len(pits) == 0:
        print(f"{name}: no data")
        return
    cov80 = np.mean((pits > 0.1) & (pits < 0.9))
    cov50 = np.mean((pits > 0.25) & (pits < 0.75))
    print(
        f"{name}: n={len(pits)}  80%-interval coverage={cov80:.2f}  50%-interval coverage={cov50:.2f}  "
        f"PIT std={pits.std():.3f} (ideal 0.289)  mean log score model={np.mean(log_model):.3f} "
        f"vs normal={np.mean(log_normal):.3f}"
    )


def fridays(start: date, end: date) -> list[date]:
    d = start + timedelta(days=(4 - start.weekday()) % 7)
    out = []
    while d <= end:
        out.append(d)
        d += timedelta(days=7)
    return out


def main():
    end = date.today() - timedelta(days=21)
    origins = fridays(end - timedelta(days=365 * 2), end)  # weekly, last 2 years

    # Return difference, as in Market Pulse: forecast made on a Friday for the
    # two-week period starting 10 days later (Monday after next).
    pairs = [("GC=F", "ES=F", False), ("NQ=F", "ES=F", False), ("CL=F", "ES=F", False),
             ("NVDA", "MSFT", True), ("NVDA", "AAPL", True)]
    for a, b, adj in pairs:
        full = {f"yahoo:{a}:10": mm.yahoo(a), f"yahoo:{b}:10": mm.yahoo(b)}
        sa, sb = full[f"yahoo:{a}:10"], full[f"yahoo:{b}:10"]

        def make_spec(origin, a=a, b=b, adj=adj):
            start = origin + timedelta(days=10)
            return mm.MarketSpec("return_diff", (a, b), end=start + timedelta(days=11), start=start, use_adjclose=adj)

        def outcome(spec, sa=sa, sb=sb):
            def px(s, d, before):
                idx = [i for i, x in enumerate(s.dates) if (x < d if before else x <= d)]
                arr = s.adjclose if spec.use_adjclose else s.close
                return arr[idx[-1]], s.dates[idx[-1]]
            a0, da0 = px(sa, spec.start, True)
            a1, da1 = px(sa, spec.end, False)
            b0, _ = px(sb, spec.start, True)
            b1, _ = px(sb, spec.end, False)
            if da1 < spec.start:
                return None
            return 100 * ((a1 / a0 - 1) - (b1 / b0 - 1))

        evaluate(f"{a} - {b} two-week return", make_spec, outcome, full, origins)

    # 10-year yield level at the end of a two-week period starting 10 days later.
    tnx = mm.yahoo("^TNX")
    full = {"yahoo:^TNX:10": tnx}

    def make_level(origin):
        return mm.MarketSpec("level", ("^TNX",), end=origin + timedelta(days=21))

    def level_outcome(spec):
        idx = [i for i, d in enumerate(tnx.dates) if d <= spec.end]
        return float(tnx.close[idx[-1]])

    evaluate("10Y yield (^TNX) level in 3 weeks", make_level, level_outcome, full, origins)

    # VIX max intraday over a two-week period starting 10 days later.
    vix = mm.cboe_vix()
    full = {"cboe:vix": vix}

    def make_vix(origin):
        start = origin + timedelta(days=10)
        return mm.MarketSpec("vix_max", ("^VIX",), end=start + timedelta(days=11), start=start)

    def vix_outcome(spec):
        idx = [i for i, d in enumerate(vix.dates) if spec.start <= d <= spec.end]
        return float(np.max(vix.high[idx])) if idx else None

    evaluate("VIX two-week max", make_vix, vix_outcome, full, origins)

    # High-yield spread (FRED BAMLH0A0HYM2) at the end of a two-week period,
    # as in Market Pulse. Needs FRED_API_KEY; FRED only shares 3 years of it.
    if os.getenv("FRED_API_KEY"):
        hy = mm.fred("BAMLH0A0HYM2")
        full = {"fred:BAMLH0A0HYM2": hy}
        hy_origins = [o for o in origins if o >= hy.dates[0] + timedelta(days=365)]

        def make_hy(origin):
            return mm.MarketSpec("level", ("FRED:BAMLH0A0HYM2",), end=origin + timedelta(days=21), log_scale=True)

        def hy_outcome(spec):
            idx = [i for i, d in enumerate(hy.dates) if d <= spec.end]
            return float(hy.close[idx[-1]])

        evaluate("High-yield spread level in 3 weeks", make_hy, hy_outcome, full, hy_origins)

    # Stock closing price on a date 1 or 4 weeks later (FutureEval style).
    for sym in ("MRNA", "TSLA", "JPM", "KO", "XOM"):
        series = mm.yahoo(sym)
        full = {f"yahoo:{sym}:10": series}
        for days in (7, 28):

            def make_px(origin, sym=sym, days=days):
                return mm.MarketSpec("level", (sym,), end=origin + timedelta(days=days), log_scale=True)

            def px_outcome(spec, series=series):
                idx = [i for i, d in enumerate(series.dates) if d <= spec.end]
                return float(series.close[idx[-1]])

            evaluate(f"{sym} close in {days} days", make_px, px_outcome, full, origins)

if __name__ == "__main__":
    main()
