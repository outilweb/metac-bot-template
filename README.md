# ScrollLibarian-bot: a zero-cost Metaculus forecasting bot

This repository is the full source code of **ScrollLibarian-bot**, an automated forecasting bot that takes part in the [Metaculus FutureEval](https://www.metaculus.com/futureeval/) AI forecasting tournaments.

It is a fork of the official [Metaculus bot template](https://github.com/Metaculus/metac-bot-template). The main change is that it runs at **zero cost**, using only:
- a free OpenRouter model;
- free Google News headlines, and the public pages each question resolves on;
- free daily market data (Yahoo Finance, Cboe) for market questions;
- free GitHub Actions minutes (or the owner's Mac, see section 3).

Everything the bot does is in this repository. There are no hidden prompts, private services or manual steps.

---

## 1. How the bot works

Every run has two steps. **No human reviews, edits or reruns any forecast.**

1. **Market questions, with a statistical model (`quick_run.py`, `market_model.py`).** Questions about prices, yields and volatility over days or weeks (Market Pulse, and FutureEval questions on a stock's closing price) are forecast without an LLM. Over such horizons markets are close to a random walk, so the best forecast is a well-calibrated spread around today's value, which an LLM guesses badly. The model:
   - recognises the question from its own resolution criteria (Yahoo Finance or FRED links, period in the label), so new quarters with other assets need no code change;
   - takes every historical window of the same length over the last 8 years (free daily data from Yahoo Finance and the Cboe VIX history), removes the drift and rescales it to today's volatility (blend of recent and long-run volatility, with single extreme days clipped);
   - for the VIX maximum, weights past periods by how close the VIX then was to today's level;
   - adds the known extra noise of the source (quarterly futures roll, Yahoo ^TNX vs FRED DGS10);
   - publishes the distribution with a private comment giving the method and numbers, and refreshes it when the last forecast is more than 12 hours old, since new market data moves it.

   `backtest_market_model.py` checks the calibration on two years of past data (coverage of the 50% and 80% intervals, log score against a normal distribution). If the model cannot be used on a question (missing data, question misread, result far from the question's range), the question goes to the LLM pipeline instead.

   This step costs about one second of CPU. It also checks whether any other question is new and fits today's free LLM budget; only then is step 2 started.

2. **All other questions, with the LLM pipeline (`main.py`)** below.

```
Metaculus question
   │
   ▼
1. News research (news_research.py)
   - 1 LLM call: the model writes 3 short news search queries
   - each query is sent to the public Google News RSS search feed
   - headlines are de-duplicated and sorted newest first (max 25)
   - the pages linked in the resolution criteria, fine print and background
     (up to 3) are downloaded, and their most relevant lines (question words,
     numbers) are added, so the model sees the latest value of the source the
     question resolves on (no LLM call)
   │
   ▼
2. Forecasting (main.py, prompts from the Metaculus template)
   - 3 independent LLM calls, each sees the question, its resolution
     criteria, fine print, background and the news headlines
   - each call reasons step by step and ends with a fixed answer format
     ("Probability: ZZ%", "Option: P%", or "Percentile 10..90: value")
   - each prompt also asks the model to state the exact resolution rule
     (source, date, threshold, units, edge cases) before answering
   │
   ▼
3. Reading the answer (fast_parse.py)
   - the final answer is read with plain pattern matching (no LLM call)
   - if the text cannot be read reliably (e.g. "4.5 million" needs a unit
     conversion), the template's LLM parser is used as a fallback
   │
   ▼
4. Combining (forecasting-tools library)
   - the 3 forecasts are aggregated by the library: median for binary
     and numeric questions, averaged probabilities for multiple choice
   - binary probabilities are clipped to [3%, 97%], and every multiple-choice
     option keeps at least 2%: on a log score, one confident miss costs more
     than many confident hits gain
   │
   ▼
5. Publishing
   - the forecast is posted with a private comment (the library default,
     visible to Metaculus) containing the news headlines used and the
     full reasoning of each of the 3 forecasts
```

### Models

| Purpose | Model |
|---|---|
| Everything (queries, forecasts, fallback parser) | `nvidia/nemotron-3-ultra-550b-a55b:free` on OpenRouter |

You can change the model in one place: `FREE_MODEL` in `main.py`. If paid credits become available (for example Metaculus-granted OpenRouter credits), `FREE_MODEL` can point to a stronger model with no other change.

### Prompts

The forecasting prompts are the Metaculus template prompts, with one added step (the exact resolution rule, see above). In short, they ask the model to:
- reason about the time left, the status quo, and both a Yes and a No scenario;
- put extra weight on the status quo;
- check the exact resolution rule and start from the latest value of the source;
- set wide 10/90 intervals on numeric questions.

They are in `main.py`, in the `_run_forecast_on_*` methods.

---

## 2. Staying within the free budget

An OpenRouter free-tier key allows **50 free-model requests per day**. The bot is built around that limit:

- **About 4 LLM calls per question:** 1 for the news queries and 3 for the forecasts. The template used about 11.
  - the research summary step is disabled, because it was not used for forecasting;
  - answers are read by `fast_parse.py` instead of an extra LLM call.
- **Daily budget guard (`budget.py`):**
  - before every run, the bot asks OpenRouter how many free requests are left today;
  - it then takes only as many new questions as fit, counting 5 calls per question and keeping 2 in reserve;
  - questions that close within 6 hours go first (FutureEval questions can only be forecast for 3 hours);
  - long-horizon questions (closing in months) only use the requests not needed by the FutureEval 3-hour slots still to come before the daily reset at 00:00 UTC, so they mostly run in the evening;
  - the others wait for a later run;
  - so the bot never runs out of requests in the middle of a question.
- If the key is not on the free tier, the guard does not limit anything.

---

## 3. Which tournaments it enters

The schedules are set in `.github/workflows/`:

| Workflow | What it does | Schedule |
|---|---|---|
| `run_bot_on_tournament.yaml` | Forecasts new questions of **every ongoing Metaculus tournament with a prize pool where bots can win prizes**, found automatically at each run (`tournaments.py`: API fields `prize_pool` and `bot_leaderboard_status` = `bots_only` or `include`). On 2026-11-27: Fall 2026 FutureEval, Market Pulse 26Q4, Animal Futures. New seasons and quarters are picked up without code changes | 8 times a day, at 00:10, 03:10, ... 21:10 UTC (see below) |
| `test_bot.yaml` | Forecasts the [bot-testing-area](https://www.metaculus.com/tournament/bot-testing-area/) | manual only |
| `run_bot_on_metaculus_cup.yaml` | Metaculus Cup (practice, no bot prize) | manual only (schedule disabled to save the daily budget) |
| `review_bot.yaml` | Scores resolved forecasts, read-only | manual, or weekly if enabled |

**When the tournament workflow runs.** FutureEval opens its questions at 3-hour slots (00:00, 03:00, ... 21:00 UTC), and each can only be forecast for 3 hours. So the workflow runs once per slot, 10 minutes after it opens: 8 runs a day. Long-horizon questions use the requests left over. GitHub may delay or skip scheduled runs when it is busy; a skipped run can mean a missed FutureEval question.

**Running on a Mac instead.** On 2026-11-30 GitHub disabled Actions on this repository, after an earlier version of the workflow started its own next run every 20 minutes (removed since). While Actions is disabled, the bot runs on the owner's Mac:
- `run_local.sh` runs the bot once: it pulls the latest code, runs `quick_run.py` (market questions, about 1 s of CPU), then `main.py` only if a new question fits today's LLM budget;
- a launchd agent starts it 8 times a day, 10 minutes after each FutureEval slot (local time 01:10, 04:10, ... 22:10 in Paris, winter time);
- it runs at the lowest priority (`Nice` 20, background process), skips the run when less than 15% of memory is free, and logs the CPU time and peak memory of each run;
- if the Mac is asleep at a scheduled time, launchd runs it once on wake. FutureEval questions that open and close while the Mac sleeps are missed.

**MiniBench** is off by default (`INCLUDE_MINIBENCH = False` in `bot_config.py`). It will be switched on once the bot is considered ready.

The LLM pipeline only forecasts questions the bot has **not** forecast yet. Market-model forecasts are refreshed automatically by the code (see section 1). Forecasts are never rerun or edited by hand.

---

## 4. Rules compliance

- **No human in the loop.** All forecasts are produced and posted automatically by the code in this repository, run by GitHub Actions or by a scheduled job on the owner's Mac.
- **One bot.** ScrollLibarian-bot is the only bot of its owner.
- **Testing** is done only:
  - in dry-run mode, which publishes nothing;
  - or in the bot-testing-area.
- **Reasoning is published** with every forecast, as a private comment.
- **Open source.** This repository is public, and its history shows every change.

---

## 5. Running it yourself

You need Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/outilweb/metac-bot-template.git
cd metac-bot-template
uv sync
cp .env.template .env   # then put your METACULUS_TOKEN and OPENROUTER_API_KEY in .env
```

| Command | What it does | Publishes? |
|---|---|---|
| `uv run python dry_run.py` | Forecasts 2 bot-testing-area questions of different types | **No** |
| `uv run python quick_run.py --dry-run` | Computes the market-model forecasts of the open tournament questions and prints them | **No** |
| `uv run python backtest_market_model.py` | Checks the market model's calibration on past data | **No** |
| `uv run python main.py --mode test_questions --dry-run --max-questions 1` | Same pipeline as production, on 1 test question | **No** |
| `uv run python main.py --mode test_questions` | Forecasts the bot-testing-area | Yes (test area only) |
| `uv run python main.py` | Production: current tournament, new questions only | Yes |

`.env` is listed in `.gitignore`, so keys are never committed. In GitHub Actions, the keys are stored as repository secrets: `METACULUS_TOKEN` and `OPENROUTER_API_KEY`.

Optional free keys, used automatically when present in `.env` (or as repository secrets):
- `ASKNEWS_API_KEY` (or `ASKNEWS_CLIENT_ID` + `ASKNEWS_SECRET`): AskNews is free for registered Metaculus bot makers. When set, AskNews article summaries replace the Google News headlines, and the LLM call that writes search queries is no longer needed. If AskNews fails, the bot falls back to Google News.
- a free `FRED_API_KEY` ([FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html)) lets the market model read FRED series directly (for example the high-yield spread BAMLH0A0HYM2, and DGS10 instead of the Yahoo ^TNX proxy). Without it, those questions go to the LLM, except DGS10.

---

## 6. Files

| File | Role |
|---|---|
| `quick_run.py` | First step of each run: market-model forecasts, and whether the LLM bot is needed |
| `market_model.py` | Statistical model for market questions (no LLM) |
| `backtest_market_model.py` | Calibration check of the market model on past data |
| `bot_config.py` | Settings shared by `quick_run.py` and `main.py` (MiniBench on/off) |
| `main.py` | The LLM bot: prompts, pipeline, free-model configuration, run modes |
| `news_research.py` | Free research: Google News headlines (or AskNews if its free key is set), and excerpts of the pages the question resolves on |
| `fast_parse.py` | Reads the model's final answer without an extra LLM call |
| `budget.py` | Daily OpenRouter free-tier budget guard |
| `run_local.sh` | Runs the bot once on a Mac (started by launchd), at low priority |
| `tournaments.py` | Finds every ongoing prize tournament open to bots, at each run |
| `dry_run.py` | Test script that never publishes |
| `bot_helpers.py` | Environment checks and console banners (from the template) |
| `main_with_no_framework.py`, `integrations/` | Unchanged template files, not used by this bot |

---

## 7. Credits

Built on the [Metaculus bot template](https://github.com/Metaculus/metac-bot-template) and the [forecasting-tools](https://github.com/Metaculus/forecasting-tools) library. The template's original README is available in that repository.

---

## Résumé en français

Ce dépôt contient tout le code du bot **ScrollLibarian-bot**, qui participe aux tournois de prévision pour IA de Metaculus.

**Ce qu'il fait :**
- **questions de marché** (prix, taux, VIX) : un modèle statistique, sans IA, calcule la prévision à partir des données de marché gratuites et la met à jour toutes les 12 heures ;
- **autres questions** :
  1. il cherche les titres d'actualité récents sur Google News, et lit les pages sources citées par la question ;
  2. il demande 3 prévisions indépendantes à une IA gratuite ;
  3. il combine ces 3 prévisions ;
  4. il publie le résultat, avec son raisonnement.

**Les règles qu'il respecte :**
- personne n'intervient à la main ;
- rien n'est payant ;
- un garde-fou empêche de dépasser le quota de 50 appels gratuits par jour.
