"""
Light first step of every run: about 1 second of CPU (httpx and numpy only,
no LLM, no forecasting-tools import).

1. Finds the prize tournaments open to bots (tournaments.py).
2. Lists their open questions.
3. Market questions (prices, yields, VIX: see market_model.py) are forecast
   here with the statistical model and published, with a private comment
   giving the method and numbers. These forecasts are refreshed when the
   last one is older than REFRESH_HOURS, because new market data moves them.
4. Tells the caller whether the LLM bot (main.py) has work to do:
     exit code 0  -> nothing for the LLM: main.py is not started;
     exit code 10 -> new non-market questions fit today's free LLM budget.
   Any other exit code (a crash) -> the caller runs main.py anyway.

Usage:
  python quick_run.py            # forecast market questions, then exit 0/10
  python quick_run.py --dry-run  # compute and print, publish nothing
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx

import bot_config
import budget
import market_model
from tournaments import discover_bot_prize_tournaments

logger = logging.getLogger("quick_run")

API = "https://www.metaculus.com/api"
PAGE_SIZE = 100
REFRESH_HOURS = 12  # market forecasts older than this are recomputed
EXIT_NOTHING_FOR_LLM = 0
EXIT_RUN_LLM_BOT = 10
REPO_URL = "https://github.com/outilweb/metac-bot-template"


def load_env() -> None:
    """Read .env next to this file (GitHub Actions sets the variables directly)."""
    path = Path(__file__).with_name(".env")
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


class Metaculus:
    def __init__(self, token: str):
        self.client = httpx.Client(
            headers={"Authorization": f"Token {token}"}, timeout=60, follow_redirects=True
        )

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        for attempt in range(4):
            resp = self.client.request(method, f"{API}{path}", **kwargs)
            if resp.status_code != 429:
                resp.raise_for_status()
                return resp
            wait = min(60, int(resp.headers.get("Retry-After", "0") or 0) or 10 * (attempt + 1))
            logger.info(f"Metaculus rate limit, waiting {wait}s")
            time.sleep(wait)
        resp.raise_for_status()
        return resp

    def open_posts(self, tournament_id: int) -> list[dict]:
        posts, offset = [], 0
        while True:
            batch = self._request(
                "GET", "/posts/",
                params={"tournaments": tournament_id, "statuses": "open", "with_cp": "true",
                        "limit": PAGE_SIZE, "offset": offset},
            ).json().get("results", [])
            posts.extend(batch)
            if len(batch) < PAGE_SIZE:
                return posts
            offset += PAGE_SIZE

    def post_forecast(self, question_id: int, cdf: list[float]) -> None:
        self._request(
            "POST", "/questions/forecast/",
            json=[{"question": question_id, "source": "api", "continuous_cdf": cdf,
                   "probability_yes": None, "probability_yes_per_category": None}],
        )

    def post_private_comment(self, post_id: int, text: str) -> None:
        self._request(
            "POST", "/comments/create/",
            json={"on_post": post_id, "text": text, "is_private": True, "included_forecast": True},
        )


def open_questions(post: dict) -> list[dict]:
    if post.get("question"):
        qs = [post["question"]]
    elif post.get("group_of_questions"):
        qs = post["group_of_questions"].get("questions") or []
    elif post.get("conditional"):
        c = post["conditional"]
        qs = [q for q in (c.get("question_yes"), c.get("question_no")) if q]
    else:
        qs = []
    return [q for q in qs if q.get("status") == "open"]


def my_last_forecast_time(question: dict, now: datetime) -> datetime | None:
    """Start time of this account's current forecast, or None if there is none."""
    latest = (question.get("my_forecasts") or {}).get("latest")
    if not latest or not latest.get("start_time"):
        return None
    end = latest.get("end_time")
    if end is not None and _ts(end) <= now:  # withdrawn / expired
        return None
    return _ts(latest["start_time"])


def _ts(value) -> datetime:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def comment_text(explanation: str) -> str:
    return (
        "Forecast made automatically by ScrollLibarian-bot's statistical market model "
        f"(market_model.py in {REPO_URL}), without an LLM.\n\n" + explanation
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="publish nothing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request is too much
    load_env()
    token = os.getenv("METACULUS_TOKEN")
    if not token:
        logger.error("METACULUS_TOKEN is missing")
        return EXIT_RUN_LLM_BOT  # let main.py report the configuration problem

    tournament_ids = discover_bot_prize_tournaments(include_minibench=bot_config.INCLUDE_MINIBENCH)
    if not tournament_ids:
        logger.warning("No tournament list: leaving everything to main.py")
        return EXIT_RUN_LLM_BOT

    api = Metaculus(token)
    now = datetime.now(timezone.utc)
    seen: set[int] = set()
    llm_todo = []
    published = refreshed = unchanged = 0
    for tid in tournament_ids:
        try:
            posts = api.open_posts(tid)
        except Exception as e:
            logger.warning(f"Could not list tournament {tid}: {e}")
            continue
        for post in posts:
            for q in open_questions(post):
                if q["id"] in seen:
                    continue
                seen.add(q["id"])
                last = my_last_forecast_time(q, now)
                spec = market_model.parse_spec(post, q) if not post.get("conditional") else None
                if spec is None:
                    if last is None:
                        close = q.get("scheduled_close_time")
                        llm_todo.append(SimpleNamespace(close_time=_ts(close) if close else None, id=q["id"]))
                    continue
                if last is not None and (now - last).total_seconds() < REFRESH_HOURS * 3600:
                    unchanged += 1
                    continue
                result = market_model.forecast(post, q)
                if result is None:  # model could not be used: the LLM bot takes it
                    if last is None:
                        close = q.get("scheduled_close_time")
                        llm_todo.append(SimpleNamespace(close_time=_ts(close) if close else None, id=q["id"]))
                    continue
                cdf, explanation = result
                name = f"post {post['id']} question {q['id']} ({q.get('label') or post.get('title', '')[:60]})"
                if args.dry_run:
                    logger.info(f"[dry run] would publish {name}: {explanation}")
                    continue
                try:
                    api.post_forecast(q["id"], cdf)
                    api.post_private_comment(post["id"], comment_text(explanation))
                except Exception as e:
                    logger.warning(f"Could not publish {name}: {e}")
                    continue
                if last is None:
                    published += 1
                else:
                    refreshed += 1
                logger.info(f"Published market forecast for {name}")
                time.sleep(2)  # stay well under the API rate limit

    logger.info(
        f"Market model: {published} new, {refreshed} refreshed, {unchanged} recent enough. "
        f"{len(llm_todo)} other open question(s) not forecast yet."
    )
    if not llm_todo:
        return EXIT_NOTHING_FOR_LLM
    far = datetime.max.replace(tzinfo=timezone.utc)
    llm_todo.sort(key=lambda q: q.close_time or far)
    fits = budget.pick_within_budget(llm_todo, budget.free_requests_remaining(), reserve_for_short_questions=True)
    if fits:
        logger.info(f"{len(fits)} question(s) fit today's LLM budget: starting the LLM bot.")
        return EXIT_RUN_LLM_BOT
    logger.info("None fits today's LLM budget yet: the LLM bot is not started.")
    return EXIT_NOTHING_FOR_LLM


if __name__ == "__main__":
    sys.exit(main())
