"""
Free news research for the bot: no API key, no account, no cost.

How it works, for each question:
  1. One LLM call turns the question into a few short news search queries.
  2. Each query is sent to the public Google News RSS search feed.
  3. Headlines are de-duplicated, sorted newest first and returned as plain
     text, which the forecasting prompt then reads as "research".

Only one LLM call is spent per question, which matters on the OpenRouter
free tier (50 free-model requests per day).

The pages named in the question's resolution criteria (for example the data
table the question resolves on) are also downloaded, and their most relevant
lines are added to the research, with no LLM call: many questions are about
a number that the source already shows today.

If anything fails (network error, feed blocked, bad LLM output), the
function falls back gracefully and never crashes the bot: worst case it
returns an explanation that no news could be found.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser

import httpx
from forecasting_tools import GeneralLlm, MetaculusQuestion

logger = logging.getLogger(__name__)

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
MAX_QUERIES = 3
MAX_HEADLINES = 25
USER_AGENT = "Mozilla/5.0 (compatible; metaculus-forecasting-bot)"
MAX_SOURCE_PAGES = 3
MAX_SOURCE_CHARS = 2500  # per page
MAX_SOURCE_BYTES = 3_000_000
URL_RE = re.compile(r"https?://[^\s\)\]>\"'<]+")
SKIP_URL_RE = re.compile(r"metaculus\.com|\.(png|jpe?g|gif|svg|pdf|zip|xlsx?|docx?|mp4)(\?|$)", re.I)


def _query_prompt(question: MetaculusQuestion) -> str:
    today = datetime.now().strftime("%Y-%m-%d")
    return (
        "You help a forecaster find recent news about a question.\n"
        f"Today is {today}.\n\n"
        f"Question: {question.question_text}\n\n"
        f"Resolution criteria: {question.resolution_criteria}\n\n"
        f"Write {MAX_QUERIES} short news search queries (2 to 6 words each, in English) "
        "that would surface the most recent and relevant news for this question. "
        "Make them different from each other (main topic, key actor, key number or event).\n"
        'Answer with a JSON list of strings only, for example: ["query one", "query two", "query three"]'
    )


def _parse_queries(text: str, fallback: str) -> list[str]:
    match = re.search(r"\[.*?\]", text or "", re.DOTALL)
    if match:
        try:
            items = json.loads(match.group(0))
            queries = [str(q).strip() for q in items if str(q).strip()]
            if queries:
                return queries[:MAX_QUERIES]
        except json.JSONDecodeError:
            pass
    # Fallback: the question title itself, without punctuation.
    return [re.sub(r"[^\w\s-]", " ", fallback)[:120]]


def _parse_rss(xml_text: str) -> list[dict]:
    items = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return items
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        source = (item.findtext("source") or "").strip()
        pub = item.findtext("pubDate") or ""
        try:
            date = parsedate_to_datetime(pub)
        except (TypeError, ValueError):
            date = None
        if title:
            # Google News titles end with " - Source"; keep the source separately.
            if source and title.endswith(f" - {source}"):
                title = title[: -len(f" - {source}")]
            items.append({"title": title, "source": source, "date": date})
    return items


async def _search(client: httpx.AsyncClient, query: str) -> list[dict]:
    url = GOOGLE_NEWS_RSS.format(q=urllib.parse.quote_plus(query))
    try:
        resp = await client.get(url)
        resp.raise_for_status()
        return _parse_rss(resp.text)
    except Exception as e:  # network errors must never break a forecast
        logger.warning(f"News search failed for '{query}': {e}")
        return []


class _TextExtractor(HTMLParser):
    """Visible text of an HTML page, one line per block element."""

    SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "form", "button", "select"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table",
             "section", "article", "dt", "dd", "caption", "pre", "blockquote"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip_depth += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip_depth:
            self.skip_depth -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)

    def lines(self) -> list[str]:
        text = "".join(self.parts)
        out = []
        for line in text.split("\n"):
            line = re.sub(r"\s+", " ", line).strip(" |")
            if len(line) >= 3:
                out.append(line)
        return out


def source_urls(question: MetaculusQuestion) -> list[str]:
    """Links in the resolution criteria, fine print and background, in that order."""
    urls: list[str] = []
    for text in (question.resolution_criteria, question.fine_print, question.background_info):
        for url in URL_RE.findall(text or ""):
            url = url.rstrip(".,;:")
            if not SKIP_URL_RE.search(url) and url not in urls:
                urls.append(url)
    return urls[:MAX_SOURCE_PAGES]


def _keywords(question: MetaculusQuestion) -> set[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", question.question_text or "")
    stop = {"what", "will", "when", "which", "with", "from", "that", "this", "than", "there",
            "their", "have", "been", "before", "after", "during", "between", "according", "least", "more"}
    return {w.lower() for w in words if w.lower() not in stop}


def _excerpt(lines: list[str], keywords: set[str]) -> str:
    """The most relevant lines (question words, numbers), kept in page order."""
    def score(line: str) -> int:
        low = line.lower()
        return 2 * sum(1 for k in keywords if k in low) + (1 if re.search(r"\d", line) else 0)

    ranked = sorted(range(len(lines)), key=lambda i: (-score(lines[i]), i))
    chosen, used = [], 0
    for i in ranked:
        line = lines[i][:400]
        if score(lines[i]) == 0 or used + len(line) > MAX_SOURCE_CHARS:
            continue
        chosen.append(i)
        used += len(line) + 1
    if not chosen:  # nothing matched: the start of the page
        return "\n".join(lines)[:MAX_SOURCE_CHARS]
    return "\n".join(lines[i][:400] for i in sorted(chosen))


async def _fetch_source(client: httpx.AsyncClient, url: str, keywords: set[str]) -> str | None:
    try:
        async with client.stream("GET", url) as resp:
            if resp.status_code != 200:
                return None
            ctype = resp.headers.get("content-type", "").lower()
            body = b""
            async for chunk in resp.aiter_bytes():
                body += chunk
                if len(body) > MAX_SOURCE_BYTES:
                    break
        text = body.decode(resp.encoding or "utf-8", errors="replace")
    except Exception as e:
        logger.info(f"Source page not fetched ({url}): {e}")
        return None
    if "html" in ctype or text.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
        parser = _TextExtractor()
        try:
            parser.feed(text)
        except Exception:
            return None
        lines = parser.lines()
    elif "csv" in ctype or "text/plain" in ctype:
        rows = text.strip().splitlines()
        lines = rows[:1] + rows[-40:]  # header and the latest rows
        return "\n".join(lines)[:MAX_SOURCE_CHARS]
    elif "json" in ctype:
        return text[:MAX_SOURCE_CHARS]
    else:
        return None
    excerpt = _excerpt(lines, keywords)
    return excerpt if len(excerpt) > 40 else None


async def gather_sources(question: MetaculusQuestion) -> str:
    """Excerpts of the pages named in the question, or "" if none could be read."""
    urls = source_urls(question)
    if not urls:
        return ""
    keywords = _keywords(question)
    async with httpx.AsyncClient(
        timeout=20, headers={"User-Agent": USER_AGENT}, follow_redirects=True
    ) as client:
        pages = await asyncio.gather(*(_fetch_source(client, u, keywords) for u in urls))
    blocks = [f"### {u}\n{p}" for u, p in zip(urls, pages) if p]
    if not blocks:
        return ""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return (
        f"Pages named in the question, downloaded today ({today}). Most relevant lines only "
        "(raw page text, may be partial or out of date; check dates):\n\n" + "\n\n".join(blocks)
    )


# ---------------------------------------------------------------- AskNews
# AskNews is free for registered Metaculus bot makers (1,000 calls a month).
# When its key is in the environment it replaces the Google News headlines:
# full article summaries, and no LLM call to write search queries. A search
# of the last 48 hours costs 1 call; a search of the archive costs 5, so the
# archive is only searched for questions closing within ASKNEWS_ARCHIVE_WINDOW
# (FutureEval's 3-hour questions).
ASKNEWS_ARCHIVE_WINDOW = timedelta(hours=24)


def asknews_available() -> bool:
    return bool(
        os.getenv("ASKNEWS_API_KEY")
        or (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))
    )


def _format_asknews(articles) -> list[str]:
    lines = []
    for a in sorted(articles, key=lambda x: x.pub_date, reverse=True):
        lines.append(
            f"- [{a.pub_date:%Y-%m-%d}] {a.eng_title} ({a.source_id})\n  {a.summary}"
        )
    return lines


async def asknews_research(question: MetaculusQuestion) -> str:
    """AskNews articles plus the question's source pages. Raises on failure."""
    from asknews_sdk import AsyncAskNewsSDK

    query = question.question_text
    close = question.close_time
    if close is not None and close.tzinfo is None:
        close = close.replace(tzinfo=timezone.utc)
    archive = close is not None and close - datetime.now(timezone.utc) <= ASKNEWS_ARCHIVE_WINDOW
    auth = (
        {"client_id": os.getenv("ASKNEWS_CLIENT_ID"), "client_secret": os.getenv("ASKNEWS_SECRET")}
        if os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET")
        else {"api_key": os.getenv("ASKNEWS_API_KEY")}
    )
    async with AsyncAskNewsSDK(**auth, scopes={"news"}) as ask:
        latest = await ask.news.search_news(
            query=query, n_articles=8, return_type="both", strategy="latest news"
        )
        older = None
        if archive:
            await asyncio.sleep(10)  # free tier: 1 call per 10 seconds
            older = await ask.news.search_news(
                query=query, n_articles=10, return_type="both", strategy="news knowledge"
            )
    parts = ["News articles found by AskNews (newest first):"]
    parts += _format_asknews(latest.as_dicts) or ["- none in the last 48 hours"]
    if older is not None:
        parts += ["", "Older related articles (AskNews archive):"]
        parts += _format_asknews(older.as_dicts) or ["- none"]
    sources = await gather_sources(question)
    return "\n".join(parts) + (f"\n\n{sources}" if sources else "")


async def gather_news(question: MetaculusQuestion, llm: GeneralLlm) -> str:
    try:
        raw = await llm.invoke(_query_prompt(question))
    except Exception as e:
        logger.warning(f"Query generation failed, using question title: {e}")
        raw = ""
    queries = _parse_queries(raw, question.question_text)

    async with httpx.AsyncClient(
        timeout=20, headers={"User-Agent": USER_AGENT}, follow_redirects=True
    ) as client:
        results, sources = await asyncio.gather(
            asyncio.gather(*(_search(client, q) for q in queries)),
            gather_sources(question),
        )

    seen, headlines = set(), []
    for batch in results:
        for h in batch:
            key = h["title"].lower()
            if key not in seen:
                seen.add(key)
                headlines.append(h)
    oldest = datetime(1970, 1, 1, tzinfo=timezone.utc)
    headlines.sort(key=lambda h: h["date"] or oldest, reverse=True)
    headlines = headlines[:MAX_HEADLINES]

    header = f"News search queries used: {', '.join(queries)}\n"
    footer = f"\n\n{sources}" if sources else ""
    if not headlines:
        return header + "No recent news headlines were found. Rely on background knowledge and base rates." + footer

    lines = [
        header,
        "Most recent news headlines found (Google News, newest first). "
        "Headlines only: treat them as signals, not as full articles.",
    ]
    for h in headlines:
        day = h["date"].strftime("%Y-%m-%d") if h["date"] else "date unknown"
        src = f" ({h['source']})" if h["source"] else ""
        lines.append(f"- [{day}] {h['title']}{src}")
    return "\n".join(lines) + footer
