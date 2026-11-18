"""News fetches back off when a provider rate-limits (HTTP 429) and keep their spacing after a failure."""
import email.message
import urllib.error

import pytest

from little_trading import server as server_mod
from little_trading.newsfeed import MAX_RETRY_AFTER, NewsCollector, retry_after
from little_trading.server import Server, ServerConfig
from little_trading.store import Store

# --- REQ-000000042: Back off when a news provider rate-limits ---

REQ = "REQ-000000042"
FEED = b'<?xml version="1.0"?><rss><channel><item><title>Test Co beats estimates</title>' \
       b'<pubDate>Fri, 23 Oct 2026 10:00:00 +0000</pubDate></item></channel></rss>'


def http_error(code, retry=None):
    headers = email.message.Message()
    if retry is not None:
        headers["Retry-After"] = retry
    return urllib.error.HTTPError("https://news.google.com/rss", code, "x", headers, None)


def scripted(*answers):
    """A fetcher that raises or returns each answer in turn, recording the urls asked."""
    asked, queue = [], list(answers)

    def fetch(url):
        asked.append(url)
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    return fetch, asked


@pytest.mark.requirement(REQ)
def test_a_429_is_retried_after_the_waits_and_then_succeeds():
    fetch, asked = scripted(http_error(429), http_error(429), FEED)
    slept = []
    items = NewsCollector(fetch, sleep=slept.append).history("AAA", "Test Co", *_days())
    assert [i["title"] for i in items] == ["Test Co beats estimates"]
    assert len(asked) == 3 and slept == [5.0, 15.0]


@pytest.mark.requirement(REQ)
def test_retry_after_is_honoured_up_to_a_minute():
    fetch, _ = scripted(http_error(429, "2"), http_error(429, "3600"), FEED)
    slept = []
    NewsCollector(fetch, sleep=slept.append).history("AAA", None, *_days())
    assert slept == [2.0, MAX_RETRY_AFTER]
    assert retry_after(http_error(429, "Wed, 18 Nov 2026 07:00:00 GMT")) is None
    assert retry_after(http_error(429, "-5")) is None and retry_after(http_error(429)) is None


@pytest.mark.requirement(REQ)
def test_the_last_429_and_other_errors_are_raised_without_extra_retries():
    fetch, asked = scripted(http_error(429), http_error(429), http_error(429))
    slept = []
    with pytest.raises(urllib.error.HTTPError) as err:
        NewsCollector(fetch, sleep=slept.append).history("AAA", None, *_days())
    assert err.value.code == 429 and len(asked) == 3 and slept == [5.0, 15.0]

    for exc in (http_error(503), urllib.error.URLError("network is unreachable")):
        fetch, asked = scripted(exc)
        slept = []
        with pytest.raises(urllib.error.URLError):
            NewsCollector(fetch, sleep=slept.append).history("AAA", None, *_days())
        assert len(asked) == 1 and slept == []


@pytest.mark.requirement(REQ)
def test_live_retries_each_provider_on_its_own():
    fetch, asked = scripted(FEED, http_error(429), FEED)
    slept = []
    items = NewsCollector(fetch, sleep=slept.append).live("AAA", "Test Co")
    assert [i["provider"] for i in items] == ["yahoo", "google"]
    assert "feeds.finance.yahoo.com" in asked[0] and all("news.google.com" in u for u in asked[1:])
    assert slept == [5.0]


class FailingFirst:
    """A collector whose first company fails, the rest answer."""

    def __init__(self):
        self.calls = []

    def live(self, symbol, name):
        self.calls.append(symbol)
        if len(self.calls) == 1:
            raise http_error(429)
        return []

    def history(self, symbol, name, start, end):
        return self.live(symbol, name)


@pytest.mark.requirement(REQ)
def test_a_failed_company_keeps_the_pause_before_the_next_one(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(server_mod.time, "sleep", slept.append)
    col = FailingFirst()
    srv = Server(ServerConfig(symbols=["AAA", "BBB"], dynamic=0, request_pause=0.25, news_backfill_days=7),
                 Store(str(tmp_path / "d")), lambda url: b"", collector=col)
    srv.news_round()
    assert len(col.calls) >= 2
    assert slept == [0.25] * len(col.calls)  # one pause after every company, the failed one included

    slept.clear()
    col.calls.clear()
    added, failed = srv.backfill_news()
    assert failed == [col.calls[0]] and slept.count(0.25) == len(col.calls)


def _days():
    from datetime import date
    return date(2026, 10, 19), date(2026, 10, 26)
