import json

import pytest

from bonus.sourcing.github_client import (
    DEFAULT_USER_AGENT,
    GitHubClient,
    HttpResponse,
    RateLimitError,
    RequestBudgetExceeded,
)


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        if not self.responses:
            raise AssertionError("unexpected extra request")
        return self.responses.pop(0)


def response(status, body="{}", headers=None):
    return HttpResponse(status=status, headers=headers or {}, body=body)


def test_rate_limit_reset_is_respected_and_requests_stop():
    transport = FakeTransport(
        [
            response(
                403,
                json.dumps({"message": "API rate limit exceeded"}),
                {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1700000000"},
            )
        ]
    )
    client = GitHubClient(transport=transport, clock=lambda: 1600000000)
    with pytest.raises(RateLimitError) as error:
        client.search_users("python")
    assert error.value.reset_epoch == 1700000000
    assert error.value.reset_at.startswith("2023-11-14")
    assert len(transport.calls) == 1

    with pytest.raises(RateLimitError):
        client.list_repos("someone")
    assert len(transport.calls) == 1  # no request after the limit is known


def test_remaining_zero_on_success_stops_the_next_request():
    transport = FakeTransport(
        [
            response(
                200,
                json.dumps({"items": []}),
                {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1700000000"},
            )
        ]
    )
    client = GitHubClient(transport=transport, clock=lambda: 1600000000)
    assert client.search_users("python") == []
    assert len(transport.calls) == 1
    with pytest.raises(RateLimitError):
        client.search_users("python")
    assert len(transport.calls) == 1


def test_retry_after_is_converted_to_a_reset_epoch():
    transport = FakeTransport(
        [response(429, json.dumps({"message": "slow down"}), {"Retry-After": "30"})]
    )
    client = GitHubClient(transport=transport, clock=lambda: 1600000000)
    with pytest.raises(RateLimitError) as error:
        client.search_users("python")
    assert error.value.reset_epoch == 1600000030


def test_request_budget_is_bounded():
    transport = FakeTransport([response(200, json.dumps({"items": []}))])
    client = GitHubClient(transport=transport, max_requests=1)
    client.search_users("python")
    with pytest.raises(RequestBudgetExceeded):
        client.search_users("python")
    assert len(transport.calls) == 1


def test_client_uses_json_api_and_explicit_user_agent():
    transport = FakeTransport([response(200, json.dumps({"items": []}))])
    client = GitHubClient(transport=transport, token="secret-value")
    client.search_users("python", per_page=5)
    url, headers = transport.calls[0]
    assert url.startswith("https://api.github.com/search/users?")
    assert "per_page=5" in url
    assert headers["User-Agent"] == DEFAULT_USER_AGENT
    assert headers["Accept"] == "application/vnd.github+json"
    assert headers["Authorization"] == "Bearer secret-value"


def test_repo_listing_uses_users_repos_endpoint():
    transport = FakeTransport([response(200, json.dumps([{"name": "demo"}]))])
    client = GitHubClient(transport=transport)
    repos = client.list_repos("octo-cat")
    assert [repo.name for repo in repos] == ["demo"]
    assert transport.calls[0][0].startswith("https://api.github.com/users/octo-cat/repos?")
