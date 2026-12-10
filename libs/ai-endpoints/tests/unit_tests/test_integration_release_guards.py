"""Keep hosted-default qualification stricter than broad model exploration."""

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

from tests.integration_tests.conftest import pytest_runtest_makereport
from tests.integration_tests.smoke_models import (
    SMOKE_CHAT_MODEL,
    SMOKE_EMBEDDING_MODEL,
    SMOKE_RERANKING_MODEL,
)

from .test_hosted_defaults import DEFAULTS


def test_smoke_models_match_hosted_defaults() -> None:
    assert [model for _, model in DEFAULTS] == [
        SMOKE_CHAT_MODEL,
        SMOKE_EMBEDDING_MODEL,
        SMOKE_RERANKING_MODEL,
    ]


@pytest.mark.parametrize("strict_default", [False, True])
@pytest.mark.parametrize(
    "message",
    ["[410] Gone: model is no longer available", "[404] Not Found"],
)
def test_unavailable_defaults_remain_failures(
    strict_default: bool, message: str
) -> None:
    item = Mock()
    item.config.getoption.return_value = None
    item.get_closest_marker.return_value = object() if strict_default else None
    item.fixturenames = ["rerank_model"]
    item.location = ("test_model.py", 0, "test_model")
    report = SimpleNamespace(failed=True, outcome="failed")
    outcome = Mock()
    outcome.get_result.return_value = report
    call = Mock(when="call", excinfo=SimpleNamespace(value=ValueError(message)))
    hook = cast(Any, pytest_runtest_makereport(item, call))
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(outcome)
    assert report.outcome == ("failed" if strict_default else "skipped")
