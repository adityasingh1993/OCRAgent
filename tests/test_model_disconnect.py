from unittest.mock import Mock

import httpx
import pytest

from ocragent.llm.openai_compat import OpenAICompatVLM


def test_server_disconnect_retries_only_once():
    model = OpenAICompatVLM("test", "http://localhost/v1")
    with model.client:
        model.client.post = Mock(side_effect=httpx.RemoteProtocolError("server disconnected"))
        with pytest.raises(httpx.RemoteProtocolError):
            model.generate("Identify this form")
        assert model.client.post.call_count == 2
