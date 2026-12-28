r"""
 __  __                           _
|  \/  | ___ _ __ ___   ___  _ __(_)
| |\/| |/ _ \ '_ ` _ \ / _ \| '__| |
| |  | |  __/ | | | | | (_) | |  | |
|_|  |_|\___|_| |_| |_|\___/|_|  |_|
                  perfectam memoriam
                       memorilabs.ai
"""

from memori.llm._base import BaseLlmAdaptor
from memori.llm._registry import Registry
from memori.llm._utils import agno_is_anthropic, llm_is_anthropic


@Registry.register_adapter(llm_is_anthropic)
@Registry.register_adapter(agno_is_anthropic)
class Adapter(BaseLlmAdaptor):
    def get_formatted_query(self, payload):
        """
        [
            {
                "content": "...",
                "role": "..."
            }
        ]
        """

        try:
            messages = payload["conversation"]["query"].get("messages", [])
            return self._exclude_injected_messages(messages, payload)
        except KeyError:
            return []

    def get_formatted_response(self, payload):
        try:
            response_data = payload["conversation"]["response"]
        except KeyError:
            return []

        if isinstance(response_data, list):
            return self._get_formatted_streamed_response(response_data)

        if not isinstance(response_data, dict):
            return []

        content = response_data.get("content", None)

        response = []
        if content is not None:
            # Unstreamed
            # [
            #   {
            #       "text": "...",
            #       "type": "..."
            #   }
            # ]
            for entry in content:
                response.append(
                    {
                        "role": response_data.get("role", None),
                        "text": entry["text"],
                        "type": entry["type"],
                    }
                )
        return response

    @staticmethod
    def _get_formatted_streamed_response(events):
        # Streamed Anthropic responses arrive as a list of stream events:
        # message_start carries the role and each content_block_delta
        # carries a text_delta chunk of the assistant message.
        role = None
        text = []

        for event in events:
            if not isinstance(event, dict):
                continue

            if event.get("type") == "message_start":
                message = event.get("message") or {}
                role = message.get("role", role)
            elif event.get("type") == "content_block_delta":
                delta = event.get("delta") or {}
                if delta.get("type") in (None, "text_delta"):
                    chunk = delta.get("text")
                    if isinstance(chunk, str) and len(chunk) > 0:
                        text.append(chunk)

        if len(text) == 0:
            return []

        return [{"role": role or "assistant", "text": "".join(text), "type": "text"}]
