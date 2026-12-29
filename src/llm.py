"""Ask Claude which tool a request calls for, or to write a short text.

This is the only file that knows about the Anthropic API. To use another provider,
write a class with the same `ask`, `answer` and `write` methods.
"""

from dataclasses import dataclass, field

import anthropic

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 4096


class LLMError(Exception):
    """The model couldn't be reached, or its reply can't be used."""


@dataclass(frozen=True)
class Call:
    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class Reply:
    text: str = ""
    calls: list[Call] = field(default_factory=list)


class Claude:
    """One conversation. Earlier messages are kept, so a follow-up can be short."""

    def __init__(self, system, tools, model=MODEL, client=None):
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.system = system
        # strict makes the API hold the arguments to the schema.
        self.tools = [{**tool, "strict": True} for tool in tools]
        self.messages = []
        self.results = []

    def ask(self, text):
        """Send what the user typed and return the reply."""
        content = [*self.results, {"type": "text", "text": text}]
        messages = [*self.messages, {"role": "user", "content": content}]
        response = self._send(
            ("end_turn", "tool_use"), system=self.system, tools=self.tools, messages=messages
        )
        # Only a usable reply joins the conversation, so a failed request can be retried.
        # It goes back exactly as it came, because the API checks its thinking blocks.
        self.messages = [*messages, {"role": "assistant", "content": response.content}]
        self.results = []
        return Reply(
            _text(response),
            [Call(b.id, b.name, b.input) for b in response.content if b.type == "tool_use"],
        )

    def answer(self, calls, text, is_error=False):
        """Record what happened to the calls. It is sent along with the next request."""
        self.results = [
            {
                "type": "tool_result",
                "tool_use_id": call.id,
                "content": text,
                "is_error": is_error,
            }
            for call in calls
        ]

    def write(self, system, text):
        """Return Claude's text for a request of its own, outside the conversation."""
        messages = [{"role": "user", "content": text}]
        return _text(self._send(("end_turn",), system=system, messages=messages))

    def _send(self, finished, **request):
        """Return the response, if it stopped for one of the `finished` reasons."""
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                output_config={"effort": "medium"},
                **request,
            )
        except anthropic.AuthenticationError as error:
            raise LLMError("the API key was rejected, check ANTHROPIC_API_KEY") from error
        except anthropic.RateLimitError as error:
            raise LLMError("rate limit reached, wait a minute and try again") from error
        except anthropic.APIStatusError as error:
            raise LLMError(f"the API returned an error: {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("couldn't reach the API, check your connection") from error
        # Any other reason means the reply was cut off or declined, so it can't be trusted.
        if response.stop_reason not in finished:
            raise LLMError(f"the model stopped early ({response.stop_reason})")
        return response


def _text(response):
    return "\n".join(b.text for b in response.content if b.type == "text").strip()
