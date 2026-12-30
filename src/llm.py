"""Ask Claude which tool a request calls for, or to write a short text.

This is the only file that knows about the Anthropic API. To use another provider,
write a class with the same `ask`, `answer` and `write` methods.
"""

from dataclasses import dataclass, field

import anthropic

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 4096

# Dollars per million tokens, from the Claude pricing page on 2026-12-30.
PRICES = {
    "claude-haiku-5-5": {"input": 0.10, "cache_write": 0.125, "cache_read": 0.01, "output": 0.50},
    "claude-sonnet-5-6": {"input": 2.00, "cache_write": 2.50, "cache_read": 0.10, "output": 10.00},
}


class LLMError(Exception):
    """The model couldn't be reached, or its reply can't be used."""


class Unavailable(LLMError):
    """The API gave no reply at all, because of the key, a limit or the network."""


class TryLater(Unavailable):
    """The rate limit is reached or the API is overloaded. `wait` is how long it asks for."""

    def __init__(self, message, wait=None):
        super().__init__(message)
        self.wait = wait  # seconds, or None if it didn't say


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
        self.usage = dict.fromkeys(("input", "cache_write", "cache_read", "output"), 0)

    def ask(self, text):
        """Send what the user typed and return the reply."""
        content = [*self.results, {"type": "text", "text": text}]
        messages = [*self.messages, {"role": "user", "content": content}]
        # The tools and the instructions are the same every time, and nearly all of the tokens.
        # From the cache they cost a tenth and don't count toward the rate limit.
        system = [
            {"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}},
        ]
        response = self._send(
            ("end_turn", "tool_use"), system=system, tools=self.tools, messages=messages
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
            raise Unavailable("the API key was rejected, check ANTHROPIC_API_KEY") from error
        except anthropic.RateLimitError as error:
            if _error_code(error) == "enforced_spend_limit_reached":
                raise Unavailable("the monthly spend limit of the API is reached") from error
            raise TryLater(
                "rate limit reached, wait a minute and try again", _seconds(error)
            ) from error
        except anthropic.APIStatusError as error:
            if error.status_code >= 500:
                raise TryLater(
                    f"the API returned an error: {error.message}", _seconds(error)
                ) from error
            raise Unavailable(f"the API returned an error: {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise Unavailable("couldn't reach the API, check your connection") from error
        self.usage["input"] += response.usage.input_tokens
        self.usage["cache_write"] += response.usage.cache_creation_input_tokens or 0
        self.usage["cache_read"] += response.usage.cache_read_input_tokens or 0
        self.usage["output"] += response.usage.output_tokens
        # Any other reason means the reply was cut off or declined, so it can't be trusted.
        if response.stop_reason not in finished:
            raise LLMError(f"the model stopped early ({response.stop_reason})")
        return response


def _error_code(error):
    """Return the code that tells one cause of an API error from another, or None."""
    try:
        return error.body["error"]["details"]["error_code"]
    except (KeyError, TypeError):
        return None


def _seconds(error):
    """Return how long the API asks to wait, or None if it doesn't say."""
    try:
        return float(error.response.headers["retry-after"])
    except (KeyError, ValueError):
        return None


def _text(response):
    return "\n".join(b.text for b in response.content if b.type == "text").strip()
