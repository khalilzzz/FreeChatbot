"""One small client for any OpenAI-compatible chat API.

Configured with LLM_BASE_URL, LLM_API_KEY and LLM_MODEL, so the same code talks to a
hosted API or to a self-hosted model on one GPU (vLLM exposes the same API).

Structured outputs: we send a JSON schema (`response_format=json_schema`). OpenAI and
vLLM then constrain decoding so the reply always parses. Some servers only support
`json_object`; we fall back to it and still validate the reply with pydantic.
"""

import copy
from collections.abc import Iterator
from typing import Any

import openai
from pydantic import BaseModel, ValidationError

# A decision is ~100 tokens. Without a cap, a model stuck emitting whitespace inside the
# JSON runs until the timeout (seen in M5: two 30 s timeouts with Mistral-Small).
MAX_JSON_TOKENS = 400


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON schema adapted to OpenAI "strict" mode.

    Strict mode needs every property listed in `required` and no extra properties.
    Optional fields stay nullable (`anyOf: [..., null]`), so they are still optional in practice.
    """
    schema = copy.deepcopy(model.model_json_schema())

    def fix(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("default", None)  # not allowed in strict mode
            node.pop("title", None)  # noise for the model
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
                for prop in node["properties"].values():  # field names are not keywords
                    fix(prop)
            for key, value in node.items():
                if key != "properties":
                    fix(value)
        elif isinstance(node, list):
            for value in node:
                fix(value)

    fix(schema)
    return schema


class LLM:
    def __init__(self, base_url: str | None, api_key: str | None, model: str, timeout: float = 30):
        # One SDK retry on network errors / 429 / 5xx. More retries would leave the advisor
        # waiting > 1 min on a live call; after a failure the card falls back to oui/non.
        self.client = openai.OpenAI(
            base_url=base_url, api_key=api_key or "none", timeout=timeout, max_retries=1
        )
        self.model = model
        self._json_schema_supported = True

    def structured[T: BaseModel](self, system: str, user: str, output: type[T]) -> T:
        """Ask for a JSON reply matching `output`. One retry if the reply is invalid."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for attempt in range(2):
            text = self._complete_json(messages, output)
            try:
                return output.model_validate_json(text)
            except ValidationError as exc:
                if attempt == 1:
                    raise
                messages += [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": f"Invalid JSON for the schema: {exc}. Reply again.",
                    },
                ]
        raise AssertionError("unreachable")

    def _complete_json(self, messages: list[dict[str, str]], output: type[BaseModel]) -> str:
        if self._json_schema_supported:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0,
                    max_tokens=MAX_JSON_TOKENS,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": output.__name__,
                            "schema": strict_schema(output),
                            "strict": True,
                        },
                    },
                )
                return response.choices[0].message.content or ""
            except openai.BadRequestError:
                self._json_schema_supported = False  # server does not support json_schema
        schema_hint = f"Reply with JSON only, matching this schema: {strict_schema(output)}"
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[*messages, {"role": "system", "content": schema_hint}],
            temperature=0,
            max_tokens=MAX_JSON_TOKENS,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content or ""

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Stream a free-text answer token by token (the advisor starts reading at once)."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2,
            stream=True,
        )
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
