"""A chat model through the OpenAI API, with answers constrained to a JSON schema."""

import base64
import hashlib
import json

from openai import OpenAI
from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    """Every field required and no other field allowed, as structured outputs require."""

    model_config = ConfigDict(extra="forbid")


def retry(call, attempts=3):
    """The result of ``call()``, tried up to ``attempts`` times; the last error is raised."""
    for attempt in range(attempts):
        try:
            return call()
        except Exception:
            if attempt == attempts - 1:
                raise


def content(user):
    """Message content: a text, or texts and JPEG images (bytes) in order."""
    if isinstance(user, str):
        return user
    return [{"type": "text", "text": part} if isinstance(part, str) else
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(part).decode()}}
            for part in user]


class LLM:
    def __init__(self, model="gpt-6-luna"):
        self.client = OpenAI(max_retries=8, timeout=900)
        self.model = model

    def parse(self, system, user, schema, turns=(), cache_key=None):
        """The answer to ``user``, validated against ``schema``. ``turns`` go between the system and the user prompt."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, *turns, {"role": "user", "content": content(user)}],
            response_format={"type": "json_schema", "json_schema": {
                "name": schema.__name__, "schema": schema.model_json_schema(), "strict": True}},
            reasoning_effort="none",
            **({"prompt_cache_key": cache_key} if cache_key else {}))
        return schema.model_validate_json(response.choices[0].message.content)


class Thread:
    """A conversation about one video. Its base turn (the video's frames and the answer to them) goes before every later
    prompt under one prompt cache key, so the API reads the frames from its cache instead of processing them again."""

    def __init__(self, llm, system, base, schema):
        self.llm, self.system = llm, system
        answer = retry(lambda: llm.parse(system, base, schema))
        self.turns = [{"role": "user", "content": content(base)},
                      {"role": "assistant", "content": answer.model_dump_json()}]
        self.key = hashlib.sha256(json.dumps(self.turns[0]).encode()).hexdigest()[:32]

    def parse(self, user, schema):
        return self.llm.parse(self.system, user, schema, self.turns, self.key)
