"""OpenRouter client with per-agent model fallback and JSON parsing."""

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Callable

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI


class AllModelsFailed(RuntimeError):
    pass


@dataclass
class LLMReply:
    text: str
    model: str
    seconds: float


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks some reasoning models put in their output."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def extract_json(text: str) -> dict:
    """Find and parse the first JSON object in a model reply."""
    text = strip_thinking(text)
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in reply.")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("Unbalanced JSON object in reply.")


class LLM:
    def __init__(self, config: dict, api_key: str | None = None,
                 log: Callable[[str], None] | None = None):
        api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set. Add it to your .env file.")
        self.config = config
        self.log = log or (lambda msg: None)
        self.client = OpenAI(
            base_url=config.get("base_url", "https://openrouter.ai/api/v1"),
            api_key=api_key,
            timeout=config.get("request_timeout", 90),
            max_retries=0,  # we handle retries/fallback ourselves
        )

    def models_for(self, agent: str) -> list[str]:
        return self.config["agents"][agent]["models"]

    def chat(self, agent: str, system: str, user: str) -> LLMReply:
        errors = []
        for model in self.models_for(agent):
            for attempt in range(2):  # one quick retry per model on rate limits
                t0 = time.monotonic()
                try:
                    resp = self.client.chat.completions.create(
                        model=model,
                        temperature=self.config.get("temperature", 0.1),
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                    )
                    text = strip_thinking(resp.choices[0].message.content or "")
                    if not text:
                        raise ValueError("empty reply")
                    return LLMReply(text, model, time.monotonic() - t0)
                except APIStatusError as e:
                    msg = f"{model}: HTTP {e.status_code}"
                    if e.status_code == 429 and attempt == 0:
                        self.log(f"{msg} (rate limited), retrying in 5s")
                        time.sleep(5)
                        continue
                    errors.append(msg)
                    self.log(f"{msg}, trying next model")
                # TypeError/AttributeError: OpenRouter can answer HTTP 200 with an error body
                # and no `choices`, which would otherwise crash instead of falling back.
                except (APIConnectionError, APITimeoutError, ValueError, IndexError,
                        TypeError, AttributeError) as e:
                    errors.append(f"{model}: {type(e).__name__}: {e}")
                    self.log(f"{model} failed ({type(e).__name__}), trying next model")
                break
        raise AllModelsFailed(f"All models failed for '{agent}': " + "; ".join(errors))

    def chat_json(self, agent: str, system: str, user: str) -> tuple[dict, LLMReply]:
        """Ask for JSON; if the reply can't be parsed, ask once more."""
        reply = self.chat(agent, system, user)
        try:
            return extract_json(reply.text), reply
        except (ValueError, json.JSONDecodeError):
            self.log(f"{agent}: reply was not valid JSON, asking again")
            reply = self.chat(
                agent, system,
                user + "\n\nYour previous reply was not valid JSON. "
                       "Reply with ONLY one JSON object, no other text.",
            )
            return extract_json(reply.text), reply
