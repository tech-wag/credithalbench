"""Thin wrappers over each provider's official SDK. Every call returns (text, input_tokens, output_tokens).

Keys are read by the caller (in Colab: Colab Secrets) and passed in; nothing is stored on disk.
"""
from __future__ import annotations
import time


class Provider:
    def __init__(self, kind: str, api_key: str | None = None, base_url: str | None = None):
        self.kind = kind
        if kind == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key)
        elif kind in ("openai", "openai_compatible"):
            import openai
            self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        elif kind == "google":
            from google import genai
            self.client = genai.Client(api_key=api_key)
        elif kind == "mock":
            self.client = None
        else:
            raise ValueError(kind)
        self._no_temperature = set()

    def call(self, model: str, prompt: str, max_tokens: int = 1024, oracle: str | None = None, reasoning: str | None = None):
        """reasoning: optional effort level ("low", "medium", "high") for models that think before answering."""
        if self.kind == "mock":  # free dry run: returns the answer key (oracle) so the pipeline can be tested
            return oracle or "{}", len(prompt) // 4, 30
        if self.kind == "anthropic":
            kw = dict(model=model, max_tokens=max_tokens * 4, messages=[{"role": "user", "content": prompt}])  # same 4,096-token ceiling as other providers
            if model not in self._no_temperature:
                kw["temperature"] = 0
            try:
                r = self.client.messages.create(**kw)
            except TypeError as e:  # newer SDKs / models may not take temperature
                if "temperature" in str(e) and model not in self._no_temperature:
                    self._no_temperature.add(model)
                    return self.call(model, prompt, max_tokens)
                raise
            text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            return text, r.usage.input_tokens, r.usage.output_tokens
        if self.kind in ("openai", "openai_compatible"):
            kw = dict(model=model, messages=[{"role": "user", "content": prompt}])
            if reasoning:
                kw["reasoning_effort"] = reasoning
            if model in self._no_temperature:
                kw["max_completion_tokens"] = max_tokens * 4  # reasoning models spend hidden tokens
            else:
                kw.update(temperature=0, max_tokens=max_tokens * 4)  # same 4,096-token ceiling for every model
            try:
                r = self.client.chat.completions.create(**kw)
            except Exception as e:  # some reasoning models reject temperature / max_tokens (or the SDK does)
                msg = str(e).lower()
                if model not in self._no_temperature and ("temperature" in msg or "max_tokens" in msg or "unsupported" in msg):
                    self._no_temperature.add(model)
                    return self.call(model, prompt, max_tokens, reasoning=reasoning)
                raise
            u = r.usage
            return r.choices[0].message.content or "", u.prompt_tokens, u.completion_tokens
        if self.kind == "google":
            cfg = {"temperature": 0, "max_output_tokens": max_tokens * 4}
            if reasoning:
                cfg["thinking_config"] = {"thinking_level": reasoning}
            r = self.client.models.generate_content(model=model, contents=prompt, config=cfg)
            u = r.usage_metadata
            out = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
            return r.text or "", u.prompt_token_count or 0, out
        raise ValueError(self.kind)


def call_with_retry(provider: Provider, model: str, prompt: str, oracle=None, reasoning=None, tries=8):
    """Retries with back-off. Rate-limit errors (429) wait longer, up to about 4 minutes in total."""
    delay = 2.0
    for k in range(tries):
        try:
            return provider.call(model, prompt, oracle=oracle, reasoning=reasoning)
        except Exception as e:
            if k == tries - 1:
                raise
            rate_limited = "429" in str(e) or "rate limit" in str(e).lower()
            time.sleep(max(delay, 15.0) if rate_limited else delay); delay = min(delay * 2, 60.0)
