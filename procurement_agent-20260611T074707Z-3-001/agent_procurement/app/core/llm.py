"""
Unified LLM client supporting Anthropic, OpenAI, and Gemini.
"""
import asyncio
from typing import AsyncIterator, Optional
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class LLMMessage:
    def __init__(self, role: str, content: str):
        self.role = role
        self.content = content


class LLMClient:
    """Provider-agnostic LLM client."""

    def __init__(self):
        self.provider = settings.LLM_PROVIDER
        self._client = None

    def _get_client(self):
        if self._client:
            return self._client
        if self.provider == "anthropic":
            import anthropic
            key = settings.ANTHROPIC_API_KEY
            if not key:
                raise ValueError("ANTHROPIC_API_KEY not set")
            self._client = anthropic.AsyncAnthropic(api_key=key)
        elif self.provider == "openai":
            import openai
            key = settings.OPENAI_API_KEY
            if not key:
                raise ValueError("OPENAI_API_KEY not set")
            self._client = openai.AsyncOpenAI(api_key=key)
        else:
            raise ValueError(f"Unknown LLM provider: {self.provider}")
        return self._client

    def _get_model(self) -> str:
        if self.provider == "anthropic":
            return settings.ANTHROPIC_MODEL
        elif self.provider == "openai":
            return settings.OPENAI_MODEL
        return settings.ANTHROPIC_MODEL

    async def complete(
        self,
        messages: list[dict],
        system: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> str:
        client = self._get_client()
        model = self._get_model()
        logger.debug(f"LLM call [{self.provider}] model={model} msgs={len(messages)}")

        try:
            if self.provider == "anthropic":
                kwargs = dict(model=model, max_tokens=max_tokens, messages=messages, temperature=temperature)
                if system:
                    kwargs["system"] = system
                resp = await client.messages.create(**kwargs)
                return resp.content[0].text

            elif self.provider == "openai":
                all_msgs = []
                if system:
                    all_msgs.append({"role": "system", "content": system})
                all_msgs.extend(messages)
                resp = await client.chat.completions.create(
                    model=model, messages=all_msgs, max_tokens=max_tokens, temperature=temperature
                )
                return resp.choices[0].message.content
        except Exception as e:
            logger.error(f"LLM error: {e}")
            raise

    async def stream(
        self,
        messages: list[dict],
        system: Optional[str] = None,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        client = self._get_client()
        model = self._get_model()
        try:
            if self.provider == "anthropic":
                kwargs = dict(model=model, max_tokens=max_tokens, messages=messages)
                if system:
                    kwargs["system"] = system
                async with client.messages.stream(**kwargs) as stream:
                    async for text in stream.text_stream:
                        yield text

            elif self.provider == "openai":
                all_msgs = []
                if system:
                    all_msgs.append({"role": "system", "content": system})
                all_msgs.extend(messages)
                async with await client.chat.completions.create(
                    model=model, messages=all_msgs, max_tokens=max_tokens, stream=True
                ) as stream:
                    async for chunk in stream:
                        delta = chunk.choices[0].delta.content
                        if delta:
                            yield delta
        except Exception as e:
            logger.error(f"LLM stream error: {e}")
            raise


# Singleton
llm_client = LLMClient()
