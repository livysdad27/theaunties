"""Gemini LLM client — stub and real implementations.

To swap from stub to real:
1. Set USE_STUBS=false in .env
2. Set GEMINI_API_KEY to your real API key
3. The real client uses google-genai SDK
"""

from theaunties.llm.router import LLMResponse


class GeminiStubClient:
    """Stub Gemini client that returns canned responses for testing."""

    def __init__(self, model: str = "gemini-3.1-pro-preview"):
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model

    async def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        # Return different canned responses based on prompt content
        lower = prompt.lower()
        if "source" in lower or "discover" in lower:
            text = (
                "Based on the topic, here are potential data sources:\n"
                "1. https://api.weather.gov - National Weather Service API (free, no auth)\n"
                "2. https://waterservices.usgs.gov/nwis - USGS Water Services (free, no auth)\n"
                "3. https://api.open-meteo.com/v1/forecast - Open-Meteo weather API (free, no auth)\n"
            )
        elif "analy" in lower or "change" in lower:
            text = (
                "Analysis of collected data:\n"
                "- Water temperature increased from 62F to 65F (notable change)\n"
                "- Wind speed decreased from 15mph to 8mph (favorable)\n"
                "- No significant changes in water level\n"
            )
        elif "synthesize" in lower or "summary" in lower or "document" in lower:
            text = (
                "## Summary\n"
                "Conditions at Lake Travis remain favorable for fishing. "
                "Water temperature has risen slightly to 65F, and wind speeds have decreased.\n\n"
                "## What Changed\n"
                "- Water temperature: 62F → 65F (Source: USGS Water Services)\n"
                "- Wind speed: 15mph → 8mph (Source: NWS API)\n\n"
                "## Detailed Findings\n"
                "Water temperature data from USGS Water Services shows a 3-degree increase "
                "over the past 24 hours [source: waterservices.usgs.gov].\n"
            )
        elif "chat" in lower or "question" in lower:
            text = (
                "I'm tracking fishing conditions at Lake Travis for you. "
                "Currently monitoring water temperature, wind speed, and water levels "
                "from 3 data sources. Would you like me to adjust what I'm tracking?"
            )
        elif "topic" in lower and ("parse" in lower or "intent" in lower):
            text = (
                '{"name": "Lake Travis Fishing Conditions", '
                '"description": "Monitor fishing conditions at Lake Travis including weather, water temperature, and water levels", '
                '"key_aspects": ["water temperature", "wind speed", "water level", "weather forecast"]}'
            )
        else:
            text = (
                "Based on the available data, here is my analysis:\n"
                "The monitored conditions show expected patterns with no significant anomalies.\n"
            )

        return LLMResponse(
            text=text,
            model=self._model,
            input_tokens=len(prompt.split()),
            output_tokens=len(text.split()),
        )


class GeminiClient:
    """Real Gemini client using google-genai SDK."""

    def __init__(self, api_key: str, model: str = "gemini-3.1-pro-preview"):
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._types = types

    @property
    def model_name(self) -> str:
        return self._model

    async def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        config = self._types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        if system_prompt:
            config.system_instruction = system_prompt

        response = await self._client.aio.models.generate_content(
            model=self._model,
            contents=prompt,
            config=config,
        )

        text = response.text or ""
        input_tokens = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        output_tokens = getattr(response.usage_metadata, "candidates_token_count", 0) or 0

        return LLMResponse(
            text=text,
            model=self._model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
