"""The language models, reached through LiteLLM (Groq by default)."""

import asyncio
import logging
import os
import re

from google.adk.models.lite_llm import LiteLlm
from google.genai import types
from litellm import RateLimitError
from pydantic import PrivateAttr

# Set these in .env to try another model, using LiteLLM's names.
MAIN_MODEL = os.getenv("MUSAFIR_MODEL", "groq/openai/gpt-oss-120b")
FAST_MODEL = os.getenv("MUSAFIR_FAST_MODEL", "groq/openai/gpt-oss-20b")

NOT_GENERATED = (
    "(This section could not be generated — please try regenerating the plan.)"
)
INCOMPLETE = "\n\n[Note: this section may be incomplete.]"
REFUSALS = ("i'm sorry", "i’m sorry", "i am sorry", "i can't", "i can’t", "i cannot")
MAX_WAIT = 30  # seconds. Longer means a daily limit, so give up instead.


def asked_wait(error: str) -> float | None:
    """The seconds in Groq's "Please try again in 1m2.5s", if it's there."""
    match = re.search(r"try again in (?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?", error)
    if not match or not (match[1] or match[2]):
        return None
    seconds = float(match[2] or 0) / (1000 if match[3] == "ms" else 1)
    return int(match[1] or 0) * 60 + seconds


class OutOfRequests(Exception):
    """No model can answer for a long while, so there is no point in retrying."""


class ContinuingLlm(LiteLlm):
    """Asks the model to carry on when its answer hits the output limit."""

    _max_continuations: int = PrivateAttr()
    _patient: bool = PrivateAttr()  # False: give up instead of waiting

    def __init__(self, model: str, max_continuations: int, patient: bool = True):
        # These are reasoning models: low effort stops the thinking from
        # using up the output limit before the answer starts.
        super().__init__(model=model, reasoning_effort="low", drop_params=True)
        self._max_continuations = max_continuations
        self._patient = patient

    async def _respond(self, llm_request):
        """One response. After a rate limit, waits as long as Groq asks."""
        for tries in range(6):
            try:
                # Not streaming, so there is exactly one response.
                async with asyncio.timeout(None if self._patient else 8):
                    async for response in super().generate_content_async(llm_request):
                        pass
                return response
            except RateLimitError as error:
                wait = asked_wait(str(error))
                if self._patient and ("per day" in str(error) or (wait or 0) > MAX_WAIT):
                    if (llm_request.model or self.model) == MAIN_MODEL:
                        raise OutOfRequests(str(error)) from error
                    print("The fast model's limit is used up, so the main model answers")
                    llm_request.model = MAIN_MODEL  # it has its own limit
                    continue
                if not self._patient or wait is None or wait > MAX_WAIT or tries == 5:
                    raise
                print(f"Groq's per-minute limit reached, waiting {wait + 0.5:.1f}s")
                await asyncio.sleep(wait + 0.5)

    async def generate_content_async(self, llm_request, stream=False):
        answer = ""
        for attempt in range(self._max_continuations + 1):
            try:
                response = await self._respond(llm_request)
            except Exception:
                if not answer:
                    raise
                # Often a rate limit. Keep the text we already have.
                logging.getLogger(__name__).exception("Could not continue the answer")
                answer += INCOMPLETE
                break

            cut_off = response.finish_reason == types.FinishReason.MAX_TOKENS
            if response.error_code and not cut_off:
                yield response
                return

            parts = (response.content and response.content.parts) or []
            text = "".join(p.text for p in parts if p.text and not p.thought)
            answer += text
            if not cut_off:
                break
            if attempt == self._max_continuations:
                answer += INCOMPLETE if answer else ""
            elif text:
                llm_request.contents += [
                    types.ModelContent(text),
                    types.UserContent(
                        "You were cut off. Continue exactly where you left off, "
                        "without repeating anything or starting again."
                    ),
                ]

        answer = answer.strip()
        if not answer or (len(answer) < 60 and answer.lower().startswith(REFUSALS)):
            answer = NOT_GENERATED

        response.content = types.ModelContent(answer)
        response.finish_reason = types.FinishReason.STOP
        response.error_code = response.error_message = None
        yield response
