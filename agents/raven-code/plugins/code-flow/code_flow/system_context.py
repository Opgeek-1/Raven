"""Size the product's system addition against the remaining prompt allowance.

The host has already selected history. Size the addition alongside the tools
and the reply budget the loop will request. Repository instructions can be
truncated to make room while keeping the guidance whole. The participant
adapter splices the addition into the system message.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from raven.context_engine.headroom import DEFAULT_MIN_REPLY_HEADROOM_TOKENS, request_max_tokens
from raven.contracts.participant import Answer, Intake
from raven.providers.base import send_max_tokens
from raven.providers.binding import active_binding
from raven.utils.tokens import estimate_prompt_tokens

_TRUNCATED = (
    "\n\n[Repository instructions truncated to fit the context window. "
    "Read the relevant instruction files before changing code.]"
)
_NO_SYSTEM_MESSAGE = (
    "Raven-Code could not find a system message for repository instructions and the workspace safety note."
)
_UNFIT = (
    "Raven-Code could not fit repository instructions and the workspace safety note alongside this "
    "conversation and the model's reply allowance. Shorten the conversation or use a model with a "
    "larger context window."
)


def sized_addendum(
    transcript: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    repository: str,
    *,
    guidance: str = "",
    window: int | None = None,
    pending_note: str | None = None,
    reply_headroom_floor: int | None = None,
) -> Answer | None:
    """The system addition this call carries, sized to fit, or the reply that ends the turn.

    ``transcript`` is the prompt as the call will send it, without any earlier
    addition of this participant's (the adapter strips that before asking).
    ``guidance`` is what every turn carries whatever the repository holds; it
    is kept whole when the repository text has to shrink.
    ``pending_note`` is counted in the sizing because it lands on the prompt in
    the same call. Nothing to add answers nothing; a prompt with no system
    message to splice into ends the turn with the fix named.
    """
    if not repository and not guidance:
        return None
    messages = list(transcript)
    if not messages:
        # A caller with no prompt yet has nothing to splice into and nothing
        # to protect; the missing-seat error is for a real prompt missing its
        # system row.
        return None
    system = next(
        (message for message in messages if isinstance(message, dict) and message.get("role") == "system"), None
    )
    if system is None:
        return Intake(text="", reply=_NO_SYSTEM_MESSAGE)
    content = system.get("content") or ""

    def render(text: str):
        addition = ("\n\n" if content else "") + text
        if isinstance(content, list):
            return [*content, {"type": "text", "text": addition}]
        return content + addition

    binding = active_binding()
    ceiling = None
    if binding is not None:
        window = binding.context_window
        provider = binding.provider
        ceiling = send_max_tokens(
            getattr(provider, "generation", None),
            getattr(provider, "wire_model_id", lambda model: model)(binding.model),
            allow_fetch=False,
        )
    floor = DEFAULT_MIN_REPLY_HEADROOM_TOKENS if reply_headroom_floor is None else reply_headroom_floor

    def fits(text: str) -> bool:
        if not window:
            return True
        candidate = [({**message, "content": render(text)} if message is system else message) for message in messages]
        if pending_note:
            candidate.append({"role": "user", "content": pending_note})
        prompt_tokens = estimate_prompt_tokens(candidate, list(tools) or None)
        if ceiling is None:
            return prompt_tokens + window // 2 <= window - 32
        narrowed = request_max_tokens(window=window, prompt_tokens=prompt_tokens, ceiling=ceiling, floor=floor)
        return prompt_tokens + (ceiling if narrowed is None else narrowed) <= window - 32

    tail = ("\n\n" if repository else "") + guidance
    text = repository + tail
    if not fits(text):
        # Keep the complete guidance even when repository text has to shrink.
        # If even that cannot fit, do not send an oversized call.
        suffix = (_TRUNCATED if repository else "") + tail
        if not fits(suffix):
            return Intake(text="", reply=_UNFIT)
        lo, hi = 0, len(repository)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(repository[:mid] + suffix):
                lo = mid
            else:
                hi = mid - 1
        text = repository[:lo] + suffix
    return Intake(text=text)
