"""Summary compaction that rejects unusable summaries and tries again."""

import re
from logging import getLogger
from typing import TYPE_CHECKING, Any, Literal, override

from inspect_ai.log import transcript
from inspect_ai.model import (
    ChatMessage,
    ChatMessageUser,
    CompactionNative,
    CompactionStrategy,
    CompactionSummary,
    Model,
    ModelOutput,
)
from inspect_ai.tool import ToolInfo

if TYPE_CHECKING:
    # Inspect releases prior to 0.3.284 have neither this type nor `compact_outcome`.
    from inspect_ai.model import CompactionResult

logger = getLogger(__name__)

# Calls made for one summary before giving up, the first one included.
MAX_SUMMARY_ATTEMPTS = 6
# The broken summaries seen in real runs had 0 or 1 characters, and a good one can be a
# single sentence of about 40.
MIN_SUMMARY_CHARS = 20
# `source` of the transcript info event written for every rejected summary call.
REJECTED_SUMMARY_SOURCE = "compaction_summary_rejected"

_ANALYSIS_OPEN = "<analysis>"
_ANALYSIS_CLOSE = "</analysis>"
_SUMMARY_OPEN = "<summary>"
_SUMMARY_CLOSE = "</summary>"

# The analysis closing right before the summary opens.
_ANALYSIS_BOUNDARY = re.compile(rf"{re.escape(_ANALYSIS_CLOSE)}\s*(?={re.escape(_SUMMARY_OPEN)})")


def _summary_text(completion: str) -> str:
    """Drop the `<analysis>` scratchpad from a completion, keeping the summary after it.

    Copy of `_summary_text` in inspect_ai 0.3.293 (`inspect_ai/model/_compaction/summary.py`).
    Returns the completion unchanged when the scratchpad cannot be cut out safely.
    """
    open_at = completion.find(_ANALYSIS_OPEN)
    if open_at == -1:
        return completion

    # An analysis opening after the summary began is content the summary quotes.
    summary_at = completion.find(_SUMMARY_OPEN)
    if summary_at != -1 and summary_at < open_at:
        return completion

    boundary = _ANALYSIS_BOUNDARY.search(completion, open_at)
    if boundary is None:
        return completion

    # A summary opening inside the span means the boundary is one the summary quotes.
    if _SUMMARY_OPEN in completion[open_at : boundary.start()]:
        return completion

    remainder = completion[:open_at] + completion[boundary.end() :]
    return remainder.strip() or completion


class CompactionSummaryError(RuntimeError):
    """Every summary call was rejected, so the conversation was not compacted."""


class CheckedCompactionSummary(CompactionSummary):
    """`CompactionSummary` that only compacts with a usable summary.

    A summary is usable if its call ended with stop reason "stop" and the text
    `CompactionSummary` keeps has at least `min_summary_chars` characters. Any other call
    is written to the transcript and made again, up to `max_attempts` calls in total.
    If none passes, `CompactionSummaryError` fails the sample with its conversation intact.

    Takes the same arguments as `CompactionSummary`, plus `max_attempts` and
    `min_summary_chars`.
    """

    def __init__(
        self,
        *,
        max_attempts: int = MAX_SUMMARY_ATTEMPTS,
        min_summary_chars: int = MIN_SUMMARY_CHARS,
        **compaction_summary_args: Any,
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
        super().__init__(**compaction_summary_args)
        self.max_attempts = max_attempts
        self.min_summary_chars = min_summary_chars
        # `CompactionSummary.compact` prefers this model over the one it is handed.
        if self.model is not None:
            self.model = _CheckedSummaryModel(self.model, self)

    def _repr_params_(self) -> dict[str, Any]:
        return {
            **super()._repr_params_(),
            "max_attempts": self.max_attempts,
            "min_summary_chars": self.min_summary_chars,
        }

    async def compact(
        self, model: Model, messages: list[ChatMessage], tools: list[ToolInfo]
    ) -> tuple[list[ChatMessage], ChatMessageUser | None]:
        return await super().compact(_CheckedSummaryModel(model, self), messages, tools)

    def summary_chars(self, completion: str) -> int:
        """Length of the summary `CompactionSummary` would keep from this completion."""
        # `CompactionSummary` drops the `<analysis>` scratchpad when its prompt asks for one.
        kept = _summary_text(completion) if _ANALYSIS_OPEN in self.prompt else completion
        for tag in (_SUMMARY_OPEN, _SUMMARY_CLOSE):
            kept = kept.replace(tag, "")
        return len(kept.strip())


class CheckedCompactionAuto(CompactionStrategy):
    """Native compaction first, with `CheckedCompactionSummary` as the fallback.

    Copy of `CompactionAuto` in inspect_ai 0.3.293 (`inspect_ai/model/_compaction/auto.py`)
    with the checked summary strategy in place of `CompactionSummary`. Takes the same
    arguments as `CompactionAuto`, plus `max_attempts` and `min_summary_chars` for the
    fallback.
    """

    def __init__(
        self,
        threshold: float = 0.9,
        instructions: str | None = None,
        memory: bool | Literal["auto"] = "auto",
        *,
        max_attempts: int = MAX_SUMMARY_ATTEMPTS,
        min_summary_chars: int = MIN_SUMMARY_CHARS,
    ) -> None:
        # Don't pass memory to base - we'll handle it via property
        super().__init__(type="summary", threshold=threshold, memory=False)
        self._instructions = instructions
        self._memory_setting = memory

        # Determine memory settings for each strategy
        native_memory = False if memory == "auto" else memory
        summary_memory = True if memory == "auto" else memory

        # Create internal strategies with appropriate settings
        self._native = CompactionNative(
            threshold=threshold,
            instructions=instructions,
            memory=native_memory,
        )
        self._summary = CheckedCompactionSummary(
            threshold=threshold,
            instructions=instructions,
            memory=summary_memory,
            max_attempts=max_attempts,
            min_summary_chars=min_summary_chars,
        )

    @property
    def memory(self) -> bool:
        """Whether to warn the model to save content to memory before compaction."""
        if self._memory_setting == "auto":
            return True
        return self._memory_setting

    @override
    def _repr_params_(self) -> dict[str, Any]:
        params = super()._repr_params_()
        params["instructions"] = self._instructions
        params["memory"] = self._memory_setting
        params["max_attempts"] = self._summary.max_attempts
        params["min_summary_chars"] = self._summary.min_summary_chars
        return params

    async def _delegate_outcome(
        self, model: Model, messages: list[ChatMessage], tools: list[ToolInfo]
    ) -> "CompactionResult":
        """Run native compaction, falling back to summary."""
        try:
            return await self._native.compact_outcome(model, messages, tools)
        except NotImplementedError as ex:
            reason = f"native compaction not supported: {ex!s}"
        except Exception as ex:  # noqa: BLE001 - any native failure falls back
            logger.warning(
                f"Native compaction failed: {_exception_message(ex)}. "
                "Falling back to summary compaction."
            )
            reason = f"native compaction failed: {ex!s}"

        outcome = await self._summary.compact_outcome(model, messages, tools)
        return outcome._replace(fallback_reason=reason)

    @override
    async def compact(
        self, model: Model, messages: list[ChatMessage], tools: list[ToolInfo]
    ) -> tuple[list[ChatMessage], ChatMessageUser | None]:
        """Compact messages using native compaction with summary fallback."""
        # Copy of `CompactionAuto.compact` prior to 0.3.284, whose strategies have no
        # `compact_outcome` for `_delegate_outcome` to call.
        try:
            return await self._native.compact(model, messages, tools)
        except NotImplementedError:
            return await self._summary.compact(model, messages, tools)
        except Exception as ex:  # noqa: BLE001 - any native failure falls back
            logger.warning(
                f"Native compaction failed: {_exception_message(ex)}. "
                "Falling back to summary compaction."
            )
            return await self._summary.compact(model, messages, tools)

    async def compact_outcome(
        self, model: Model, messages: list[ChatMessage], tools: list[ToolInfo]
    ) -> "CompactionResult":
        """Compact using native compaction, falling back to summary.

        Reports the delegate that actually ran so the orchestrator applies
        that delegate's prefix rule rather than this wrapper's.

        A subclass that overrides `compact()` expects it to be the seam the
        orchestrator calls, so when that's the case this defers to the base
        `CompactionStrategy.compact_outcome()`, which calls back into `compact()`.
        """
        if type(self).compact is not CheckedCompactionAuto.compact:
            return await super().compact_outcome(model, messages, tools)
        return await self._delegate_outcome(model, messages, tools)


def _exception_message(ex: BaseException) -> str:
    """Copy of `exception_message` in inspect_ai 0.3.293 (`inspect_ai/_util/error.py`)."""
    return getattr(ex, "message", repr(ex))


class _CheckedSummaryModel(Model):
    """Stands in for the summary model. `generate` only returns a summary that passes."""

    def __init__(self, model: Model, strategy: CheckedCompactionSummary) -> None:
        super().__init__(model.api, model.config, model.model_args)
        self._model = model
        self._strategy = strategy

    async def generate(self, *args: Any, **kwargs: Any) -> ModelOutput:
        max_attempts = self._strategy.max_attempts
        min_summary_chars = self._strategy.min_summary_chars
        rejected: list[str] = []
        for attempt in range(1, max_attempts + 1):
            output = await self._model.generate(*args, **kwargs)
            # "model_length" means the input is too long, which another call cannot fix.
            # `CompactionSummary` raises its own error for it.
            if output.stop_reason == "model_length":
                return output
            summary_chars = self._strategy.summary_chars(output.completion)
            if output.stop_reason == "stop" and summary_chars >= min_summary_chars:
                return output
            rejected.append(f"stop reason {output.stop_reason!r}, {summary_chars} characters")
            transcript().info(
                {
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "stop_reason": output.stop_reason,
                    "summary_chars": summary_chars,
                    "min_summary_chars": min_summary_chars,
                },
                source=REJECTED_SUMMARY_SOURCE,
            )
        raise CompactionSummaryError(
            f"All {max_attempts} compaction summary calls were rejected "
            f"({'; '.join(rejected)}). A summary must end with stop reason 'stop' and "
            f"have at least {min_summary_chars} characters. The conversation was not "
            "compacted."
        )
