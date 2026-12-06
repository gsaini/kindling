"""Hold and release for streamed /v1 replies on a key with an output filter (design §5).

`GuardedEncoder(inner, guard)` wraps an API's Encoder and is an Encoder itself:

- text deltas are held back, never encoded as they arrive;
- reasoning deltas are dropped (reasoning is withheld on filtered keys, not filtered);
- tool calls pass through unchanged, after the text held before them has been checked and sent;
- `closing()` checks the held text and sends it, or the fallback, as one ordinary text delta through
  the inner encoder, then the inner encoder's own closing frames (finish reason and usage unchanged);
- `failure()` drops the held text: a reply that failed half-way was never checked.

Nothing of a reply reaches the inner encoder before `ReplyGuard.release` has passed or replaced it,
so the only frames that can carry reply text are the released ones.

Held text produces no frames, and `with_keepalive` pings only while the model is silent, so a long
reply that the model writes steadily would send nothing for minutes. The encoder therefore sends the
inner encoder's heartbeat itself, on the first model event after HEARTBEAT_SECONDS without a frame.
Together with `with_keepalive` (which covers the model going quiet), the longest gap is under twice
HEARTBEAT_SECONDS, far inside Cloudflare's 125 s. No task or timer is involved, so nothing is left
running when the client goes away.

Stop sequences that Kindling matches itself (the Anthropic API) must be found before the text is
held, so the stream still ends as soon as one appears: pass them as `stops`, build the inner encoder
without them, and give it a `stopped_by(sequence, chars)` method (see anthropic_compat._Blocks).
"""

from __future__ import annotations

import time

from ...guardrails import ReplyGuard
from ...llm import ModelEvent, Usage
from .streaming import Encoder, StopScanner

HEARTBEAT_SECONDS = 15.0  # module-level so tests can shorten it


class GuardedEncoder:
    def __init__(self, inner: Encoder, guard: ReplyGuard, *, stops: list[str] | None = None):
        self.inner = inner
        self.guard = guard
        self.scanner = StopScanner(stops)
        self.held = ""  # text the model wrote that has not been checked yet
        self.chars = 0  # every character the model sent, for the usage estimate when a stop sequence fires
        self.stopped = False  # a stop sequence was found in the text
        self.last_frame = time.monotonic()

    @property
    def usage(self) -> Usage | None:
        return self.inner.usage

    @property
    def finished(self) -> bool:
        return self.stopped or self.inner.finished

    def _sent(self, frames: list[bytes]) -> list[bytes]:
        if frames:
            self.last_frame = time.monotonic()
        return frames

    def _release(self) -> list[bytes]:
        """Check the held text and encode what may be sent (the text, the fallback, or nothing)."""
        held, self.held = self.held + self.scanner.flush(), ""
        text, _ = self.guard.release(held)
        return self.inner.feed(ModelEvent("content", text)) if text else []

    def opening(self) -> list[bytes]:
        return self._sent(self.inner.opening())

    def feed(self, event: ModelEvent) -> list[bytes]:
        self.chars += len(event.text)
        frames: list[bytes] = []
        if event.kind == "content":
            if not self.stopped:
                self.held += self.scanner.feed(event.text)
                self.stopped = self.scanner.hit is not None
        elif event.kind == "tool_calls":
            frames = [*self._release(), *self.inner.feed(event)]
        elif event.kind != "thinking":  # "done" and anything else: the inner encoder's business
            frames = self.inner.feed(event)
        if not frames and time.monotonic() - self.last_frame >= HEARTBEAT_SECONDS:
            frames = [self.inner.heartbeat()]
        return self._sent(frames)

    def closing(self) -> list[bytes]:
        frames = self._release()
        if self.scanner.hit is not None:
            self.inner.stopped_by(self.scanner.hit, self.chars)  # type: ignore[attr-defined]
        return self._sent([*frames, *self.inner.closing()])

    def failure(self, error: Exception) -> list[bytes]:
        self.held = ""
        self.scanner.flush()
        return self._sent(self.inner.failure(error))

    def heartbeat(self) -> bytes:
        self.last_frame = time.monotonic()
        return self.inner.heartbeat()
