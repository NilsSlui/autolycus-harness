"""
ui.py -- what a turn looks like in the terminal.

Nothing here changes what the agent does; it only decides what you see. The
model's raw output is full of machinery -- a <think> block, <tool_call> XML --
which the harness acts on but nobody needs to read. So the terminal shows:

    ⠼ Thinking… 4s · ↓ 120 tokens        a spinner whenever nothing visible is
                                           happening, redrawn in place
    ● run_command  apt-get install cowsay  one entry per tool call: a spinner
      ⎿  exit 0 · 14.2s · 212 lines         while it runs, then a green or red
         Reading package lists...           dot and a short preview of the output
         … +209 lines

    The answer, with light Markdown.       **bold**, `code`, headings, bullets
                                           and fenced blocks

Piped output gets the same layout with no colour and no spinner. /steps,
/history and --show-prompt still show the raw material.
"""

from __future__ import annotations

import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from agent import AnswerForced, LoopStopped, StepStart, ToolCall, ToolResult, status
from engine import CALL_OPEN, THINK_START, split_thinking, thinking_closed

TTY = sys.stdout.isatty()


def _sgr(code: str) -> str:
    return f"\033[{code}m" if TTY else ""


DIM, BOLD, ITALIC = _sgr("2"), _sgr("1"), _sgr("3")
RED, GREEN, YELLOW, CYAN = _sgr("31"), _sgr("32"), _sgr("33"), _sgr("36")
RESET = _sgr("0")
CLEAR_LINE = "\r\033[K"          # back to column 0 and erase the line

PREVIEW_LINES = 4

# One lock for every write, so the spinner thread never draws into the middle
# of a line the main thread is printing.
_OUT = threading.Lock()


def _width() -> int:
    return shutil.get_terminal_size((80, 24)).columns


def _fit(text: str, room: int) -> str:
    """One line, at most `room` characters. Apply BEFORE adding colour."""
    text = text.expandtabs(4).replace("\n", " ")
    room = max(room, 10)
    return text if len(text) <= room else text[: room - 1] + "…"


class Spinner:
    """A single status line, redrawn in place by a background thread."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._halt = threading.Event()

    def start(self, label: str | Callable[[], str],
              detail: Callable[[], str] | None = None) -> None:
        """
        Show `label`, then the elapsed time, then `detail`. Either may be a
        callable, read every frame, so the line can show live state.
        """
        self.stop()
        if not TTY:
            return
        self._label, self._detail = label, detail
        self._began = time.monotonic()
        self._halt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @contextmanager
    def running(self, label: str) -> Iterator[None]:
        self.start(label)
        try:
            yield
        finally:
            self.stop()

    def _run(self) -> None:
        i = 0
        while True:
            frame = self.FRAMES[i % len(self.FRAMES)]
            secs = int(time.monotonic() - self._began)
            took = f"{secs}s" if secs < 60 else f"{secs // 60}m {secs % 60}s"
            label = self._label() if callable(self._label) else self._label
            detail = self._detail() if self._detail else ""
            with _OUT:
                if self._halt.is_set():
                    return
                sys.stdout.write(f"{CLEAR_LINE}{CYAN}{frame}{RESET} {label} "
                                 f"{DIM}{took}{detail}{RESET}")
                sys.stdout.flush()
            i += 1
            if self._halt.wait(0.08):
                return

    def stop(self) -> None:
        if self._thread is None:
            return
        self._halt.set()
        self._thread.join()
        self._thread = None
        with _OUT:
            sys.stdout.write(CLEAR_LINE)
            sys.stdout.flush()


class Markdown:
    """
    Just enough Markdown for a terminal, one complete line at a time.
    Fenced blocks are indented and left exactly as written -- ASCII art
    such as a cow depends on every space.
    """

    _BOLD = re.compile(r"\*\*(.+?)\*\*")
    _CODE = re.compile(r"`([^`]+)`")
    _HEAD = re.compile(r"^#{1,6}\s+(.*)")
    _BULLET = re.compile(r"^(\s*)[-*+]\s+")

    def __init__(self) -> None:
        self.in_code = False

    def render(self, line: str) -> str | None:
        """The styled line, or None for a line that should not be shown."""
        if line.lstrip().startswith("```"):
            self.in_code = not self.in_code
            return None
        if self.in_code:
            return "  " + line
        head = self._HEAD.match(line)
        if head:
            return f"{BOLD}{head.group(1)}{RESET}"
        line = self._BULLET.sub(r"\1• ", line)
        line = self._BOLD.sub(f"{BOLD}\\1{RESET}", line)
        return self._CODE.sub(f"{CYAN}\\1{RESET}", line)


def _call_args(call: ToolCall, room: int) -> str:
    """What a call is about, in one line: the lone argument, or k=v pairs."""
    if len(call.args) == 1:
        return _fit(" ".join(str(next(iter(call.args.values()))).split()), room)
    return _fit(", ".join(f"{k}={v!r}" for k, v in call.args.items()), room)


def summarize(res: ToolResult) -> tuple[list[str], list[str]]:
    """
    (notes, rows) for a tool result: warnings, then a status line and a short
    preview. Success, duration and the harness's own notes come from the
    ToolResult; only the output's first line is read, by agent.status().
    """
    notes = [n.split("\n")[0] for n in res.notes]
    outcome = status(res.output)
    body = res.output.partition("\n")[2] if outcome else res.output

    lines = []
    for line in body.splitlines():
        if line.startswith("[warning]"):
            # "...but stage 1 of the pipeline exited 1. The exit code..." --
            # the first sentence is the useful part.
            notes.append(line.removeprefix("[warning]").strip().split(". ")[0])
        elif line not in ("[stderr]", "(no output)"):
            lines.append(line)
    while lines and not lines[-1].strip():
        lines.pop()

    meta = [outcome] if outcome else []
    if res.duration >= 0.5:
        meta.append(f"{res.duration:.1f}s")
    if len(lines) > PREVIEW_LINES:
        meta.append(f"{len(lines)} lines")
    rows = [" · ".join(meta)] if meta else []
    rows += lines[:PREVIEW_LINES]
    if len(lines) > PREVIEW_LINES:
        rows.append(f"… +{len(lines) - PREVIEW_LINES} lines")
    return notes, rows or ["(no output)"]


class View:
    """
    Renders a turn: pass it to Agent.send() as on_delta, with its on_event
    method as on_event, and call end() once send() returns.
    """

    def __init__(self, show_thinking: bool, think_opened: bool) -> None:
        self.show_thinking = show_thinking
        self.think_opened = think_opened
        self.spinner = Spinner()
        self._last_blank = True
        self._reset()

    # -- output -------------------------------------------------------------

    def _line(self, text: str) -> None:
        """Print one line above the spinner, never two blank lines in a row."""
        blank = not text.strip()
        if blank and self._last_blank:
            return
        with _OUT:
            sys.stdout.write((CLEAR_LINE if TTY else "") + text + "\n")
            sys.stdout.flush()
        self._last_blank = blank

    def _gap(self) -> None:
        self._line("")

    # -- one generation -----------------------------------------------------

    def _reset(self) -> None:
        self.buf = ""
        self.tokens = 0
        self.shown = 0            # answer characters already printed
        self.thought = 0          # reasoning characters already printed
        self.phase = "Thinking…"
        self.md = Markdown()

    def _parts(self) -> tuple[str, str]:
        """(reasoning, visible answer) so far. The answer stops at a tool call."""
        if not self.think_opened and THINK_START.startswith(self.buf.lstrip()):
            return "", ""          # might be the start of a <think> block
        thinking, text = split_thinking(self.buf, self.think_opened)
        text, call, _ = text.lstrip().partition(CALL_OPEN)
        if call:
            self.phase = "Calling a tool…"
            return thinking, text
        if text.strip():
            self.phase = "Writing…"
        return thinking, text

    def _flush(self, text: str, upto: int, everything: bool,
               render: Callable[[str], str | None]) -> int:
        """
        Print the complete lines of text[upto:] -- or all of it, when
        `everything` -- and return the new high-water mark. Whole lines
        only, so a half-written "<tool_c" is never on screen.
        """
        new = text[upto:]
        if everything:
            new = new.rstrip()
            rows = new.split("\n") if new else []
            consumed = len(text) - upto
        elif "\n" in new:
            done = new[: new.rindex("\n") + 1]
            rows = done.split("\n")[:-1]     # one row per newline, blanks too
            consumed = len(done)
        else:
            return upto
        for row in rows:
            styled = render(row)
            if styled is not None:
                self._line(styled)
        return upto + consumed

    def _drain(self, final: bool = False) -> None:
        thinking, visible = self._parts()
        if self.show_thinking:
            complete = final or thinking_closed(self.buf)
            before = self.thought
            self.thought = self._flush(thinking.lstrip("\n"), self.thought, complete,
                                       lambda row: f"{DIM}{ITALIC}{row}{RESET}")
            if complete and self.thought > before:
                self._gap()
        self.shown = self._flush(visible, self.shown, final, self.md.render)

    def __call__(self, delta: str) -> None:
        self.buf += delta
        self.tokens += 1
        self._drain()

    def end(self) -> None:
        """Flush what is left of the current generation and clear the spinner."""
        self.spinner.stop()
        self._drain(final=True)

    # -- events ---------------------------------------------------------------

    def on_event(self, obj: StepStart | ToolCall | ToolResult | LoopStopped
                 | AnswerForced) -> None:
        width = _width()
        if isinstance(obj, StepStart):
            self._reset()
            self.spinner.start(lambda: self.phase,
                               lambda: f" · ↓ {self.tokens} tokens" if self.tokens else "")
        elif isinstance(obj, ToolCall):
            self.end()
            self._gap()
            # The spinner frame stands in for the ● until the result is in.
            self.spinner.start(self._label(obj, width))
        elif isinstance(obj, ToolResult):
            self.spinner.stop()
            notes, rows = summarize(obj)
            dot = RED if obj.failed else GREEN
            self._line(f"{dot}●{RESET} {self._label(obj.call, width)}")
            room = width - 6
            for note in notes:
                self._line(f"  {YELLOW}⚠ {_fit(note, room)}{RESET}")
            for i, row in enumerate(rows):
                lead = "  ⎿  " if i == 0 else "     "
                tint = RED if (i == 0 and obj.failed) else DIM
                self._line(f"{DIM}{lead}{RESET}{tint}{_fit(row, room)}{RESET}")
            self._gap()
        elif isinstance(obj, LoopStopped):
            self.end()
            self._gap()
            self._line(f"{YELLOW}●{RESET} {BOLD}harness{RESET}  stopped a loop: "
                       f"{_fit(obj.what, width - 30)}")
            self._gap()
        elif isinstance(obj, AnswerForced):
            self.end()
            self._gap()
            self._line(f"{YELLOW}●{RESET} {BOLD}harness{RESET}  out of steps after "
                       f"{obj.steps}: told it to answer with what it has")
            self._gap()

    @staticmethod
    def _label(call: ToolCall, width: int) -> str:
        return f"{BOLD}{call.name}{RESET}  {_call_args(call, width - len(call.name) - 16)}"
