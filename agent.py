"""
Agent: the loop. This is the harness proper.

    for each step, up to max_steps:
        prompt = render(history)         # conversation -> one string
        out    = generate(prompt)        # string -> more string
        calls  = parse_tool_calls(out)   # did it ask for a tool?
        if not calls:
            return out                   # no  -> that is the answer
        for c in calls:
            history.append(run(c))       # yes -> run it, append the result
    then one more step, told to answer

There is no hidden state and no persistent connection to the model: the
model's only power is to emit text in a shape we have agreed to act on.

Beyond that loop it keeps four things, each measured on a test set of
network questions (see FINDINGS.md):

- the model's reasoning in the history, as its chat template expects:
  without it 20% of answers were written inside an unclosed <think>;
- a stop for generation stuck in a loop (the engine detects it), with a note
  saying why: without it 6% of runs were cut off at the token limit;
- halfway through the steps, a note to answer if it already can: without
  it 29% of runs used every step, often with the answer in hand;
- after the last step, one more that must answer: without it 4% of runs
  ended with no answer at all.

The 30-second command limit is stated in the system prompt, which cut the
timeouts by two thirds. An earlier, 590-line harness also warned about
repeated and reworded commands, added a hint to each timed-out command,
asked the model to verify changes, warned two steps before the end and
wrote a long give-up report. Measured against this one, none of that made a
difference, so it went.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from engine import CALL_CLOSE, CALL_OPEN, Engine, Result
from tools import REGISTRY, Tool, sanitize

SYSTEM = (
    "You are a network discovery assistant running on a local model. Most "
    "requests are about networks: which hosts are up, which ports are open and "
    "what services answer on them, DNS, routes and interfaces, and whether one "
    "thing can reach another. Find out by running commands with run_command "
    "instead of guessing, then answer the user directly from the output. "
    # What the container can see goes HERE, not in run_command's description:
    # moved there, the 4B model scanned Docker's bridge and reported it as the
    # user's home network. See FINDINGS.md.
    "run_command runs in a disposable Debian container behind NAT on Docker's "
    "bridge network. Routed traffic such as ping, TCP and UDP connections, DNS "
    "and HTTP goes out through that NAT, but link-layer discovery (ARP, "
    "broadcast, mDNS) only sees the container's own network. The MAC "
    "addresses and vendors of devices on the user's LAN cannot be found from "
    "here; say so rather than presenting the container's neighbours as the "
    "user's network. The usual network tools are installed (nmap, ping, dig, "
    "ip, ss, traceroute, mtr, nc, socat, whois, tcpdump, openssl); install "
    "anything else you need with apt-get. "
    "Every command is killed after {timeout} seconds, so choose commands that "
    "finish in time: scan the ports you need (nmap -p 22,80,443) or nmap "
    "--top-ports 100, never all 65535 ports; run -sV or scripts only on ports "
    "you already found open; give ping a count (ping -c 4) and give nc and "
    "curl a timeout (nc -w 2, curl --max-time 10). "
    "Only scan the hosts and networks the user has asked about. "
    "Keep answers short: the hosts, ports and services you found, and how "
    "sure you are."
)

LOOP_NOTE = (
    "[harness] Your last reply was cut off because it got stuck {what}. Do not "
    "write out long lists of numbers or repeat yourself: use ranges instead "
    "(nmap -p 1-1024, nmap --top-ports 100, seq 100 255), and if an approach "
    "is not working, try a different one or answer with what you have."
)
HALFWAY_NOTE = (
    "You have used {used} of your {steps} steps. Before running anything "
    "else, look back at what the commands so far showed. If that already "
    "answers the question, answer now instead of trying more variations. "
    "Only run another command for something the answer still needs."
)
ANSWER_NOTE = (
    "[harness] You have used all {steps} steps and cannot run any more "
    "commands. Answer the user now from what the commands above showed. If "
    "that is not enough to be sure, say what you found, what is still "
    "unknown, and what you would run next."
)


def system_prompt(timeout: float) -> str:
    return SYSTEM.format(timeout=f"{timeout:g}")


# Qwen3.5 does NOT emit JSON tool calls. It emits this:
#
#   <tool_call>
#   <function=run_command>
#   <parameter=command>
#   nmap -p 22,80 10.0.0.1
#   </parameter>
#   </function>
#   </tool_call>
#
# Values are raw text and may span lines, so we capture lazily and strip.
_CALL_RE = re.compile(rf"{re.escape(CALL_OPEN)}\s*(.*?)\s*{re.escape(CALL_CLOSE)}", re.DOTALL)
_FUNC_RE = re.compile(r"<function=([^>\s]+)\s*>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>\s*(.*?)\s*</parameter>", re.DOTALL)


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class ToolResult:
    call: ToolCall
    output: str                 # what the tool returned
    notes: list[str]            # harness notes put in front of it
    failed: bool
    duration: float

    def for_model(self) -> str:
        return "".join(f"[harness] {n}\n\n" for n in self.notes) + self.output


# What send() reports to on_event, besides each ToolCall and ToolResult.

@dataclass
class StepStart:
    """A new pass through the loop: the model is about to generate."""
    number: int


@dataclass
class LoopStopped:
    """Generation fell into a loop and was stopped; the model was told why."""
    what: str


@dataclass
class AnswerForced:
    """The steps ran out; the model was told to answer with what it has."""
    steps: int


@dataclass
class Step:
    """One pass through the loop, kept so you can inspect what happened."""
    prompt: str
    result: Result
    calls: list[ToolCall] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)


def _coerce(value: str, jtype: str):
    """
    The XML format has no types -- every value arrives as a string. The tool's
    own JSON Schema is the authority on what it should be.
    """
    v = value.strip()
    if jtype == "string":
        return v
    try:
        if jtype == "integer":
            return int(v)
        if jtype == "number":
            return float(v)
        if jtype == "boolean":
            return v.lower() in ("true", "1", "yes")
        return json.loads(v)          # object / array
    except (ValueError, json.JSONDecodeError):
        return v                       # malformed: hand it over as text


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Pull every well-formed tool call out of the model's raw output."""
    calls: list[ToolCall] = []
    for block in _CALL_RE.findall(text):
        for name, body in _FUNC_RE.findall(block):
            spec: Tool | None = REGISTRY.get(name)
            props = (spec.parameters.get("properties", {}) if spec else {})
            args = {
                key: _coerce(raw, props.get(key, {}).get("type", "string"))
                for key, raw in _PARAM_RE.findall(body)
            }
            calls.append(ToolCall(name=name, args=args))
    return calls


def strip_calls(text: str) -> str:
    """The prose the model wrote before reaching for a tool."""
    return text.split(CALL_OPEN)[0].strip()


def status(output: str) -> str | None:
    """
    The outcome a tool's output leads with -- "exit N", "timed out" or the
    error text -- or None. The one reader of the format that
    Execution.for_model and run_tool write.
    """
    first = output.partition("\n")[0]
    if re.fullmatch(r"\[exit \d+\]", first):
        return first[1:-1]
    if first.startswith("[timed out"):
        return "timed out"
    if first.startswith("error:"):
        return first.removeprefix("error:").strip()
    return None


def _failed(out: str) -> bool:
    return status(out) not in (None, "exit 0")


class Agent:
    def __init__(self, engine: Engine, max_steps: int = 16, use_tools: bool = True,
                 command_timeout: float = 30.0) -> None:
        self.engine = engine
        self.max_steps = max_steps
        self.tools = dict(REGISTRY) if use_tools else {}
        self.messages: list[dict] = [{"role": "system",
                                      "content": system_prompt(command_timeout)}]
        self._begin_turn()

    def _begin_turn(self) -> None:
        self.steps: list[Step] = []    # what happened in the last send()
        self.gave_up = False           # it ended the turn without an answer

    def reset(self) -> None:
        """Forget the conversation, keeping only the system prompt."""
        del self.messages[1:]
        self._begin_turn()

    @property
    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def run_tool(self, call: ToolCall) -> ToolResult:
        """
        Run a call. Every failure becomes text for the model, never an
        exception: a harness that crashes on a bad call is one the model can
        never recover from.
        """
        began = time.monotonic()
        spec = self.tools.get(call.name)
        if spec is None:
            out = f"error: no such tool {call.name!r}. Available: {', '.join(self.tools)}"
        else:
            try:
                out = sanitize(str(spec.fn(**call.args)))
            except TypeError as e:
                out = f"error: wrong arguments for {call.name}: {e}"
            except Exception as e:
                out = f"error: {type(e).__name__}: {e}"
        return ToolResult(call, out, [], _failed(out), time.monotonic() - began)

    def send(self, user_text: str, on_delta=None, on_event=None) -> str:
        """
        Run the loop until the model answers without asking for a tool.

        on_delta(text) receives every generated chunk; on_event(obj) receives a
        StepStart, ToolCall, ToolResult, LoopStopped or AnswerForced as each
        happens.
        """
        self.messages.append({"role": "user", "content": user_text})
        self._begin_turn()
        emit = on_event or (lambda obj: None)

        for step_no in range(1, self.max_steps + 2):
            last = step_no > self.max_steps
            if last:
                self.messages.append({"role": "user",
                                      "content": ANSWER_NOTE.format(steps=self.max_steps)})
                emit(AnswerForced(self.max_steps))
            emit(StepStart(step_no))
            prompt = self.engine.render(self.messages, self.schemas)
            # Stop the moment a call is complete: what follows is not needed.
            result = self.engine.generate(prompt, on_delta=on_delta, stop=(CALL_CLOSE,))
            calls = [] if result.looped else parse_tool_calls(result.text)
            step = Step(prompt=prompt, result=result, calls=calls)
            self.steps.append(step)

            if result.looped and not last:
                # Its output is no use, often a half-written call: drop it and
                # say why. Each loop costs a step, so the limit bounds them.
                self.messages.append({"role": "assistant", "content": ""})
                self.messages.append({"role": "user",
                                      "content": LOOP_NOTE.format(what=result.looped)})
                emit(LoopStopped(result.looped))
                continue
            if result.looped or (calls and last):
                self.gave_up = True
                why = f"got stuck {result.looped}" if result.looped else "asked for a command"
                return f"(stopped: out of steps, and it {why} instead of answering)"
            if not calls:
                self.messages.append({"role": "assistant", "content": result.text,
                                      "reasoning_content": result.thinking})
                return result.text

            # Structured tool_calls, so the template renders them as in
            # training; and the reasoning, which it shows for every step
            # since the question.
            self.messages.append({
                "role": "assistant",
                "content": strip_calls(result.text),
                "reasoning_content": result.thinking,
                "tool_calls": [{"type": "function",
                                "function": {"name": c.name, "arguments": c.args}}
                               for c in calls],
            })
            for call in calls:
                emit(call)
                res = self.run_tool(call)
                if call is calls[-1] and step_no == self.max_steps // 2:
                    res.notes.append(HALFWAY_NOTE.format(used=step_no, steps=self.max_steps))
                step.results.append(res)
                self.messages.append({"role": "tool", "content": res.for_model()})
                emit(res)

        raise AssertionError("not reached: the last step always returns")
