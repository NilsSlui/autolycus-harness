"""
Tools: the model's hands.

A "tool" is not a special AI construct. It is two things glued together:

  1. a plain Python function, and
  2. a JSON description of how to call it.

The description is injected into the prompt as text. The function is what we
run when the model writes out a request to call it by name. That is the whole
trick -- the model never executes anything, it only ever emits text asking us
to.
"""

from __future__ import annotations

import inspect
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

from sandbox import SandboxError, clip, get_sandbox

# File tools are confined to this directory so a confused model cannot wander
# into your home folder. Sandboxing is the harness's job, not the model's.
ROOT = Path(__file__).resolve().parent

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def schema(self) -> dict:
        """The OpenAI-style function shape that chat templates expect."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


REGISTRY: dict[str, Tool] = {}


def _param_doc(doc: str, name: str) -> str:
    """Pull 'name: description' out of an Args: block in the docstring."""
    m = re.search(rf"^\s*{re.escape(name)}:\s*(.+)$", doc, re.MULTILINE)
    return m.group(1).strip() if m else ""


_ToolFn = TypeVar("_ToolFn", bound=Callable[..., Any])


def tool(fn: _ToolFn) -> _ToolFn:
    """
    Decorator that turns a type-hinted function into a model-callable tool.

    The JSON Schema is derived from the signature and docstring, so the
    description the model sees can never drift from the code that runs.
    """
    doc = inspect.getdoc(fn) or ""
    summary = doc.split("\n\n")[0].replace("\n", " ").strip()

    # get_type_hints, not fn.__annotations__: with `from __future__ import
    # annotations` the latter holds the STRING 'int', which matches nothing
    # in _JSON_TYPES, so every parameter would be advertised as a string.
    hints = get_type_hints(fn)
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, p in inspect.signature(fn).parameters.items():
        jtype = _JSON_TYPES.get(hints.get(pname, str), "string")
        props[pname] = {"type": jtype, "description": _param_doc(doc, pname)}
        if p.default is inspect.Parameter.empty:
            required.append(pname)

    REGISTRY[fn.__name__] = Tool(
        name=fn.__name__,
        description=summary,
        parameters={"type": "object", "properties": props, "required": required},
        fn=fn,
    )
    return fn


# Control tokens and the tool-call markup are just TEXT until something
# interprets them. If a tool returns a file containing "<|im_end|>", the
# tokenizer encodes it as the real end-of-turn token (id 248046) and the model
# sees a forged turn boundary. If it returns "</tool_call>", our own parser
# chokes. Either way a file has gained control over the conversation, which is
# prompt injection by the plainest possible route.
#
# So the harness neutralises these on the way in. A zero-width space after the
# "<" keeps the text readable for a human while making it inert to both the
# tokenizer and the parser.
_ZWSP = "\u200b"
_DANGEROUS = re.compile(
    r"<\|(?=[^|>]*\|>)"                                        # <|im_end|> etc
    r"|</?(?=think>|tool_call>|tool_response>|function=|parameter=)"
)


def sanitize(text: str) -> str:
    """Make untrusted text unable to impersonate control tokens or markup."""
    return _DANGEROUS.sub(lambda m: m.group(0)[:1] + _ZWSP + m.group(0)[1:], text)


def _safe_path(path: str) -> Path:
    p = (ROOT / path).resolve()
    if not p.is_relative_to(ROOT):
        raise ValueError(f"path escapes the sandbox: {path}")
    return p


# --------------------------------------------------------------------------
# The actual tools. Add your own -- the decorator is all the wiring there is.
# --------------------------------------------------------------------------


@tool
def list_files(path: str = ".") -> str:
    """
    List the files and directories at a path inside the project.

    Args:
        path: directory to list, relative to the project root
    """
    p = _safe_path(path)
    if not p.is_dir():
        return f"not a directory: {path}"
    entries = sorted((e for e in p.iterdir() if not e.name.startswith(".")),
                     key=lambda e: (e.is_file(), e.name))
    if not entries:
        return "(empty directory)"
    return "\n".join(f"{'dir ' if e.is_dir() else 'file'}  {e.name}" for e in entries)


@tool
def read_file(path: str) -> str:
    """
    Read the contents of a text file inside the project.

    Args:
        path: file to read, relative to the project root
    """
    p = _safe_path(path)
    if not p.is_file():
        return f"no such file: {path}"
    return clip(p.read_text(encoding="utf-8", errors="replace"))


@tool
def current_time() -> str:
    """Return the current local date and time."""
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


@tool
def run_command(command: str) -> str:
    """
    Run a shell command inside a disposable Linux container with GNU coreutils
    and return its exit code and output. You are root, the whole filesystem is
    writable, and you have internet access, so you may install packages with
    apt-get or pip and fetch things with curl. Everything here is thrown away
    on reset and cannot touch the host machine. Working directory is /work.

    Args:
        command: shell command to run, e.g. "getent hosts github.com" or "curl -sI https://example.com"
    """
    try:
        box = get_sandbox()
        ex = box.run(command)
    except SandboxError as e:
        return f"error: sandbox unavailable: {e}"
    return ex.for_model()
