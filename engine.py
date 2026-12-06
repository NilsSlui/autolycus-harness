"""
Engine: the only file in this project that runs the model.

Everything above this layer is string manipulation. This layer does exactly
two jobs, and they are the entire interface a language model offers:

    render(messages, tools) -> str      a conversation becomes ONE string
    generate(prompt)        -> Result   that string becomes more string

The model is stateless. It does not remember your last turn. render() rebuilds
the whole conversation from scratch on every single call, which is why
"context" is just the length of this string and why long chats get slow and
expensive -- you are re-sending everything, every time.

Two backends do the generating, and nothing else differs between them:

    MLXEngine     on Apple Silicon, in-process (the default on a Mac)
    OllamaEngine  anywhere Ollama runs, e.g. a Linux box with an NVIDIA card

Both build the prompt with the same Hugging Face chat template, and Ollama is
sent that exact string in raw mode, so a run means the same thing on either.
"""

from __future__ import annotations

import copy
import json
import os
import platform
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

DEFAULT_MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
# The same model for Ollama, at 8 bits: about 5 GB, which leaves room on a
# 12 GB card for a long context. Its chat template is taken from DEFAULT_MODEL.
OLLAMA_MODEL = "qwen3.5:4b-q8_0"
# The markers in the model's raw output that the harness acts on.
THINK_START, THINK_END = "<think>", "</think>"
CALL_OPEN, CALL_CLOSE = "<tool_call>", "</tool_call>"


def opens_think(prompt: str) -> bool:
    """Did the chat template leave a <think> block open for the model to fill?"""
    return prompt.rstrip().endswith(THINK_START)


def _reasoning_end(raw: str) -> tuple[int, int] | None:
    """
    Where reasoning stops and where the answer starts, or None if it has not.

    Reasoning ends at </think> -- or at a tool call, whichever comes first.
    Qwen3.5 sometimes calls a tool straight from inside its reasoning and
    never closes the block (one run in three of "can you reach github.com on
    443?"). That call is still a call: treated as reasoning, it would be
    silently dropped and the turn would end with no answer.
    """
    end, call = raw.find(THINK_END), raw.find(CALL_OPEN)
    if call >= 0 and (end < 0 or call < end):
        return call, call
    if end >= 0:
        return end, end + len(THINK_END)
    return None


def thinking_closed(raw: str) -> bool:
    return _reasoning_end(raw) is not None


def split_thinking(raw: str, opened: bool) -> tuple[str, str]:
    """
    Split raw output into (reasoning, answer) at _reasoning_end().

    With no end yet, the output is ALL reasoning when the block is open (the
    template opened it, or the model did), and all answer for a model or
    template that does not think. Unfinished reasoning is never the answer:
    that would store it in the history.
    """
    bounds = _reasoning_end(raw)
    if bounds is None and not (opened or raw.lstrip().startswith(THINK_START)):
        return "", raw
    stop, start = bounds or (len(raw), len(raw))
    return raw[:stop].replace(THINK_START, "", 1), raw[start:]


# Small models fall into loops: counting "52198,52199,52200,..." through a
# port range, cycling "993 995 587 465 25 110 143 993 995 ...", or writing
# the same sentence again and again while reasoning. Each runs until the
# token limit, and all six of the cut-offs seen at 2048 tokens were one of
# these -- a bigger limit only makes them longer. So generation is watched
# for them and stopped.
#
# The thresholds were checked against every completion recorded on the box:
# they catch 45 of 50 cut-offs, mostly in the first half, and fire on 2 of
# 3,304 normal completions -- both commands spelling out a long number
# sequence by hand ("for i in 100 101 102 ... 255"), which is worth a nudge
# too. The 5 they miss are reasoning that goes in circles in different
# words each time, which no exact-repetition check can see.
_COUNT_RUN = 30        # numbers in a row with the same step: 1,2,3 or 10,20,30
_CYCLE_SPAN = 400      # characters of one chunk repeating back to back
_CYCLE_REPEATS = 8     # ...at least this many times
_SAME_LINE = 5         # the same line (30+ characters) this many times


def find_loop(text: str) -> str | None:
    """What loop `text` has fallen into, in a few words, or None."""
    tail = text[-1500:]

    nums = [int(n) for n in re.findall(r"\d+", tail[-600:])]
    run = best = 2
    for a, b, c in zip(nums, nums[1:], nums[2:]):
        run = run + 1 if b - a == c - b != 0 else 2
        best = max(best, run)
    if len(nums) >= _COUNT_RUN and best >= _COUNT_RUN:
        return "writing out a long number sequence"

    for period in range(3, 201):
        cycle = tail[-period:]
        if len(set(cycle)) < 3:         # "-----" or "= = =": a rule, not a loop
            continue
        reps = 1
        while tail[-(reps + 1) * period:-reps * period] == cycle:
            reps += 1
        if reps >= _CYCLE_REPEATS and reps * period >= _CYCLE_SPAN:
            return f"repeating {' '.join(cycle.split())[:40]!r} over and over"

    lines = Counter(l.strip() for l in text.splitlines() if len(l.strip()) >= 30)
    if lines:
        line, count = lines.most_common(1)[0]
        if count >= _SAME_LINE:
            return f"writing the same line {count} times: {line[:60]!r}"
    return None


@dataclass
class Result:
    """One model response, with the reasoning split out from the answer."""

    text: str = ""           # what the model said, after its reasoning
    thinking: str = ""       # what it muttered on the way there
    raw: str = ""            # exactly what it generated, both of the above
    unclosed: bool = False   # the answer was written inside unclosed reasoning
    looped: str | None = None    # the loop generation was stopped for, if any
    prompt_tokens: int = 0
    generation_tokens: int = 0
    tokens_per_sec: float = 0.0
    finish_reason: str = ""


class Engine:
    """
    Everything that does not depend on where the model runs. A backend sets
    self.tokenizer (for its chat template) and provides _stream().

    temperature flattens the distribution and top_p discards the unlikely
    tail: that is how a deterministic pile of probabilities becomes varied
    text. temperature=0 would make it fully greedy.
    """

    def __init__(self, model_id: str, temperature: float = 0.7,
                 top_p: float = 0.8, max_tokens: int = 2048) -> None:
        self.model_id = model_id
        self.temperature, self.top_p = temperature, top_p
        self.max_tokens = max_tokens

    def _stream(self, prompt: str) -> Iterator[Any]:
        """
        Yield chunks with .text, plus .prompt_tokens, .generation_tokens,
        .generation_tps and .finish_reason as far as they are known.
        """
        raise NotImplementedError

    # -- step 1: conversation -> string ------------------------------------

    def render(self, messages: Sequence[dict], tool_schemas: Sequence[dict] | None = None) -> str:
        """
        Apply the model's chat template.

        The template is shipped *with the weights* and is not optional: it
        encodes the exact control tokens the model was trained on
        (<|im_start|>, <|im_end|>, <think>, <tool_call>...). Hand-rolling this
        formatting is the single most common way to get mysteriously bad
        output from a local model.
        """
        return self.tokenizer.apply_chat_template(
            list(messages),
            tools=list(tool_schemas) if tool_schemas else None,
            tokenize=False,
            add_generation_prompt=True,
        )

    # -- step 2: string -> more string --------------------------------------

    def generate(
        self,
        prompt: str,
        on_delta: Callable[[str], None] | None = None,
        stop: Iterable[str] = (),
    ) -> Result:
        """
        Stream tokens until the model stops, a stop string appears, or we hit
        max_tokens.

        `stop` is a plain substring check on the accumulated answer. Real stop
        sequences are no cleverer than this -- we are watching the output go
        past and deciding to hang up early. Only the answer is checked (see
        split_thinking), so a stop string mentioned while reasoning does not
        cut the generation short.

        Generation also stops when it falls into a loop (see find_loop):
        finish_reason is then "loop", and `looped` says what it was doing.
        """
        stop = tuple(stop)
        opened = opens_think(prompt)
        raw = ""
        last = None
        hit: str | None = None
        looped: str | None = None
        checked = 0                 # how much of `raw` find_loop has seen

        stream = self._stream(prompt)
        try:
            for response in stream:
                raw += response.text
                last = response
                if on_delta:
                    on_delta(response.text)

                text = split_thinking(raw, opened)[1]
                hit = next((s for s in stop if s in text), None)
                if hit:
                    # `text` is a suffix of `raw`, so cut raw just after the hit.
                    answer_at = len(raw) - len(text)
                    raw = raw[: text.index(hit) + len(hit) + answer_at]
                    break
                # Every 100 characters is often enough: a loop is caught a
                # few hundred characters in, long before the token limit.
                if len(raw) - checked >= 100:
                    checked = len(raw)
                    looped = find_loop(raw)
                    if looped:
                        break
        finally:
            stream.close()          # hang up: Ollama stops generating too

        # Generation usually begins INSIDE a <think> block, because the chat
        # template pre-opens one. So everything before </think> -- or before a
        # tool call -- is reasoning, and only what follows is the answer.
        thinking, text = split_thinking(raw, opened)

        # The model ended its turn itself -- end-of-turn, not the token limit,
        # not a stop string -- without ever closing its reasoning. Qwen3.5
        # does this now and then on a final step, writing the answer straight
        # into the open <think> block. It is finished, so it is the answer:
        # treating it as unfinished reasoning threw complete answers away.
        finish = getattr(last, "finish_reason", "") or ""
        unclosed = bool(not text.strip() and thinking.strip()
                        and hit is None and finish == "stop")
        if unclosed:
            text, thinking = thinking, ""

        return Result(
            text=text.strip(),
            thinking=thinking.strip(),
            raw=raw,
            unclosed=unclosed,
            looped=looped,
            prompt_tokens=getattr(last, "prompt_tokens", 0) or 0,
            generation_tokens=getattr(last, "generation_tokens", 0) or 0,
            tokens_per_sec=getattr(last, "generation_tps", 0.0) or 0.0,
            finish_reason="loop" if looped else finish,
        )


class MLXEngine(Engine):
    """
    In-process on Apple Silicon. The default on a Mac.

    The model is still stateless and render() still rebuilds everything, but
    reading a prompt ("prefill") is what costs time, and within a turn each
    prompt is the previous one plus a tool call and its result. So the model's
    working memory after reading a prompt -- its KV cache -- is kept, and the
    next prompt only has the new part read. Six steps into a turn, at 10K
    tokens, that cut the wait for the first token from 69s to 16s here. A new
    turn still reads everything: the template drops the last turn's reasoning,
    so the prompt no longer starts with the old one. Ollama keeps a cache like
    this on its own side.

    Qwen3.5 makes this slightly awkward. Most of its layers are linear
    attention, which keeps a fixed-size running summary instead of one entry
    per token, and a summary cannot be rewound to an earlier token. So a
    snapshot is taken just before generation starts: the attention layers are
    rewound by trimming, the linear ones by restoring their copy.
    """

    def __init__(self, model_id: str = DEFAULT_MODEL, **settings) -> None:
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        super().__init__(model_id, **settings)
        # This reads ~3 GB of weights into unified memory. On an M1 it takes a
        # few seconds, and it is the only slow part of startup.
        self.model, self.tokenizer = load(model_id)
        self.sampler = make_sampler(temp=self.temperature, top_p=self.top_p)
        self._cache = make_prompt_cache(self.model)
        self._read: list[int] = []      # the tokens the snapshot has read
        self._snapshot: list[Any] = []  # per layer: a length, or a copy

    def _rewind(self) -> None:
        """Put the cache back to how it was when the snapshot was taken."""
        for i, saved in enumerate(self._snapshot):
            if isinstance(saved, int):
                layer = self._cache[i]
                layer.trim(layer.size() - saved)
            else:
                self._cache[i] = saved

    def _take_snapshot(self, tokens: list[int]) -> None:
        self._read = tokens
        self._snapshot = [c.size() if c.is_trimmable() else copy.deepcopy(c)
                          for c in self._cache]

    def _stream(self, prompt: str) -> Iterator[Any]:
        from mlx_lm import stream_generate
        from mlx_lm.models.cache import make_prompt_cache

        tokens = self.tokenizer.encode(prompt)
        known = len(self._read)
        if known and known < len(tokens) and tokens[:known] == self._read:
            self._rewind()
        else:                           # a new turn, say: read it all again
            self._cache, known = make_prompt_cache(self.model), 0
        # The restored copies are live now. If reading is interrupted, the
        # next call must start afresh rather than rewind to a half-read cache.
        self._read, self._snapshot = [], []

        def progress(done: int, total: int) -> None:
            # mlx_lm reads all but the last token, then generates from that
            # one: the moment to snapshot, before anything is generated.
            if done == total - 1:
                self._take_snapshot(tokens[:-1])

        for response in stream_generate(self.model, self.tokenizer, tokens[known:],
                                        max_tokens=self.max_tokens, sampler=self.sampler,
                                        prompt_cache=self._cache,
                                        prompt_progress_callback=progress):
            yield replace(response, prompt_tokens=len(tokens))


class OllamaEngine(Engine):
    """
    A model served by Ollama, sent the prompt in raw mode: Ollama applies no
    template of its own and generates from exactly the string render() built.

    The context window is set explicitly. Past it, Ollama silently drops the
    START of the prompt -- the system prompt and tool descriptions first --
    so a prompt that would not fit is refused instead.
    """

    # Ollama's Qwen3.5 model file sets its own sampler (top_k 20, presence
    # penalty 1.5), applied unless overridden. Switch every extra off, so it
    # samples as MLXEngine does -- temperature and top_p only -- and runs from
    # either backend were generated the same way.
    SAMPLING = {"top_k": 0, "min_p": 0.0, "presence_penalty": 0.0,
                "frequency_penalty": 0.0, "repeat_penalty": 1.0}

    def __init__(self, model_id: str = OLLAMA_MODEL, template_from: str = DEFAULT_MODEL,
                 num_ctx: int = 32768, **settings) -> None:
        from transformers import AutoTokenizer

        super().__init__(model_id, **settings)
        host = os.environ.get("OLLAMA_HOST", "localhost:11434")
        self.url = host if "://" in host else f"http://{host}"
        self.num_ctx = num_ctx
        # Only the tokenizer files: the chat template, and token counts.
        self.tokenizer = AutoTokenizer.from_pretrained(template_from)
        try:
            self._post("/api/show", {"model": model_id}).read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Ollama has no model {model_id!r}. Run: "
                               f"ollama pull {model_id}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Ollama is not answering at {self.url}: {e.reason}") from e

    def _post(self, path: str, body: dict):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=600)

    def _stream(self, prompt: str) -> Iterator[Any]:
        size = len(self.tokenizer.encode(prompt))
        if size + self.max_tokens > self.num_ctx:
            raise RuntimeError(f"prompt is {size} tokens; with {self.max_tokens} to "
                               f"generate it does not fit the {self.num_ctx}-token context")
        body = {"model": self.model_id, "prompt": prompt, "raw": True, "stream": True,
                "options": {**self.SAMPLING, "temperature": self.temperature,
                            "top_p": self.top_p, "num_predict": self.max_tokens,
                            "num_ctx": self.num_ctx}}
        with self._post("/api/generate", body) as resp:
            generated = 0
            for line in resp:
                msg = json.loads(line)
                if "error" in msg:
                    raise RuntimeError(f"Ollama: {msg['error']}")
                generated += 1
                done = msg.get("done", False)
                secs = msg.get("eval_duration", 0) / 1e9
                yield SimpleNamespace(
                    text=msg.get("response", ""),
                    prompt_tokens=msg.get("prompt_eval_count", size),
                    generation_tokens=msg.get("eval_count", generated),
                    generation_tps=msg.get("eval_count", 0) / secs if secs else 0.0,
                    finish_reason=msg.get("done_reason", "") if done else "",
                )


def load_engine(backend: str = "auto", model: str | None = None, **settings) -> Engine:
    """MLX on Apple Silicon, Ollama anywhere else, unless told otherwise."""
    if backend == "auto":
        apple = sys.platform == "darwin" and platform.machine() == "arm64"
        backend = "mlx" if apple else "ollama"
    if backend == "mlx":
        return MLXEngine(model or DEFAULT_MODEL, **settings)
    return OllamaEngine(model or OLLAMA_MODEL, **settings)

