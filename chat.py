"""
chat.py -- a REPL over the harness, plus the instrumentation that makes it
worth reading.

The flags exist to make the invisible visible:

    --show-prompt   print the exact string handed to the model each step
    --think         show the reasoning block instead of hiding it
    --no-tools      take the tools away and watch it confidently guess

Try `--show-prompt` once. Seeing a one-line question arrive as a blob of
several thousand characters explains more about how these systems work than
any diagram.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import sandbox
from agent import Agent
from engine import DEFAULT_MODEL, OLLAMA_MODEL, load_engine, opens_think
from ui import BOLD, DIM, GREEN, RESET, YELLOW, Spinner, View, _fit, _sgr

BANNER = """\
 █████╗ ██╗   ██╗████████╗ ██████╗ ██╗  ██╗   ██╗ ██████╗██╗   ██╗███████╗
██╔══██╗██║   ██║╚══██╔══╝██╔═══██╗██║  ╚██╗ ██╔╝██╔════╝██║   ██║██╔════╝
███████║██║   ██║   ██║   ██║   ██║██║   ╚████╔╝ ██║     ██║   ██║███████╗
██╔══██║██║   ██║   ██║   ██║   ██║██║    ╚██╔╝  ██║     ██║   ██║╚════██║
██║  ██║╚██████╔╝   ██║   ╚██████╔╝███████╗██║   ╚██████╗╚██████╔╝███████║
╚═╝  ╚═╝ ╚═════╝    ╚═╝    ╚═════╝ ╚══════╝╚═╝    ╚═════╝ ╚═════╝ ╚══════╝
"""

TAGLINE = "PRE-RELEASE 0.1"

_RAMP = (99, 105, 111, 117, 123, 87)


def print_banner() -> None:
    for i, row in enumerate(BANNER.rstrip("\n").split("\n")):
        ramp = _sgr(f"38;5;{_RAMP[min(i, len(_RAMP) - 1)]}")
        print(f"{ramp}{row}{RESET}")
    print(f"  {DIM}{TAGLINE}{RESET}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="A tiny LLM agent harness.")
    ap.add_argument("prompt", nargs="*", help="one-shot question; omit for a REPL")
    ap.add_argument("--backend", choices=("auto", "mlx", "ollama"), default="auto",
                    help="where the model runs: MLX on Apple Silicon, Ollama elsewhere")
    ap.add_argument("--model", help=f"default {DEFAULT_MODEL} (mlx), {OLLAMA_MODEL} (ollama)")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, default=16)
    ap.add_argument("--show-prompt", action="store_true", help="print the rendered prompt")
    ap.add_argument("--think", action="store_true", help="show reasoning blocks")
    ap.add_argument("--no-tools", action="store_true", help="run without any tools")
    ap.add_argument("--image", default=sandbox.DEFAULT_IMAGE,
                    help="sandbox image; built by ./build-env.sh")
    ap.add_argument("--no-network", action="store_true",
                    help="seal the sandbox off from the internet")
    ap.add_argument("--sandbox-timeout", type=float, default=30.0)
    ap.add_argument("--no-sandbox", action="store_true", help="disable run_command")
    ap.add_argument("--stats", action="store_true", help="print tokens/sec per step")
    args = ap.parse_args()

    # A finally around the whole run removes the container on every way out
    # -- return, exception, Ctrl-C -- in one place. An atexit hook alone is
    # not enough: it reliably left the REPL's container running.
    try:
        return run(args)
    except KeyboardInterrupt:
        print()
        return 130
    finally:
        sandbox.shutdown()


def run(args: argparse.Namespace) -> int:
    if not args.prompt:
        print_banner()

    spinner = Spinner()
    with spinner.running("Loading the model…"):
        engine = load_engine(args.backend, args.model, temperature=args.temp,
                             top_p=args.top_p, max_tokens=args.max_tokens)
    print(f"{GREEN}✓{RESET} {engine.model_id} {DIM}({type(engine).__name__}){RESET}")
    agent = Agent(engine, max_steps=args.max_steps, use_tools=not args.no_tools,
                  command_timeout=args.sandbox_timeout)
    # Every prompt comes from the same template, so one probe tells us whether
    # generation will start inside an open <think> block.
    probe = engine.render([{"role": "user", "content": "."}])
    view = View(show_thinking=args.think, think_opened=opens_think(probe))

    # The sandbox is started eagerly so a broken setup is reported now,
    # rather than as a confusing tool error three steps into a task.
    if "run_command" in agent.tools and not args.no_sandbox:
        sandbox.configure(image=args.image,
                          timeout=args.sandbox_timeout,
                          allow_network=not args.no_network)
        try:
            with spinner.running("Starting sandbox…"):
                sandbox.get_sandbox().start()
            net = "no network" if args.no_network else "internet ON"
            print(f"{GREEN}✓{RESET} sandbox {args.image} "
                  f"{DIM}— {net}, root, writable, disposable{RESET}")
        except sandbox.SandboxError as e:
            print(f"{YELLOW}sandbox unavailable: {e}{RESET}")
            print(f"{YELLOW}run_command disabled; the other tools still work{RESET}")
            agent.tools.pop("run_command")
    else:
        agent.tools.pop("run_command", None)

    def turn(text: str) -> None:
        print()
        try:
            reply = agent.send(text, on_delta=view, on_event=view.on_event)
        finally:
            view.end()
        # A normal answer has already appeared, streamed token by token. The
        # line saying it stopped without one was never streamed, so it must
        # be printed here, or the turn ends on a bare prompt.
        if agent.gave_up:
            print(f"\n{YELLOW}{reply}{RESET}")
        elif agent.steps and agent.steps[-1].result.unclosed:
            # Written inside a reasoning block it never closed, so the view
            # took it for thinking and kept it off the screen.
            print(reply)
        elif not reply and agent.steps and agent.steps[-1].result.thinking:
            # Ran out of tokens mid-reasoning: there is no answer to show, and
            # without this line the turn would end on a blank.
            why = agent.steps[-1].result.finish_reason or "stopped"
            print(f"{YELLOW}(no answer: the model was still reasoning when it "
                  f"stopped ({why}). Try a larger --max-tokens.){RESET}")
        if args.show_prompt:
            for i, step in enumerate(agent.steps, 1):
                print(f"\n{YELLOW}--- prompt sent at step {i} "
                      f"({len(step.prompt)} chars) ---{RESET}")
                print(step.prompt)
                print(f"{YELLOW}--- end ---{RESET}")
        if args.stats:
            print()
            for i, step in enumerate(agent.steps, 1):
                r = step.result
                print(f"{DIM}step {i}: {r.prompt_tokens} prompt + "
                      f"{r.generation_tokens} generated @ {r.tokens_per_sec:.1f} tok/s "
                      f"({r.finish_reason or 'stop'}){RESET}")

    if args.prompt:
        turn(" ".join(args.prompt))
        return 0

    tools = ", ".join(agent.tools) or "(none)"
    print(f"{BOLD}tools:{RESET} {tools}")
    print(f"{DIM}/prompt /history /steps /tools /reset /wipe /quit{RESET}\n")

    while True:
        try:
            line = input(f"{BOLD}you ›{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue

        if line in ("/quit", "/exit"):
            return 0
        if line == "/reset":
            agent.reset()
            print(f"{DIM}history cleared{RESET}\n")
            continue
        if line == "/wipe":
            if "run_command" not in agent.tools:
                print(f"{DIM}no sandbox in this session{RESET}\n")
                continue
            try:
                with spinner.running("Rebuilding sandbox…"):
                    sandbox.get_sandbox().reset()
                print(f"{GREEN}✓{RESET} sandbox rebuilt {DIM}— nothing the agent "
                      f"did survives{RESET}\n")
            except sandbox.SandboxError as e:
                print(f"{YELLOW}{e}{RESET}\n")
            continue
        if line == "/tools":
            for name, t in agent.tools.items():
                req = ", ".join(t.parameters.get("required", [])) or "-"
                print(f"  {name:<14} {t.description}  {DIM}(required: {req}){RESET}")
            print()
            continue
        if line == "/history":
            for m in agent.messages:
                body = _fit(m.get("content") or "", 100)
                tc = m.get("tool_calls")
                extra = f" + tool_calls={[c['function']['name'] for c in tc]}" if tc else ""
                print(f"  {m['role']:<10} {body}{extra}")
            print()
            continue
        if line == "/prompt":
            if agent.steps:
                print(agent.steps[-1].prompt)
            else:
                print(f"{DIM}nothing sent yet{RESET}")
            print()
            continue
        if line == "/steps":
            for i, s in enumerate(agent.steps, 1):
                names = [c.name for c in s.calls] or ["(answered)"]
                print(f"  step {i}: {', '.join(names)}  "
                      f"{DIM}{s.result.generation_tokens} tok @ "
                      f"{s.result.tokens_per_sec:.1f}/s{RESET}")
            print()
            continue

        mark = len(agent.messages)
        try:
            turn(line)
        except KeyboardInterrupt:
            # Drop the half-finished turn, so the history never ends on a tool
            # call with no result or a question with no answer.
            del agent.messages[mark:]
            print(f"{DIM}interrupted — this turn was dropped from the "
                  f"history{RESET}")
        print()


if __name__ == "__main__":
    raise SystemExit(main())
