# autolycus-harness

**A local AI agent for network reconnaissance.** Ask a question in plain
English, and a 4B model running on your own machine finds the answer with real
tools (`nmap`, `dig`, `traceroute`, `curl`) inside a throwaway container.

A small harness for network reconnaissance, built around **Qwen3.5-4B**. The
model has full root access to a disposable container running a ~600 MB Debian
image, which resets every session. The model runs with MLX on Apple Silicon or
with Ollama anywhere else. The harness is about 1,900 lines of Python, written
to be read; [`FINDINGS.md`](FINDINGS.md) explains what was measured to get it
there.

It is named after Autolycus, a Greek myth about someone who could take anything
and leave no trace: the agent may do whatever it likes in its container, and
`/wipe` makes it as if none of it happened.

## Highlights

Each change to the agent loop was tested on its own
against 48 network questions (96 runs per change), and what made no difference
was removed.

- Putting the model's reasoning back into the conversation, the way its chat
  template expects, raised clean runs from 77% to 98%.
- One sentence in the system prompt about the 30-second command limit cut
  timeouts by almost two thirds; a hint after each timeout added nothing.
- Loop detection catches 45 of 50 runaway generations and fires on 2 of 3,304
  normal ones. Every stopped run recovered to an answer.
- Most of an earlier harness's guardrails, from repeat warnings to timeout
  hints, were removed together, and nothing measurable changed.

**Contained by design.**

- The agent is root in its container and may break anything; the limits
  sit at the edges: memory, CPU, process count, and a per-command timeout 
  enforced inside the container, where killing a command actually stops it.
- The sandbox refuses to start if any flag would mount the host filesystem,
  the one setting that would let the container read your files.
- Tool output is sanitised before the model reads it, so a web page or file
  cannot forge the model's control tokens or a tool call: prompt injection
  by its plainest route.
- A pipeline that reports success while an earlier stage failed is flagged to
  the model, so `exit 0` is never taken as proof.

**Runs locally.** Qwen3.5-4B runs in MLX on Apple Silicon, or in Ollama
elsewhere with the exact same prompt. Keeping the model's cache between steps
cut the wait for the first token from 69 s to 16 s six steps into a turn.

## Setup

You need Python 3.11 or newer and Docker. On Linux, your user must be in the
`docker` group.

**On a Mac with Apple Silicon**, the model runs in-process. The 4-bit weights
(3 GB) download from Hugging Face the first time you run it:

```bash
python3 -m venv .venv && ./.venv/bin/pip install mlx-lm
```

**Anywhere else**, install [Ollama](https://ollama.com), then:

```bash
ollama pull qwen3.5:4b-q8_0
```

```bash
python3 -m venv .venv && ./.venv/bin/pip install transformers jinja2
```

Then build the container the agent works in (`tiny-harness-env:latest`, about
600 MB):

```bash
./build-env.sh
```

## Usage

Start a conversation:

```bash
./.venv/bin/python chat.py
```

Or ask one question and exit:

```bash
./.venv/bin/python chat.py "Which ports are open on scanme.nmap.org?"
```

**Only scan hosts and networks you are allowed to scan.**

### Commands

| Command | What it does |
|---|---|
| `/reset` | Clear the conversation |
| `/wipe` | Throw the container away and start a fresh one |
| `/tools` | List the tools the model can call |
| `/steps` | Show the steps of the last answer |
| `/history` | Show the conversation so far, one line per message |
| `/prompt` | Print the exact prompt last sent to the model |
| `/quit` | Exit |

### Options

| Option | Default | What it does |
|---|---|---|
| `--backend` | `auto` | `mlx`, `ollama`, or `auto` (MLX on Apple Silicon, Ollama elsewhere) |
| `--model` | Qwen3.5-4B | A different model |
| `--temp`, `--top-p` | 0.7, 0.8 | Sampling settings |
| `--max-tokens` | 2048 | Tokens the model may generate per step |
| `--max-steps` | 16 | Commands it may run before it must answer |
| `--sandbox-timeout` | 30 | Seconds before a command is killed |
| `--no-network` | off | Cut the container off from the internet |
| `--image` | `tiny-harness-env:latest` | Run commands in a different image, e.g. `debian:stable-slim` |
| `--no-sandbox` | off | Run without the container and `run_command` |
| `--no-tools` | off | Run without any tools |
| `--think` | off | Show the model's reasoning |
| `--show-prompt` | off | Print every prompt sent to the model |
| `--stats` | off | Print token counts and speed per step |

## What it can reach

The model has four tools:

- **`run_command`** runs a shell command in the container. The agent is root
  there and may install or break anything; `/wipe` undoes all of it. The
  container cannot see your files, and is removed when you exit.
- **`read_file`** and **`list_files`** run on **your machine**, limited to
  this project's directory by a simple path check.
- **`current_time`** tells the time.

The container has internet access unless you pass `--no-network`, so commands
can download and run code from the internet and make requests from your IP
address.

It does not see your local network the way your computer does. It sits behind
NAT on Docker's own network, so it cannot discover the MAC addresses or
vendors of devices on your LAN: `arp` and similar tools see only Docker's
gateway. Whether a ping or TCP connection reaches a LAN device through the NAT
has not been tested.

## License

MIT
