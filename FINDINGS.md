# Findings

What we learned building this harness around Qwen3.5-4B and improving it by
measurement. Each point is something we saw happen, not something we assumed.

## How it was measured

- **The questions** are network-discovery questions about hosts on a network
  the author controls: which ports are open, what a PTR record says, whether
  a certificate is valid, which networks a traceroute passes through. 240
  were asked twice each; from those runs a **test set of 48 questions** was
  picked, mostly ones that passed once and failed once, the most sensitive
  to a change.
- **Each harness change was measured on its own**, 2 runs per question (96
  runs), on an RTX 3060 with the 8-bit model in Ollama, sampled the same way
  as the 4-bit MLX model on a Mac.
- **The checks are automatic and need no right answers.** A run is *clean*
  if it answered, closed its reasoning, was not cut off, and stated no IP
  address that no command returned. They count failures a harness can fix.
  They do not catch an answer that is confident and wrong.
- **Noise is a few points.** Two runs of the same harness came out 12
  questions better and 11 worse on "clean", so only big moves count.
  Comparing question by question against the previous change cancels some
  of it.

## The results

Each row adds one change to the row above (the last row removes things).

| Change | Answered | Clean | Unclosed | Cut off | Gave up | Told to answer | Invented IP | Steps | Timeouts | Failed cmds |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline, 1,024 tokens | 91% | 70% | 18% | 9% | 0% | – | 4% | 5.3 | 0.40 | 1.2 |
| 2,048 tokens | 91% | 67% | 20% | 6% | 3% | – | 5% | 5.3 | 0.42 | 1.5 |
| Loop detection | 95% | 72% | 18% | 1% | 4% | – | 7% | 5.8 | 0.52 | 1.6 |
| 30-second limit in the prompt | 96% | 80% | 14% | 0% | 4% | – | 4% | 6.2 | 0.19 | 1.7 |
| Forced answer when out of steps | 99% | 77% | 20% | 1% | 0% | 2% | 3% | 5.5 | 0.11 | 1.4 |
| Reasoning kept in the history | 100% | 98% | 0% | 0% | 0% | 26% | 2% | 9.9 | 0.39 | 2.6 |
| Word-based repeat warning | 99% | 93% | 0% | 1% | 0% | 29% | 6% | 9.8 | 0.36 | 2.8 |
| Halfway note | 99% | 97% | 0% | 1% | 0% | 12% | 2% | 8.0 | 0.27 | 2.3 |
| **Minimal harness (this repo)** | **99%** | **94%** | **0%** | **0%** | **1%** | **10%** | **5%** | **8.3** | **0.29** | **2.2** |

Steps, timeouts and failed commands are per run. "Unclosed" is an answer
written inside a `<think>` block the model never closed.

## What the measurements taught

- **Matching training beat instructing.** The biggest gain by far (clean
  77% to 98%) came from putting each step's reasoning back in the history,
  the way Qwen3.5's chat template expects. Without it, earlier steps rendered
  as empty `<think></think>` blocks and the model copied them: after 1-3 tool
  steps 3-7% of answers skipped the reasoning, after 6 or more 38%. When the
  model does something odd, check first whether the harness is showing it
  something unlike its training.
- **That gain had a cost.** With its reasoning in view, nearly every step
  ended "Let me try ...", and the model followed the chain: steps rose from
  5.5 to 9.9, and a quarter of runs used all 16. A single note halfway
  through ("if what you have already answers the question, answer now") cut
  that to 12%: of the runs that reached step 8, half answered right after
  it, against an eighth without it.
- **A sentence in the system prompt beat per-case advice.** Stating the
  30-second command limit, with examples of what fits, cut timeouts by
  almost two thirds. A tailored hint after each timed-out command added
  nothing measurable. Tool descriptions carry less weight than the system
  prompt: with "the container cannot see your LAN" in `run_command`'s
  description instead, the model scanned Docker's bridge and called it the
  home network.
- **Forcing an answer is better than giving up.** Runs that used all their
  steps often had the answer in hand and never wrote it. One more step, told
  it cannot run commands and must say what it found and what is still
  unknown, ended that; the forced answers read honest.
- **More tokens did not help; stopping loops did.** Doubling the token limit
  barely moved cut-offs: every remaining one was a repetition loop (port
  numbers written out one by one, the same sentence again and again).
  Stopping the loop and saying why ("use ranges instead") fixed them, and
  every stopped run recovered to an answer.
- **Most guardrails were dead weight.** Repeat and near-duplicate warnings,
  timeout hints, a "verify your change" nudge, a steps-left warning and a
  long give-up report were removed together, and nothing moved. Repeated
  commands even fell slightly without the warnings against them. A
  character-similarity duplicate check was worse than useless: it fired up to 80
  times a measurement, almost always on a sensible next step (`http://` ->
  `https://`, `ping -s 1500` -> `-s 1472`), telling the model to "try a
  different approach".
- **Check the metric, not just the model.** Timeouts read as zero for four
  measurements because a harness note in front of `[timed out` hid it from
  the count. A run fingerprint never matched because it hashed the prompt
  template before filling it in.

## The model's habits

- **It answers from memory when it should look,** and adds confident, wrong
  context: "140.82.0.0/16 belongs to Google" (it is GitHub's), Cloudflare and
  CloudFront ranges mixed up, an ASN given for the wrong carrier, a public
  range described as "RFC 1918 documentation space". This is now the main
  failure the automatic checks see, and it comes and goes between runs
  (2-7%).
- **It misreads tool output.** `nc -u` exits 0 even when nothing answers;
  the model took that as "yes, it answers NTP". It read a failed
  `ping -s 1500` (1528 bytes on the wire) as an MTU problem although its own
  `-s 1472 -M do` had passed. It probed SNMP with `dig`.
- **It reaches for scans that cannot finish:** full 65,535-port `nmap`
  scans, `-sV` on everything, `ping` without a count. Telling it the limit
  fixes most of it.
- **It writes tool calls from inside its reasoning,** sometimes without
  closing `</think>`. The engine treats a tool call as the end of reasoning;
  before that, those calls were silently dropped.
- **It guesses package names wrong** (`apt-get install ping` does not exist;
  `iputils-ping` does). Baking the usual network tools into the image, and
  listing them in the system prompt, ended the install detours.
- **Without tools it can reason itself into the ground.** With `--no-tools`
  the system prompt's instructions about `run_command` confuse it, and it
  can spend its whole token budget deliberating.

## The sandbox and the backends

- **The container cannot see your LAN at the link layer.** It sits behind
  NAT on Docker's bridge: `arp -a` shows only Docker's gateway. Routed
  traffic (ping, TCP, DNS, HTTP) gets out fine.
- **Timeouts must be enforced inside the container.** Killing `docker exec`
  leaves the command running; `timeout -s KILL` inside, plus `--init` so
  killed processes are reaped.
- **Ollama can serve the same prompt as MLX.** The engine builds the prompt
  with the Hugging Face chat template and sends it in Ollama's raw mode:
  both sides counted the same 836 tokens on a test prompt. Ollama's Qwen3.5
  model file adds `top_k 20` and `presence_penalty 1.5` unless overridden,
  so the engine switches every extra off.
- **Ollama silently drops the start of a too-long prompt,** the system
  prompt first, so the engine refuses prompts that would not fit.
- **An RTX 3060 is about three times faster than an M-series Mac here:**
  about 60 tokens a second at 8-bit, against about 19 at 4-bit in MLX.

## What is left

- **Confident but wrong answers.** The automatic checks are near their
  ceiling: what remains are answers like the MTU misreading above, which
  pass every check. Measuring them needs questions with known answers, for
  example a lab of containers set up on purpose.
- **Structured answers are taken for loops.** Asked for a JSON summary, the
  model wrote one entry per port, and the loop detector cut it as
  repetition. JSON and tables legitimately repeat.
- **Answering from memory** might yield to a rule in the system prompt
  (state only what a command showed) or, more likely for a 4B model, to
  tools that look things up (`whois` on each hop rather than recalling
  ASNs).
