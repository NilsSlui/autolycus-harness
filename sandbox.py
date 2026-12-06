"""
sandbox.py -- the only file that knows about containers.

Docker only, on purpose. It runs on macOS, Linux and Windows, it is what
everyone already has, and committing to one runtime means no abstraction
layer over several. (If you ever need Podman, its CLI is a
drop-in: set HARNESS_DOCKER=podman. Apple's `container` is not -- it lacks
--pids-limit and --security-opt, uses `list` instead of `ps`, and cannot
resolve DNS without an explicit --dns.)

Design goal: an environment with GNU tools and internet access where the agent
may do anything it likes, because nothing it does outlasts a reset.

That inverts the usual instinct. Locking the inside down (read-only rootfs,
non-root user) buys almost nothing once the container is disposable, and it
breaks ordinary work like `apt-get install`. So inside is permissive: root, a
writable filesystem, real GNU coreutils, a working network. The guarantee
comes from two things only:

  1. the container cannot reach your real machine, and
  2. reset() throws it away and builds a new one.

What is still capped is anything that could hurt the HOST rather than the
container: memory, CPUs, process count, and a per-command timeout. A fork bomb
should die inside its own box.
"""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

DOCKER = os.environ.get("HARNESS_DOCKER", "docker")
NAME_PREFIX = "tiny-harness-"     # + owning PID; see _reap_stale

# Built by ./build-env.sh from the Dockerfile: GNU coreutils, git, python3,
# a compiler, jq and ripgrep, plus the network tools (nmap, dig, ping, ...).
DEFAULT_IMAGE = "tiny-harness-env:latest"
BASE_IMAGE = "debian:stable-slim"        # the unbaked fallback
MAX_OUTPUT = 4000

# Marker used to smuggle the pipeline's per-stage exit codes back out of the
# container on stderr. See _WRAP below.
_PS_MARKER = "__HARNESS_PS__"

# `dd ... | tail` reports tail's exit code, so a failure upstream vanishes and
# the model is told exit 0. Rather than warn about that in a docstring, ask
# bash for the real story: PIPESTATUS holds one code per pipeline stage.
#
# Note the capture order. Any command run after a pipeline clobbers
# PIPESTATUS -- including a plain assignment -- so it has to be read first,
# and the overall exit code taken from its last element.
_WRAP = (
    "__CMD__\n"
    '__ps=("${PIPESTATUS[@]}")\n'
    "__n=${#__ps[@]}\n"
    "__rc=${__ps[$((__n-1))]}\n"
    "printf '" + _PS_MARKER + "%s\\n' \"${__ps[*]}\" >&2\n"
    'exit "$__rc"\n'
)


class SandboxError(RuntimeError):
    pass


def _daemon_trouble(probe: subprocess.CompletedProcess[str]) -> str:
    """Docker's own reason `docker info` failed, and what to do about it."""
    lines = (probe.stderr or probe.stdout or "").strip().splitlines()
    reason = lines[-1] if lines else f"exit {probe.returncode}"
    if "permission denied" in reason.lower():
        fix = ("This user may not use Docker. Add it to the docker group "
               "(sudo usermod -aG docker $USER), then start a NEW login: a "
               "process started before that never gets the group -- including "
               "a tmux server, so run `tmux kill-server` too.")
    elif sys.platform == "darwin":
        fix = "Start Docker Desktop (`open -a Docker`)."
    else:
        fix = "Start the daemon: sudo systemctl start docker"
    return f"`{DOCKER} info` failed: {reason}\n{fix}"


@dataclass
class Execution:
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    timed_out: bool = False
    duration: float = 0.0
    pipeline: list[int] | None = None   # one exit code per pipeline stage

    def laundered(self) -> list[tuple[int, int]]:
        """
        Stages that failed while the command as a whole reported success.

        141 is SIGPIPE, which is the normal and correct way for a producer to
        die when `head` closes the pipe early -- `yes | head -1` is not a bug.
        Flagging it would make this warning useless noise.
        """
        if not self.pipeline or self.exit_code != 0 or len(self.pipeline) < 2:
            return []
        return [(i + 1, c) for i, c in enumerate(self.pipeline[:-1])
                if c not in (0, 141)]

    def for_model(self) -> str:
        """
        What the model sees. The exit code is stated explicitly and always,
        because `exit 0` frequently means "the last thing in the pipeline was
        fine", not "what you asked for happened".
        """
        if self.timed_out:
            return f"[timed out after {self.duration:.1f}s] partial output:\n{self.stdout}"
        parts = [f"[exit {self.exit_code}]"]
        for stage, code in self.laundered():
            parts.append(
                f"[warning] this reported exit 0, but stage {stage} of the "
                f"pipeline exited {code}. The exit code of a pipeline is its "
                f"LAST command's, so an earlier failure was hidden. Do not "
                f"assume this command did what you intended."
            )
        if self.stdout.strip():
            parts.append(self.stdout.rstrip())
        if self.stderr.strip():
            parts.append(f"[stderr]\n{self.stderr.rstrip()}")
        if not self.stdout.strip() and not self.stderr.strip():
            parts.append("(no output)")
        return "\n".join(parts)


class Sandbox:
    """A single long-lived container. State persists until reset() or close()."""

    def __init__(
        self,
        image: str = DEFAULT_IMAGE,
        timeout: float = 30.0,
        allow_network: bool = True,      # the agent can reach the internet
        memory: str = "1g",
        cpus: str = "1",
    ) -> None:
        self.image = image
        self.timeout = timeout
        self.allow_network = allow_network
        self.memory = memory
        self.cpus = cpus
        self.name = f"{NAME_PREFIX}{os.getpid()}"
        self._started = False
        self._shell = "sh"      # upgraded to bash if present
        self._kill_inside = False   # the image has `timeout`; see _exec_in

    # -- the flags ---------------------------------------------------------

    def flags(self) -> list[str]:
        """
        Permissive inside, capped at the edges. Note what is NOT here: no
        --read-only and no --user, so the agent is root on a writable
        filesystem and apt-get works.
        """
        f = [
            # Conservative on purpose: Docker Desktop's VM here has only 1 CPU
            # and rejects `--cpus 2` outright rather than clamping it. Raise
            # these if your VM is bigger; speed is not the point of this box.
            "--memory", self.memory,
            "--cpus", self.cpus,
            # Caps limit damage to the HOST, not to the container.
            "--pids-limit", "512",
            "--ulimit", "nproc=512",
            "--ulimit", "nofile=1024",
            "--security-opt", "no-new-privileges",
            # PID 1 is `sleep infinity`, which never reaps children. Every
            # command killed by the timeout would otherwise linger as a zombie
            # and count against --pids-limit for the rest of the session.
            "--init",
        ]
        if not self.allow_network:
            f += ["--network", "none"]
        return f

    # -- lifecycle ---------------------------------------------------------

    @staticmethod
    def _assert_no_bind_mounts(argv: list[str]) -> None:
        """
        The one flag that undoes everything. Docker Desktop's VM can reach your
        real filesystem, so `-v /Users/you:/host` reads your home directory
        straight through an otherwise "isolated" container. Checked against the
        exact argv about to run, rather than trusted.
        """
        for arg in argv:
            if arg in ("-v", "--volume", "--mount") or arg.startswith(
                ("-v", "--volume=", "--mount=")
            ):
                raise SandboxError(
                    "refusing to start: a bind mount would expose the host filesystem"
                )

    def _image_present(self) -> bool:
        try:
            return self._docker("image", "inspect", self.image, timeout=60).returncode == 0
        except SandboxError:
            return True          # cannot tell; let `run` produce the real error

    def _reap_stale(self) -> None:
        """
        Containers are named after the owning PID. A kill -9 skips every
        cleanup path and leaks one, so clean up any whose owner is gone.
        """
        try:
            out = self._docker("ps", "-a", "--format", "{{.Names}}", timeout=30).stdout
        except SandboxError:
            return
        for name in out.split():
            if not name.startswith(NAME_PREFIX):
                continue
            pid = name.rsplit("-", 1)[-1]
            if not pid.isdigit() or int(pid) == os.getpid():
                continue
            try:
                os.kill(int(pid), 0)
            except ProcessLookupError:
                self._rm(name)
            except PermissionError:
                pass

    def _rm(self, name: str) -> None:
        # Always bounded: this runs on the way out, and an unbounded `rm -f`
        # during interpreter shutdown can wedge it for 90 seconds.
        with contextlib.suppress(SandboxError):
            self._docker("rm", "-f", name, timeout=30)

    def _docker(self, *args: str, timeout: float) -> subprocess.CompletedProcess[str]:
        """A docker call that can only fail as SandboxError, never a traceback."""
        try:
            return subprocess.run([DOCKER, *args], capture_output=True, text=True,
                                  timeout=timeout)
        except subprocess.TimeoutExpired:
            raise SandboxError(f"`{DOCKER} {args[0]}` did not answer within "
                               f"{timeout:.0f}s") from None
        except OSError as e:
            raise SandboxError(f"could not run {DOCKER}: {e}") from None

    def start(self) -> None:
        if self._started:
            return
        if not shutil.which(DOCKER):
            raise SandboxError(f"{DOCKER} is not installed")
        probe = self._docker("info", timeout=60)
        if probe.returncode != 0:
            raise SandboxError(_daemon_trouble(probe))
        self._reap_stale()
        # Only the baked image needs this check. It exists only locally, so
        # `docker run` would try to pull docker.io/library/tiny-harness-env and
        # fail with a confusing registry error. Any other image is a normal
        # registry image that `docker run` pulls by itself, so it is not
        # checked: refusing `--image alpine:latest` with advice to run
        # ./build-env.sh, which builds something else entirely, would be wrong.
        if self.image == DEFAULT_IMAGE and not self._image_present():
            raise SandboxError(
                f"image {self.image!r} is not built yet. Run:\n"
                f"    ./build-env.sh\n"
                f"or fall back to the plain base image:\n"
                f"    --image {BASE_IMAGE}"
            )
        self._rm(self.name)

        argv = ["run", "-d", "--name", self.name, *self.flags(),
                self.image, "sleep", "infinity"]
        self._assert_no_bind_mounts(argv)
        made = self._docker(*argv, timeout=300)
        if made.returncode != 0:
            raise SandboxError(f"could not start container: {clip(made.stderr.strip(), 300)}")
        self._started = True

        # Probe the image afresh: reset() may follow a configure() that changed
        # it. /work is created here rather than with --workdir so that any
        # registry image works, not only ours. PIPESTATUS is a bash feature;
        # dash and busybox ash lack it. `timeout` is how a runaway command is
        # killed INSIDE the container -- see run().
        self._shell, self._kill_inside = "sh", False
        found = self._exec_in(
            "mkdir -p /work; for c in bash timeout; do "
            "command -v $c >/dev/null && echo $c; done"
        ).stdout.split()
        if "bash" in found:
            self._shell = "bash"
        self._kill_inside = "timeout" in found

    def reset(self) -> None:
        """Throw the environment away and build a fresh one. The whole point."""
        self.close()
        self.start()

    def close(self) -> None:
        if self._started:
            self._rm(self.name)
            self._started = False

    # -- the one operation -------------------------------------------------

    def run(self, command: str) -> Execution:
        """Run a command in /work. The rootfs is writable, so it may go anywhere."""
        self.start()
        return self._exec_in(f"cd /work 2>/dev/null; {command}")

    def _exec_in(self, payload: str) -> Execution:
        """Raw exec, assuming the container is already up."""
        timeout = self.timeout
        began = time.monotonic()
        sent = payload
        if self._shell == "bash":
            sent = _WRAP.replace("__CMD__", payload, 1)
        # A timeout on the host side only kills the local `docker exec`
        # client; the command itself keeps running in the container and eats
        # its one CPU. So the deadline is enforced inside, by `timeout`, and
        # the host timeout is a looser backstop for images without it.
        inside = self._kill_inside
        kill = ["timeout", "-s", "KILL", str(max(1, math.ceil(timeout)))] if inside else []
        try:
            proc = subprocess.run(
                [DOCKER, "exec", self.name, *kill, self._shell, "-c", sent],
                capture_output=True, text=True,
                timeout=timeout + 10 if inside else timeout,
            )
        except subprocess.TimeoutExpired as e:
            partial = e.stdout or ""
            if isinstance(partial, bytes):
                partial = partial.decode(errors="replace")
            return Execution(stdout=clip(partial), timed_out=True,
                             exit_code=124, duration=time.monotonic() - began)
        duration = time.monotonic() - began
        # SIGKILL from `timeout` shows up as 137 (128 + 9).
        if inside and proc.returncode == 137 and duration >= timeout:
            return Execution(stdout=clip(proc.stdout), timed_out=True,
                             exit_code=124, duration=duration)
        # Pull the marker out of raw stderr BEFORE clipping, so a chatty
        # command cannot truncate away the pipeline report.
        stderr, pipeline = _take_pipestatus(proc.stderr)
        return Execution(
            stdout=clip(proc.stdout),
            stderr=clip(stderr),
            exit_code=proc.returncode,
            pipeline=pipeline,
            duration=duration,
        )


def _take_pipestatus(stderr: str) -> tuple[str, list[int] | None]:
    """Strip the marker line out of stderr and return the codes it carried."""
    if _PS_MARKER not in stderr:
        return stderr, None
    kept, codes = [], None
    for line in stderr.splitlines(keepends=True):
        if line.lstrip().startswith(_PS_MARKER):
            raw = line.strip()[len(_PS_MARKER):].split()
            if all(p.isdigit() for p in raw) and raw:
                codes = [int(p) for p in raw]
            continue
        kept.append(line)
    return "".join(kept), codes


def clip(text: str, limit: int = MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... (truncated, {len(text)} chars total)"


_ACTIVE: Sandbox | None = None


def configure(**kwargs) -> None:
    global _ACTIVE
    if _ACTIVE is not None:
        _ACTIVE.close()
    _ACTIVE = Sandbox(**kwargs)


def get_sandbox() -> Sandbox:
    global _ACTIVE
    if _ACTIVE is None:
        _ACTIVE = Sandbox()
    return _ACTIVE


def shutdown() -> None:
    global _ACTIVE
    if _ACTIVE is not None:
        _ACTIVE.close()
        _ACTIVE = None
