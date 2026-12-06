# The agent's environment, baked once.
#
# Everything the agent is likely to reach for is installed at BUILD time, so
# it does not spend tool calls installing basics, and so the box is still
# capable when run sealed with --no-network (no network at all, no apt).
FROM debian:stable-slim

ENV DEBIAN_FRONTEND=noninteractive

# A pager that waits for a keypress will hang a tool call forever, and the
# agent has no keyboard. This is the single most practical line in the file.
# Debian puts some binaries in /usr/games (cowsay, sl, fortune) and leaves it
# out of PATH. Without it here, the agent burns tool calls rediscovering
# that via `which` and `dpkg -L` before resorting to an absolute path.
ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games \
    PAGER=cat \
    GIT_PAGER=cat \
    TERM=dumb \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# `apt-get update` can exit 0 having fetched only part of the index, after
# which installs fail with "Unable to locate package" for a scattered subset.
# Retries make that partial fetch much less likely.
RUN apt-get -o Acquire::Retries=5 update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl wget git openssh-client \
      python3 python3-venv python3-pip \
      build-essential pkg-config \
      gawk diffutils patch file \
      jq ripgrep tree less nano vim-tiny \
      procps psmisc unzip xz-utils zip \
      sqlite3 \
    && rm -rf /var/lib/apt/lists/*

# Network discovery, which is what the agent is for. These are the tools it
# reaches for; each one missing costs it a step or three to install, and its
# guess at the package is often wrong (`apt-get install ping` does not exist).
# A separate layer, so changing this list does not rebuild the one above.
#   iputils-ping    ping                  iproute2        ip, ss
#   bind9-dnsutils  dig, nslookup, host   net-tools       arp, netstat, ifconfig
#   nmap            port and host scans   traceroute      traceroute
#   mtr-tiny        mtr                   netcat-openbsd  nc
#   socat           socat                 whois           whois
#   tcpdump         tcpdump               openssl         openssl s_client
RUN apt-get -o Acquire::Retries=5 update \
 && apt-get install -y --no-install-recommends \
      iputils-ping iproute2 bind9-dnsutils net-tools \
      nmap traceroute mtr-tiny netcat-openbsd \
      socat whois tcpdump openssl \
    && rm -rf /var/lib/apt/lists/*

# Debian marks its Python as externally managed, so a bare `pip install`
# fails with a wall of text. In a disposable container that protection is
# pointless, and the error only confuses a small model.
RUN printf '[global]\nbreak-system-packages = true\n' > /etc/pip.conf

# `git commit` hard-fails without an identity. Give it one.
RUN git config --system user.email "agent@sandbox.local" \
 && git config --system user.name  "Sandbox Agent" \
 && git config --system init.defaultBranch main \
 && git config --system --add safe.directory '*'

# vim-tiny installs as `vim.tiny`; a model that types `vim` should still find
# something. Separate layer so it does not invalidate the apt cache above.
RUN ln -sf /usr/bin/vim.tiny /usr/local/bin/vim

WORKDIR /work
