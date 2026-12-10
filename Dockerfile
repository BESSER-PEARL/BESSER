# Targets, all with the Alloy Analyzer and its JRE:
#   backend          the web editor backend: Python, its requirements and besser.
#   smartgen-worker  the Spec-Driven Agent worker: backend plus the toolchains
#                    Phase 3 compiles with, the headless Chromium its screen
#                    check opens pages in, and bubblewrap for run_command.
#   lab              BESSER Lab in one container (local mode): the worker plus
#                    git, uv, Python 3.11 and the lab editor (stage lab-editor).
#                    Built by docker-compose.lab.yml, which passes the editor
#                    submodule as the build context "frontend".
# A third, all-in-one, packs the backend with the editor and the modeling agent
# into one image (docker/all-in-one/README.md).
# docker build --target backend|smartgen-worker. Without --target the worker
# is built (the last stage, "default").

# slim: 200MB smaller. 3.12 matches CI; 3.11+ is required for typing.Self
# (NN metamodel, PEP 673).
FROM python:3.12-slim AS python-deps

# Build behind a TLS-inspecting proxy: drop its root + signing certs into
# ca-certs-extra/ (gitignored) and pass --build-arg TRUST_EXTRA_CAS=1.
# Opt-in so that a stray .crt in a local checkout never reaches an image
# built for deployment. Each final stage strips it again before it ships.
ARG TRUST_EXTRA_CAS=0
# A BuildKit bind mount, not COPY, so the cert files get no layer of their own.
RUN --mount=type=bind,source=ca-certs-extra,target=/tmp/ca-certs-extra \
    if [ "$TRUST_EXTRA_CAS" = "1" ]; then \
        cp /tmp/ca-certs-extra/*.crt /usr/local/share/ca-certificates/ \
        && update-ca-certificates; \
    fi
# pip, npm and rustup each ship their own trust store and must be pointed at
# the system bundle explicitly. No-op when no extra CA was injected.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

WORKDIR /app

# The Alloy Analyzer, which the semantic consistency check and the object
# diagram generation run (services/validators/alloy), and the JRE it needs.
# Shared by both targets, so the local stack (built from the worker) runs it too,
# and before any COPY, so that no code change downloads them again.
# Its MIT license must ship with the redistributed jar (THIRD_PARTY_LICENSES.md).
# default-java is Debian's link to the default JRE, whatever the architecture.
#
# CVE-2026-114938 ("Java4Shell"): JAVA_TOOL_OPTIONS reaches every JVM in both
# images, generated apps in the worker's sandbox included (subprocess_env.py
# gives them these same flags, never another value). It turns off the
# vulnerable Base64 intrinsic and keeps the JIT off AVX-512. UseAVX exists only on x86-64; IgnoreUnrecognizedVMOptions
# lets an arm64 build start. check_java.sh fails the build when Java is older
# than the fixed release (trixie-security has it) or a flag is not applied.
ENV JAVA_TOOL_OPTIONS="-XX:+IgnoreUnrecognizedVMOptions -XX:-UseBASE64Intrinsics -XX:UseAVX=2"
COPY --chmod=0755 docker/check_java.sh /usr/local/bin/check_java
RUN apt-get update \
    && apt-get install -y --no-install-recommends default-jre-headless \
    && rm -rf /var/lib/apt/lists/* \
    && check_java
ADD --checksum=sha256:6b8c1cb5bc93bedfc7c61435c4e1ab6e688a242dc702a394628d9a9801edb78d \
    https://github.com/AlloyTools/org.alloytools.alloy/releases/download/v6.2.0/org.alloytools.alloy.dist.jar /alloy/alloy.jar
ADD --checksum=sha256:5e84c60adb66216c83e8f2ffbbcabcef06b55d24cadaf9f93d2d29118c8c6ab6 \
    https://raw.githubusercontent.com/AlloyTools/org.alloytools.alloy/v6.2.0/LICENSE /alloy/LICENSE
ENV JAVA_HOME=/usr/lib/jvm/default-java \
    BESSER_ALLOY_JAR=/alloy/alloy.jar

# Shared by both targets, so the worker reuses these layers. ruff is one of
# the backend requirements (Phase 3's undefined-name checks run it).
# governancedsl is left out here: it depends on besser, which is not installed
# yet, so pip would fetch besser from PyPI. Each target installs it right
# after the local besser (governance-requirement.txt).
COPY requirements.txt ./requirements.txt
COPY besser/utilities/web_modeling_editor/backend/requirements.txt ./backend-requirements.txt
RUN grep -v '^governancedsl' backend-requirements.txt > backend-requirements-base.txt \
    && grep '^governancedsl' backend-requirements.txt > governance-requirement.txt \
    && pip install --no-cache-dir -r requirements.txt -r backend-requirements-base.txt

# The context-compaction token counter's BPE file. tiktoken otherwise downloads
# it on first use with no timeout, so a host without internet access stalls.
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"


FROM python-deps AS backend

COPY pyproject.toml setup.cfg README.md ./
COPY besser/ ./besser/
RUN pip install --no-cache-dir -e . && pip install --no-cache-dir -r governance-requirement.txt

# A build-time CA must not become runtime trust. Unconditional; the last lines
# fail the build if a known TLS-inspection CA is still trusted. They read the
# decoded subjects: the PEM bundle is base64, so grepping it never matches.
# The JRE keystore was built while the proxy CA was trusted, and --fresh never
# removes a cert from it: delete it so the jks-keystore hook rebuilds it from
# the clean store, then check it the same way.
RUN rm -f /usr/local/share/ca-certificates/*.crt /etc/ssl/certs/java/cacerts \
    && update-ca-certificates --fresh >/dev/null 2>&1 \
    && subjects="$(openssl crl2pkcs7 -nocrl -certfile /etc/ssl/certs/ca-certificates.crt \
        | openssl pkcs7 -print_certs -noout)" && [ -n "$subjects" ] \
    && ! printf '%s\n' "$subjects" | grep -qiE 'netskope|goskope' \
    && jks="$(keytool -list -v -cacerts -storepass changeit)" && [ -n "$jks" ] \
    && ! printf '%s\n' "$jks" | grep -qiE 'netskope|goskope'

ENV PYTHONPATH=/app

# Commit stamp, compared by the deploy workflow against the commit it built
# (`.git` is not in the image, and a pull succeeds on a stale tag too).
ARG GIT_SHA=unknown
ENV BESSER_BUILD_SHA=${GIT_SHA}

EXPOSE 9000

CMD ["python", "-m", "besser.utilities.web_modeling_editor.backend.backend"]


# all-in-one: the editor, the backend and the modeling agent behind one nginx,
# for on-prem demos and teaching (docker/all-in-one/README.md). Built from two
# named contexts besides this repo:
#   docker build --target all-in-one \
#     --build-context editor=besser/utilities/web_modeling_editor/frontend \
#     --build-context modeling-agent=<modeling-agent checkout> -t besser .
# The editor is built once for http://localhost:8080; the entrypoint rewrites
# that origin to PUBLIC_URL at start.
FROM --platform=$BUILDPLATFORM node:22-bookworm-slim AS aio-editor
ARG TRUST_EXTRA_CAS=0
# node-gyp, for native modules without a prebuilt binary for this platform.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 make g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY --from=editor . .
ENV DEPLOYMENT_URL=http://localhost:8080 \
    BACKEND_URL=http://localhost:8080/besser_api \
    UML_BOT_WS_URL=ws://localhost:8080/agent \
    NODE_OPTIONS=--max-old-space-size=5120
RUN --mount=type=bind,source=ca-certs-extra,target=/tmp/ca-certs-extra \
    if [ "$TRUST_EXTRA_CAS" = "1" ]; then \
        cat /tmp/ca-certs-extra/*.crt > /tmp/extra-ca.pem \
        && export NODE_EXTRA_CA_CERTS=/tmp/extra-ca.pem; \
    fi \
    && npm ci --no-audit --no-fund \
    && npm run build


# The agent gets its own virtualenv: its pins (langchain, chromadb, BAF) are
# not besser's. Same base image as python-deps, so the venv copies across.
FROM python:3.12-slim AS aio-agent
ARG TRUST_EXTRA_CAS=0
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/modeling-agent
COPY --from=modeling-agent requirements.txt ./
RUN --mount=type=bind,source=ca-certs-extra,target=/tmp/ca-certs-extra \
    if [ "$TRUST_EXTRA_CAS" = "1" ]; then \
        cat /etc/ssl/certs/ca-certificates.crt /tmp/ca-certs-extra/*.crt > /tmp/ca.pem \
        && export PIP_CERT=/tmp/ca.pem; \
    fi \
    && python -m venv /opt/agent-venv \
    && /opt/agent-venv/bin/pip install --no-cache-dir setuptools -r requirements.txt \
    && if [ -f /tmp/ca.pem ]; then export SSL_CERT_FILE=/tmp/ca.pem; fi \
    && /opt/agent-venv/bin/python -m nltk.downloader -d /opt/agent-venv/nltk_data punkt punkt_tab
COPY --from=modeling-agent . .
# The vendored BAF websocket fix, as in the agent's own Dockerfile.
RUN cp patches/websocket_platform.py \
        /opt/agent-venv/lib/python3.12/site-packages/baf/platforms/websocket/websocket_platform.py \
    && /opt/agent-venv/bin/pip install --no-cache-dir --no-deps --no-build-isolation -e . \
    && rm -rf ca-certs-extra .git


FROM backend AS all-in-one
RUN apt-get update \
    && apt-get install -y --no-install-recommends nginx-light \
    && rm -rf /var/lib/apt/lists/*
COPY --from=node:22-bookworm-slim /usr/local/bin/node /usr/local/bin/node
COPY --from=aio-editor /build/build /opt/editor/build
RUN mv /opt/editor/build/webapp /opt/editor/webapp.pristine
COPY --from=aio-agent /opt/agent-venv /opt/agent-venv
COPY --from=aio-agent /opt/modeling-agent /opt/modeling-agent
COPY docker/all-in-one/nginx.conf /etc/nginx/nginx.conf
COPY --chmod=0755 docker/all-in-one/entrypoint.sh /usr/local/bin/besser-all-in-one

ENV PUBLIC_URL=http://localhost:8080 \
    BESSER_DATA_DIR=/data
VOLUME /data
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1/', timeout=4)"
CMD ["besser-all-in-one"]


FROM python-deps AS smartgen-worker

# Phase 3 compile validation soft-skips when these are missing from PATH
# (shutil.which -> None), so nextjs/rust/spring-boot output ships unchecked.
# JDK 21 because Debian Trixie no longer packages 17. build-essential is the
# C linker cargo and native Python packages need. Node 22: Node 20's npm
# 10.8.2 crashes installing a vite 8 tree ("reading 'edgesOut'").
#
# bubblewrap confines run_command's model-authored shell to its own run
# directory. The worker fails closed without it, and needs
# seccomp=unconfined to use it (see docker-compose.prod.yml). passt (pasta)
# gives each shell session a private network; it needs /dev/net/tun.
# procps gives the shell ps, to find the servers a run left running.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        unzip \
        build-essential \
        bubblewrap \
        passt \
        procps \
        openjdk-21-jdk-headless \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && npm install -g typescript \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --default-toolchain stable --profile minimal --no-modify-path \
    && curl -fsSL -o /tmp/kotlinc.zip \
        https://github.com/JetBrains/kotlin/releases/download/v1.9.24/kotlin-compiler-1.9.24.zip \
    && unzip -q /tmp/kotlinc.zip -d /opt \
    && rm /tmp/kotlinc.zip \
    && apt-get purge -y --auto-remove unzip \
    && rm -rf /var/lib/apt/lists/* \
    && check_java
ENV PATH="/root/.cargo/bin:/opt/kotlinc/bin:${PATH}"

# Chromium for Phase 3's screen check (validation/ui_probe.py), which opens every
# screen of a built frontend headless. Debian's headless-only build: about 300 MB
# installed (chromium-headless-shell 230 MB + chromium-common 67 MB on trixie
# amd64) plus the shared libraries it pulls in. SCREEN_CHECK_BROWSER=0 leaves it
# out; the check then reports "screens: not run (no browser available)".
ARG SCREEN_CHECK_BROWSER=1
RUN if [ "$SCREEN_CHECK_BROWSER" = "1" ]; then \
        apt-get update \
        && apt-get install -y --no-install-recommends chromium-headless-shell \
        && rm -rf /var/lib/apt/lists/*; \
    fi

# Same code layers and CA strip as the backend target.
COPY pyproject.toml setup.cfg README.md ./
COPY besser/ ./besser/
RUN pip install --no-cache-dir -e . && pip install --no-cache-dir -r governance-requirement.txt

# The JDK keystore was built while the proxy CA was trusted, and --fresh never
# removes a cert from it: delete it so the jks-keystore hook rebuilds it from
# the clean store, then check it the same way.
RUN rm -f /usr/local/share/ca-certificates/*.crt /etc/ssl/certs/java/cacerts \
    && update-ca-certificates --fresh >/dev/null 2>&1 \
    && subjects="$(openssl crl2pkcs7 -nocrl -certfile /etc/ssl/certs/ca-certificates.crt \
        | openssl pkcs7 -print_certs -noout)" && [ -n "$subjects" ] \
    && ! printf '%s\n' "$subjects" | grep -qiE 'netskope|goskope' \
    && jks="$(keytool -list -v -cacerts -storepass changeit)" && [ -n "$jks" ] \
    && ! printf '%s\n' "$jks" | grep -qiE 'netskope|goskope'

ENV PYTHONPATH=/app

ARG GIT_SHA=unknown
ENV BESSER_BUILD_SHA=${GIT_SHA}

EXPOSE 9000

CMD ["python", "-m", "besser.utilities.web_modeling_editor.backend.backend"]


# The lab's own editor (LAB_BUILD=true) for local mode. The editor submodule is
# outside this build context (.dockerignore), so it comes in as the named
# context "frontend": docker-compose.lab.yml passes it, as does
#   docker build --build-context frontend=besser/utilities/web_modeling_editor/frontend --target lab .
FROM node:22-alpine AS lab-editor

ARG NPM_STRICT_SSL=true
# Local mode's addresses: docker-compose.lab.yml publishes these ports.
ARG DEPLOYMENT_URL=http://localhost:8080
ARG BACKEND_URL=http://localhost:9000/besser_api
WORKDIR /editor
COPY --from=frontend . .
RUN npm config set strict-ssl ${NPM_STRICT_SSL}     && npm ci --no-audit --no-fund        --fetch-retries=5 --fetch-retry-mintimeout=20000 --fetch-timeout=600000
RUN LAB_BUILD=true DEPLOYMENT_URL=${DEPLOYMENT_URL} BACKEND_URL=${BACKEND_URL} npm run build


FROM smartgen-worker AS lab

# git for the lab's workspace; uv and Python 3.11 for the modeling agent's
# venvs (3.12 is this image's own /usr/local/bin/python3.12). Both Pythons sit
# outside the workspace, which every sandbox hides. Behind a TLS-inspecting
# proxy (TRUST_EXTRA_CAS=1) its CAs are trusted for this step only, through a
# bundle in /tmp removed in the same step: no layer holds them.
ARG TRUST_EXTRA_CAS=0
ARG UV_VERSION=0.5.11
RUN --mount=type=bind,source=ca-certs-extra,target=/tmp/ca-certs-extra     bundle=/etc/ssl/certs/ca-certificates.crt;     if [ "$TRUST_EXTRA_CAS" = "1" ]; then         cat "$bundle" /tmp/ca-certs-extra/*.crt > /tmp/build-ca.pem && bundle=/tmp/build-ca.pem;     fi;     apt-get update     && apt-get install -y --no-install-recommends git     && rm -rf /var/lib/apt/lists/*     && PIP_CERT="$bundle" pip install --no-cache-dir "uv==${UV_VERSION}"     && SSL_CERT_FILE="$bundle" UV_PYTHON_INSTALL_DIR=/opt/python uv python install 3.11     && ln -s "$(UV_PYTHON_INSTALL_DIR=/opt/python uv python find --python-preference only-managed 3.11)"         /usr/local/bin/python3.11     && rm -f /tmp/build-ca.pem

# Everything runs as the lab user; /app, the lab's own code, stays root-owned.
# The editor server rewrites its bundle when it starts, so its copy is the
# lab user's.
RUN useradd --create-home --shell /bin/bash lab     && install -d -o lab -g lab -m 0750 /srv/besser-lab     && install -d -o lab -g lab /opt/besser-lab-editor
COPY --from=lab-editor --chown=lab:lab /editor/build /opt/besser-lab-editor/build
COPY --chmod=0755 scripts/lab/setup_workspace.sh /app/scripts/lab/setup_workspace.sh
COPY --chmod=0755 docker/lab/entrypoint.sh /usr/local/bin/besser-lab-entrypoint

ENV PYTHONUNBUFFERED=1
USER lab
# The lab editor, the lab backend, and preview slot 0's backend, editor and
# modeling agent.
EXPOSE 8080 9000 9100 8180 8865
ENTRYPOINT ["besser-lab-entrypoint"]
CMD []


# Without --target, docker build builds the last stage: keep that the worker.
FROM smartgen-worker AS default
