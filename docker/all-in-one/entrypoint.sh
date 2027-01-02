#!/bin/bash
# Starts the editor, the backend, the modeling agent and nginx in one
# container, and stops them all when any one exits.
set -euo pipefail

PUBLIC_URL="${PUBLIC_URL%/}"
case "$PUBLIC_URL" in
    https://*) WS_URL="wss://${PUBLIC_URL#https://}" ;;
    http://*)  WS_URL="ws://${PUBLIC_URL#http://}" ;;
    *) echo "PUBLIC_URL must start with http:// or https:// (got '$PUBLIC_URL')" >&2; exit 2 ;;
esac

# The editor is built for http://localhost:8080. Rewrite that origin from a
# pristine copy each start, so a changed PUBLIC_URL takes effect on restart.
rm -rf /opt/editor/build/webapp
cp -r /opt/editor/webapp.pristine /opt/editor/build/webapp
if [ "$PUBLIC_URL" != "http://localhost:8080" ]; then
    find /opt/editor/build/webapp -type f \( -name '*.js' -o -name '*.html' \) -print0 \
        | xargs -0 sed -i "s#ws://localhost:8080#${WS_URL}#g; s#http://localhost:8080#${PUBLIC_URL}#g"
fi

mkdir -p "$BESSER_DATA_DIR/runs"

export DEPLOYMENT_URL="$PUBLIC_URL"
export BACKEND_URL="$PUBLIC_URL/besser_api"
export UML_BOT_WS_URL="$WS_URL/agent"

pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true; wait; exit 0' TERM INT

# Editor (its Node server's CSP reads the three URLs above).
(cd /opt/editor/build/server && exec node bundle.js) &
pids+=($!)

# Backend. Docker deploys are off: there is no Docker inside the container.
(
    cd /app/besser
    export WME_NODE_SERVER_URL=http://127.0.0.1:8080
    export CORS_ORIGINS="$PUBLIC_URL"
    export SESSION_STORE_PATH="${SESSION_STORE_PATH:-$BESSER_DATA_DIR/sessions.enc}"
    export BESSER_LLM_RUN_WORKSPACE_ROOT="${BESSER_LLM_RUN_WORKSPACE_ROOT:-$BESSER_DATA_DIR/runs}"
    export BESSER_LLM_RUN_STORE_PATH="${BESSER_LLM_RUN_STORE_PATH:-$BESSER_DATA_DIR/runs/run_store.sqlite3}"
    export BESSER_ENABLE_DOCKER_DEPLOY=false
    # A local install may point models at its own Ollama or gateway.
    export BESSER_LLM_ALLOW_CUSTOM_BASE_URL="${BESSER_LLM_ALLOW_CUSTOM_BASE_URL:-true}"
    # Nobody signs in here: a server OPENAI_API_KEY serves everyone who can open the editor.
    export BESSER_SERVER_AI_ALLOW_ANONYMOUS="${BESSER_SERVER_AI_ALLOW_ANONYMOUS:-true}"
    exec python -m besser.utilities.web_modeling_editor.backend.backend --host 127.0.0.1 --port 9000
) &
pids+=($!)

# Modeling agent, in its own virtualenv. config.yaml is rendered the way its
# container entrypoint does, next to the agent, which reads it from its cwd.
(
    cd /opt/modeling-agent
    export PATH="/opt/agent-venv/bin:$PATH"
    export PYTHONUNBUFFERED=1
    export BESSER_AGENT_WS_ORIGIN="$PUBLIC_URL"
    export BESSER_AGENT_ALLOW_CUSTOM_BASE_URL="${BESSER_AGENT_ALLOW_CUSTOM_BASE_URL:-true}"
    # BAF builds its OpenAI client at boot and refuses an empty key. Without a
    # server key every request runs on the user's own key from the editor.
    export OPENAI_API_KEY="${OPENAI_API_KEY:-no-server-key}"
    python -c "from app.container_config import render; from common.settings import AgentSettings; open('config.yaml', 'w').write(render(AgentSettings()))"
    exec python modeling_agent.py
) &
pids+=($!)

nginx -g 'daemon off;' &
pids+=($!)

echo "BESSER is starting at $PUBLIC_URL (the assistant takes a minute or two longer)."

set +e
wait -n
status=$?
echo "A BESSER service exited (status $status); stopping the others." >&2
kill "${pids[@]}" 2>/dev/null
wait
exit 1
