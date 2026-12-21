#!/usr/bin/env bash
# SessionStart hook.
# 1. Writes a preamble to $CLAUDE_ENV_FILE. Claude Code runs it before every Bash command,
#    so kubectl/helm/ansible always target this project's cluster and .env values are
#    available without Claude reading the file.
# 2. Prints a short status that Claude sees at the start of the session (stdout -> context).
# Must stay fast and never fail the session.

root="${CLAUDE_PROJECT_DIR:-$PWD}"

if [ -n "${CLAUDE_ENV_FILE:-}" ]; then
  cat >> "$CLAUDE_ENV_FILE" <<EOF
# --- ai-inference-service: written by .claude/hooks/session-start.sh ---
export KUBECONFIG="$root/.kube/config"
if [ -f "$root/infra/ansible/ansible.cfg" ]; then export ANSIBLE_CONFIG="$root/infra/ansible/ansible.cfg"; fi
if [ -f "$root/.env" ]; then set -a; . "$root/.env" || echo "warning: $root/.env failed to load" >&2; set +a; fi
EOF
fi

status="Workspace:"
if [ -f "$root/.kube/config" ]; then
  status="$status kubeconfig present (.kube/config)."
else
  status="$status no .kube/config (cluster not up or not converged; /gpu-up)."
fi
if [ -f "$root/.env" ]; then
  status="$status .env loaded into Bash."
else
  status="$status no .env (copy .env.example)."
fi
echo "$status"

# GPU spend, best effort: a short timeout, and silence on any failure except a one-line note.
if [ -f "$root/.env" ]; then
  set -a
  . "$root/.env" >/dev/null 2>&1
  set +a
fi
if [ -n "${LAMBDA_API_KEY:-}" ] && [ -x "$root/scripts/lambda-instances.sh" ]; then
  LAMBDA_API_TIMEOUT=4 "$root/scripts/lambda-instances.sh" --brief 2>/dev/null \
    || echo "Lambda: spend check failed (API unreachable or key invalid); run scripts/lambda-instances.sh."
fi
exit 0
