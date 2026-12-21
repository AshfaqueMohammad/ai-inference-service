#!/usr/bin/env bash
# PreToolUse(Bash) guard for the inference workspace.
#   deny -> exit 2 with the reason on stderr; Claude sees it and adapts.
#   ask  -> JSON permissionDecision "ask"; the user confirms in the permission prompt.
# These are guardrails against expensive, destructive or session-hanging mistakes,
# not a security boundary. Keep it fast: it runs before every Bash command.
# Compatible with macOS /bin/bash 3.2.

input=$(cat)
if command -v jq >/dev/null 2>&1; then
  cmd=$(printf '%s' "$input" | jq -r '.tool_input.command // empty' 2>/dev/null)
  bg=$(printf '%s' "$input" | jq -r '.tool_input.run_in_background // false' 2>/dev/null)
elif command -v python3 >/dev/null 2>&1; then
  cmd=$(printf '%s' "$input" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("command",""))' 2>/dev/null)
  bg=$(printf '%s' "$input" | python3 -c 'import json,sys; print(str(json.load(sys.stdin).get("tool_input",{}).get("run_in_background",False)).lower())' 2>/dev/null)
else
  exit 0
fi
[ -z "$cmd" ] && exit 0

deny() {
  printf 'Blocked by .claude/hooks/guard-bash.sh: %s\n' "$1" >&2
  exit 2
}
# Reasons passed to ask() are fixed strings below: no quotes or backslashes, so plain printf is valid JSON.
ask() {
  printf '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"ask","permissionDecisionReason":"%s"}}\n' "$1"
  exit 0
}
has() { printf '%s' "$cmd" | grep -Eq -- "$1"; }
hasi() { printf '%s' "$cmd" | grep -Eiq -- "$1"; }

# --- Terraform: only reviewed, saved plans get applied. -------------------------------
if has '(^|[;&|[:space:]])terraform([[:space:]]|$)'; then
  has '-auto-approve' &&
    deny "terraform -auto-approve skips review. Run 'terraform plan -out=tfplan', summarize it for the user, then 'terraform apply tfplan'."
  has '[[:space:]]destroy([[:space:]]|$)' &&
    deny "destroy through a reviewed plan: 'terraform plan -destroy -out=destroy.tfplan', summarize it, then 'terraform apply destroy.tfplan' (or suggest the user run /gpu-down)."
  has '[[:space:]]apply([[:space:]]|$)' &&
    ask "terraform apply changes real Lambda Cloud resources and billing."
fi

# --- Redis: a flush wipes the control-plane queue, admission counters and error log. ---
hasi '(^|[^[:alnum:]_])flush(all|db)([^[:alnum:]_]|$)' &&
  deny "FLUSHALL/FLUSHDB would wipe the control-plane queue, admission counters and error log. Delete one key prefix instead (SCAN + DEL)."

# --- Secrets: use the exported environment; never print the files or values. ---------
has '(^|[;&|[:space:]])(cat|less|more|head|tail|bat|grep|rg|awk|sed|strings|xxd|base64|cp|scp)[[:space:]][^;&|]*(\.env([[:space:]]|$)|\.kube/config|\.tfstate)' &&
  deny "that file holds secrets (.env, kubeconfig, Terraform state). Use the exported env vars, 'kubectl config view --minify', or 'terraform state list/show' and 'terraform output'."
has '(^|[;&|][[:space:]]*)(printenv|env)[[:space:]]*($|[|;&>])' &&
  deny "dumping the environment would print secrets loaded from .env. Check a single variable with: test -n \"\$VAR\" && echo set"
has '(echo|printf)[^|;&]*[$][{]?[A-Z_]*(KEY|TOKEN|SECRET|PASSWORD)' &&
  deny "that would print a secret. Check it is set with: test -n \"\$VAR\" && echo set"

# --- Kubernetes / Helm -------------------------------------------------------------------
if has '(^|[;&|[:space:]])(kubectl|helm|helmfile|k9s)([[:space:]]|$)'; then
  # Everything targets the project kubeconfig exported by the SessionStart hook.
  has '[[:space:]](--context|--kube-context|--kubeconfig)([=[:space:]])' &&
    deny "don't override the kube context; kubectl/helm already use the project kubeconfig (.kube/config). If another cluster is really intended, ask the user to run the command themselves."
  has '(^|[;&|[:space:]])KUBECONFIG=' &&
    deny "don't override KUBECONFIG; the SessionStart hook points it at the project cluster."

  # Commands that never return would hang the session unless run in the background.
  if [ "$bg" != "true" ]; then
    has 'kubectl[[:space:]].*(port-forward|[[:space:]]attach[[:space:]])' &&
      deny "port-forward/attach never exits. Run it with run_in_background, then use the forwarded port."
    has 'kubectl[[:space:]]+logs[[:space:]].*([[:space:]]-f([[:space:]]|$)|--follow)' &&
      deny "logs -f never exits. Use --tail=200 or --since=10m, or run it in the background."
    has 'kubectl[[:space:]]+get[[:space:]].*([[:space:]]-w([[:space:]]|$)|--watch)' &&
      deny "--watch never exits. Poll with 'kubectl get', or use 'kubectl wait --for=... --timeout=...'."
  fi

  # Secret values would land in the transcript.
  has 'kubectl[[:space:]]+get[[:space:]]+(secret|secrets)([[:space:]/]|$).*[[:space:]](-o|--output)' &&
    deny "printing Secret data exposes it in the transcript. Use 'kubectl describe secret <name>' (keys and sizes only)."

  # Destructive at namespace or storage scope: the user decides.
  has 'kubectl[[:space:]]+delete[[:space:]]+(ns|namespace|namespaces|pvc|persistentvolumeclaim|persistentvolumeclaims|pv)([[:space:]/]|$)' &&
    ask "deleting a namespace or volume destroys data (model cache, Redis, Grafana)."
  has 'helm[[:space:]]+(uninstall|delete)[[:space:]]' &&
    ask "helm uninstall removes a release and its resources."
  has 'helmfile[[:space:]].*[[:space:]](destroy|delete)([[:space:]]|$)' &&
    ask "helmfile destroy removes releases and their resources."
fi

# --- Image pushes publish to an external registry. ---------------------------------------
has '(^|[;&|[:space:]])docker[[:space:]]+(push|image[[:space:]]+push|buildx[[:space:]].*--push)' &&
  ask "pushing an image uploads it to an external registry."

# --- Locust without --headless serves a web UI and never exits. -------------------------
if [ "$bg" != "true" ] && has '(^|[;&|[:space:]])locust([[:space:]]|$)' &&
  ! has '--headless|--version|--help|[[:space:]]-V([[:space:]]|$)|[[:space:]]-h([[:space:]]|$)'; then
  deny "locust without --headless serves a web UI and never exits. Add --headless with -t <duration>, or run it in the background."
fi

exit 0
