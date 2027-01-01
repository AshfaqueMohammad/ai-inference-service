#!/usr/bin/env python3
"""PreToolUse(Bash) guard for the LLM inference platform.

Permission prefix rules in settings.json are the first layer. This hook covers
what prefix matching cannot see: global flags placed before the subcommand
(`terraform -chdir=... apply`, `kubectl --context prod delete`), nested shells
(`bash -c`, `kubectl exec -- ...`, `ssh host ...`), pipelines, protected kube
contexts, secret material printed into the transcript, and destructive local-stack
operations (`docker compose down -v`, `docker system prune`, `docker volume rm`,
`kind delete cluster`).

Emits a PreToolUse permissionDecision (deny/ask) on stdout and always exits 0.
Internal errors fail open so a hook bug never bricks the Bash tool.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from typing import List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hooklib import emit_pretool_decision, project_dir, read_event  # noqa: E402

MAX_DEPTH = 4
ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
REDIRECT_RE = re.compile(r"^\d*(?:>>?|<<?|&>>?|>&|<&)(?:&?\d+|-)?$")
SECRET_VAR_RE = re.compile(r"\$\{?[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?)[A-Z0-9_]*\}?")
SECRET_NAME_RE = re.compile(r"^[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?)[A-Z0-9_]*$")

SHELLS = {"sh", "bash", "zsh", "dash", "ksh", "fish", "pwsh", "powershell", "iex"}
INTERPRETERS = {"python", "python3", "py", "node", "perl", "ruby"}
READERS = {
    "cat", "tac", "less", "more", "head", "tail", "bat", "batcat", "nl", "base64", "xxd",
    "od", "hexdump", "strings", "grep", "egrep", "fgrep", "rg", "awk", "sed", "cut", "sort",
    "jq", "yq", "type", "view", "openssl",
}

KUBECTL_VALUE_FLAGS = {
    "-n", "--namespace", "--context", "--kubeconfig", "--cluster", "--user", "-s", "--server",
    "--token", "--as", "--as-group", "--as-uid", "--request-timeout", "--cache-dir",
    "--certificate-authority", "--client-certificate", "--client-key", "--tls-server-name",
    "-l", "--selector", "-o", "--output", "-f", "--filename", "-c", "--container", "-k",
    "--kustomize", "--field-selector", "--grace-period", "--timeout", "-p", "--patch", "--type",
    "--field-manager", "--for", "--replicas", "--image", "--port", "--sort-by", "--template",
    "-L", "--label-columns", "--since", "--tail", "--chunk-size", "--subresource",
    "--overrides", "--from-file", "--from-literal", "--patch-file",
}
KUBECTL_MUTATING = {
    "apply", "create", "delete", "patch", "replace", "edit", "scale", "autoscale", "drain",
    "cordon", "uncordon", "taint", "label", "annotate", "set", "expose", "run", "exec", "cp",
    "debug", "certificate",
}
KUBECTL_ROLLOUT_MUTATING = {"restart", "undo", "pause", "resume"}
PROTECTED_KINDS = {
    "ns", "namespace", "namespaces", "node", "nodes", "no", "crd", "crds",
    "customresourcedefinition", "customresourcedefinitions", "pv", "persistentvolume",
    "persistentvolumes", "clusterrole", "clusterroles", "clusterrolebinding",
    "clusterrolebindings", "storageclass", "storageclasses", "sc",
    "mutatingwebhookconfiguration", "mutatingwebhookconfigurations",
    "validatingwebhookconfiguration", "validatingwebhookconfigurations", "apiservice",
    "apiservices", "priorityclass", "priorityclasses", "pc",
}
SECRET_OUTPUT_RE = re.compile(r"^(?:yaml|json|jsonpath|go-template|custom-columns|template)")

HELM_VALUE_FLAGS = {
    "-n", "--namespace", "--kube-context", "--kubeconfig", "-f", "--values", "--set",
    "--set-string", "--set-file", "--set-json", "--version", "--repo", "--timeout", "-o",
    "--output", "--description", "--post-renderer", "--registry-config",
    "--repository-config", "--repository-cache", "--kube-apiserver", "--kube-token",
    "--kube-as-user", "--kube-as-group", "--burst-limit", "--history-max", "--max",
}
HELM_MUTATING = {"install", "upgrade", "uninstall", "delete", "del", "un", "rollback", "push"}

TF_VALUE_FLAGS = {
    "-var", "-var-file", "-target", "-replace", "-out", "-lock-timeout", "-parallelism",
    "-state", "-state-out", "-backup", "-generate-config-out", "-config",
}

REDIS_VALUE_FLAGS = {
    "-h", "-p", "-s", "-a", "-u", "-r", "-i", "-n", "-d", "-D", "--user", "--pass",
    "--pattern", "--quoted-pattern", "--count", "--eval", "--rdb", "--functions-rdb", "--sni",
    "--cacert", "--cacertdir", "--cert", "--key", "--tls-ciphers", "--tls-ciphersuites",
    "--memkeys-samples",
}
REDIS_FORBIDDEN = {"FLUSHALL", "FLUSHDB", "SHUTDOWN", "DEBUG", "KEYS", "SWAPDB"}

DOCKER_VALUE_FLAGS = {"-c", "--context", "--config", "-H", "--host", "-l", "--log-level", "--tlscacert", "--tlscert", "--tlskey"}
COMPOSE_VALUE_FLAGS = {
    "-f", "--file", "-p", "--project-name", "--profile", "--env-file", "--project-directory",
    "--ansi", "--progress", "--parallel", "--rmi", "-t", "--timeout",
}
KIND_VALUE_FLAGS = {"-n", "--name", "--kubeconfig", "--config", "--image", "--wait", "-v", "--verbosity", "--nodes"}

SSH_VALUE_FLAGS = {
    "-i", "-p", "-l", "-o", "-J", "-F", "-L", "-R", "-D", "-b", "-c", "-E", "-e", "-m",
    "-O", "-Q", "-S", "-W", "-w", "-B",
}

RM_DANGEROUS_RE = re.compile(
    r"^(?:/|/\*|~|~/|~/\*|\.|\./|\./\*|\.\.|\.\./|\*|\.\*|[A-Za-z]:[\\/]?\*?|/[A-Za-z]/?\*?"
    r"|\$\{?(?:HOME|PWD|CLAUDE_PROJECT_DIR|USERPROFILE)\}?/?\*?)$"
)


class Ctx:
    def __init__(self, cwd: str, project: str) -> None:
        self.cwd = cwd
        self.project = project
        self.deny: List[str] = []
        self.ask: List[str] = []
        pattern = os.environ.get("CP_PROTECTED_KUBE_CONTEXTS") or "prod|production"
        try:
            self.protected = re.compile(pattern, re.IGNORECASE)
        except re.error:
            self.protected = re.compile("prod|production", re.IGNORECASE)
        self._kube_ctx: Optional[str] = None
        self._kube_ctx_done = False
        self._branch: Optional[str] = None
        self._branch_done = False

    def add_deny(self, msg: str) -> None:
        if msg not in self.deny:
            self.deny.append(msg)

    def add_ask(self, msg: str) -> None:
        if msg not in self.ask:
            self.ask.append(msg)

    def kube_context(self, kubeconfig: Optional[str]) -> Optional[str]:
        if self._kube_ctx_done:
            return self._kube_ctx
        self._kube_ctx_done = True
        exe = shutil.which("kubectl")
        if not exe:
            return None
        cmd = [exe, "config", "current-context"]
        if kubeconfig:
            cmd += ["--kubeconfig", kubeconfig]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=3, cwd=self.cwd)
            if out.returncode == 0:
                self._kube_ctx = out.stdout.strip() or None
        except Exception:
            pass
        return self._kube_ctx

    def git_branch(self) -> Optional[str]:
        if self._branch_done:
            return self._branch
        self._branch_done = True
        exe = shutil.which("git")
        if not exe:
            return None
        try:
            out = subprocess.run(
                [exe, "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True, text=True, timeout=3, cwd=self.cwd,
            )
            if out.returncode == 0:
                self._branch = out.stdout.strip() or None
        except Exception:
            pass
        return self._branch


def split_segments(cmd: str) -> List[Tuple[str, str]]:
    """Split on unquoted shell control operators; returns (segment, operator_after)."""
    segs: List[Tuple[str, str]] = []
    buf: List[str] = []
    quote: Optional[str] = None
    i, n = 0, len(cmd)

    def flush(op: str) -> None:
        seg = "".join(buf).strip()
        if seg:
            segs.append((seg, op))
        buf.clear()

    while i < n:
        c = cmd[i]
        if quote:
            buf.append(c)
            if c == "\\" and quote == '"' and i + 1 < n:
                buf.append(cmd[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            buf.append(c)
            buf.append(cmd[i + 1])
            i += 2
            continue
        if c in ("'", '"'):
            quote = c
            buf.append(c)
            i += 1
            continue
        two = cmd[i : i + 2]
        if two in ("&&", "||"):
            flush(two)
            i += 2
            continue
        if two == "|&":
            flush("|")
            i += 2
            continue
        if c in ";\n":
            flush(c)
            i += 1
            continue
        if c == "|":
            flush("|")
            i += 1
            continue
        if c == "&":
            prev = cmd[i - 1] if i > 0 else ""
            nxt = cmd[i + 1] if i + 1 < n else ""
            if prev in "<>" or nxt == ">":
                buf.append(c)
                i += 1
                continue
            flush("&")
            i += 1
            continue
        buf.append(c)
        i += 1
    flush("")
    return segs


def extract_substitutions(cmd: str) -> List[str]:
    """Return bodies of $(...), <(...), >(...) and `...` so nested commands are checked."""
    found: List[str] = []
    i, n = 0, len(cmd)
    while i < n:
        if cmd[i] in "$<>" and i + 1 < n and cmd[i + 1] == "(":
            depth, j = 1, i + 2
            while j < n and depth:
                if cmd[j] == "(":
                    depth += 1
                elif cmd[j] == ")":
                    depth -= 1
                j += 1
            body = cmd[i + 2 : j - 1]
            if body.strip():
                found.append(body)
            i = j
            continue
        if cmd[i] == "`":
            j = cmd.find("`", i + 1)
            if j == -1:
                break
            body = cmd[i + 1 : j]
            if body.strip():
                found.append(body)
            i = j + 1
            continue
        i += 1
    return found


def tokenize(seg: str) -> List[str]:
    try:
        toks = shlex.split(seg, posix=True)
    except ValueError:
        toks = seg.split()
    out: List[str] = []
    skip_next = False
    for t in toks:
        if skip_next:
            skip_next = False
            continue
        if REDIRECT_RE.match(t):
            skip_next = t[-1] in "<>"
            continue
        if re.match(r"^(?:\d*|&)(?:>>?|<)\S+$", t):
            continue
        out.append(t)
    return out


def base(tok: str) -> str:
    b = tok.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for ext in (".exe", ".cmd", ".bat"):
        if b.endswith(ext):
            b = b[: -len(ext)]
    return b


def strip_wrappers(tokens: Sequence[str]) -> Tuple[List[str], bool, bool]:
    """Drop env assignments and wrapper commands. Returns (tokens, via_xargs, bare_env)."""
    toks = list(tokens)
    via_xargs = False
    bare_env = False
    changed = True
    while toks and changed:
        changed = False
        while toks and ASSIGN_RE.match(toks[0]):
            toks.pop(0)
            changed = True
        if not toks:
            break
        b = base(toks[0])
        if b in ("sudo", "doas"):
            toks.pop(0)
            while toks and toks[0].startswith("-"):
                opt = toks.pop(0)
                if opt in ("-u", "-g", "-C", "-h", "-p", "-U", "-r", "-t") and toks:
                    toks.pop(0)
            changed = True
        elif b == "env":
            toks.pop(0)
            while toks and (toks[0].startswith("-") or ASSIGN_RE.match(toks[0])):
                opt = toks.pop(0)
                if opt in ("-u", "--unset", "-C", "--chdir", "-S", "--split-string") and toks:
                    toks.pop(0)
            if not toks:
                bare_env = True
            changed = True
        elif b in ("command", "builtin", "exec", "nohup", "time", "unbuffer", "caffeinate", "stdbuf"):
            toks.pop(0)
            while toks and toks[0].startswith("-"):
                toks.pop(0)
            changed = True
        elif b == "nice":
            toks.pop(0)
            if toks and toks[0] == "-n":
                toks.pop(0)
                if toks:
                    toks.pop(0)
            elif toks and re.match(r"^-\d+$", toks[0]):
                toks.pop(0)
            changed = True
        elif b == "timeout":
            toks.pop(0)
            while toks and toks[0].startswith("-"):
                opt = toks.pop(0)
                if opt in ("-s", "--signal", "-k", "--kill-after") and toks:
                    toks.pop(0)
            if toks:
                toks.pop(0)
            changed = True
        elif b == "watch":
            toks.pop(0)
            while toks and toks[0].startswith("-"):
                opt = toks.pop(0)
                if opt in ("-n", "--interval") and toks:
                    toks.pop(0)
            changed = True
        elif b == "xargs":
            toks.pop(0)
            via_xargs = True
            value_flags = {"-I", "-n", "-P", "-L", "-s", "-d", "-E", "-a", "--max-args",
                           "--max-procs", "--delimiter", "--arg-file", "--replace"}
            while toks and toks[0].startswith("-"):
                opt = toks.pop(0)
                if opt in value_flags and toks:
                    toks.pop(0)
            changed = True
    return toks, via_xargs, bare_env


def parse_cli(
    args: Sequence[str], value_flags: set
) -> Tuple[List[str], List[Tuple[str, Optional[str]]], List[str]]:
    """Split args into (positionals, [(flag, value)], args_after_double_dash)."""
    pos: List[str] = []
    opts: List[Tuple[str, Optional[str]]] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            return pos, opts, list(args[i + 1 :])
        if a.startswith("--") and "=" in a:
            k, v = a.split("=", 1)
            opts.append((k, v))
        elif a.startswith("-") and len(a) > 1:
            if a in value_flags and i + 1 < len(args):
                opts.append((a, args[i + 1]))
                i += 1
            elif not a.startswith("--") and len(a) > 2 and a[:2] in value_flags:
                opts.append((a[:2], a[2:].lstrip("=")))
            else:
                opts.append((a, None))
        else:
            pos.append(a)
        i += 1
    return pos, opts, []


def opt_values(opts: Sequence[Tuple[str, Optional[str]]], *names: str) -> List[str]:
    return [v for k, v in opts if k in names and v is not None]


def has_opt(opts: Sequence[Tuple[str, Optional[str]]], *names: str) -> bool:
    return any(k in names for k, _ in opts)


def is_secret_path(p: str) -> bool:
    q = p.replace("\\", "/")
    b = q.rstrip("/").rsplit("/", 1)[-1].lower()
    if re.search(r"\.(?:example|sample|template|dist|tmpl)$", b):
        return False
    if b == ".env" or b.startswith(".env.") or (b.endswith(".env") and len(b) > 4):
        return True
    if re.search(r"\.tfstate(?:\.|$)", b):
        return True
    if b.endswith(".tfvars") or b.endswith(".tfvars.json"):
        return True
    if "kubeconfig" in b or q.lower().endswith(".kube/config"):
        return True
    if re.search(r"\.(?:pem|key|p12|pfx|jks)$", b):
        return True
    if re.match(r"^id_(?:rsa|dsa|ecdsa|ed25519)$", b):
        return True
    if b in (".netrc", ".pgpass", ".git-credentials"):
        return True
    if b == "credentials" and "/.aws/" in "/" + q.lower():
        return True
    return False


def check_kubectl(args: List[str], ctx: Ctx, via_xargs: bool, depth: int) -> None:
    pos, opts, rest = parse_cli(args, KUBECTL_VALUE_FLAGS)
    if not pos:
        return
    sub = pos[0]
    if sub in ("exec", "debug") and rest:
        analyze_tokens(rest, ctx, depth + 1)

    if sub == "config" and len(pos) > 1 and pos[1] == "view" and has_opt(opts, "--raw"):
        ctx.add_deny("`kubectl config view --raw` prints client keys and tokens into the transcript.")

    kinds: List[str] = []
    for item in pos[1:]:
        for part in item.split(","):
            kinds.append(part.split("/", 1)[0].split(".", 1)[0].lower())

    if sub == "get" and any(k in ("secret", "secrets") for k in kinds):
        outputs = opt_values(opts, "-o", "--output") + opt_values(opts, "--template")
        if any(SECRET_OUTPUT_RE.match(o) for o in outputs) or has_opt(opts, "--template"):
            ctx.add_deny(
                "Dumping Secret data (`kubectl get secret -o yaml|json|jsonpath`) leaks credentials; "
                "use `kubectl describe secret` (sizes only) or check the consuming pod's env wiring."
            )

    mutating = sub in KUBECTL_MUTATING or (
        sub == "rollout" and len(pos) > 1 and pos[1] in KUBECTL_ROLLOUT_MUTATING
    )
    dry = opt_values(opts, "--dry-run")
    if has_opt(opts, "--dry-run") and (not dry or dry[-1] != "none"):
        mutating = False

    if sub == "delete":
        bad = sorted({k for k in kinds if k in PROTECTED_KINDS})
        if bad:
            ctx.add_deny(
                "Deleting cluster-scoped or tenant-wide resources (%s) can take down every "
                "inference workload; the user must do this manually." % ", ".join(bad)
            )
        if has_opt(opts, "--all", "-A", "--all-namespaces"):
            ctx.add_deny("`kubectl delete --all/-A` is a bulk delete; name the specific resources instead.")
        if has_opt(opts, "-k", "--kustomize", "-R", "--recursive"):
            ctx.add_deny("`kubectl delete -k/-R` removes a whole manifest tree (including namespaces/CRDs).")
        for f in opt_values(opts, "-f", "--filename"):
            if f == "-":
                ctx.add_ask("`kubectl delete -f -` deletes whatever is piped in; confirm the input.")
                continue
            if re.match(r"^https?://", f):
                ctx.add_deny("`kubectl delete -f <url>` deletes resources from a remote manifest.")
                continue
            path = f if os.path.isabs(f) else os.path.join(ctx.cwd, f)
            if os.path.isdir(path):
                ctx.add_deny(
                    "`kubectl delete -f %s` targets a directory and would delete namespaces/CRDs "
                    "with it; delete specific resources by name." % f
                )
            elif os.path.isfile(path):
                try:
                    with open(path, "r", encoding="utf-8", errors="replace") as fh:
                        text = fh.read()
                    if re.search(r"^\s*kind:\s*[\"']?(?:Namespace|CustomResourceDefinition)\b", text, re.M):
                        ctx.add_deny(
                            "`%s` contains a Namespace or CRD; `kubectl delete -f` on it would cascade "
                            "to every workload inside. Delete individual resources instead." % f
                        )
                except Exception:
                    pass
        if via_xargs:
            ctx.add_deny("Bulk `xargs kubectl delete` bypasses per-resource review.")

    if mutating:
        explicit = opt_values(opts, "--context")
        kubeconfig = (opt_values(opts, "--kubeconfig") or [None])[-1]
        context = explicit[-1] if explicit else ctx.kube_context(kubeconfig)
        if context and ctx.protected.search(context) and os.environ.get("CP_ALLOW_PROD_MUTATIONS") != "1":
            ctx.add_deny(
                "kube context `%s` matches CP_PROTECTED_KUBE_CONTEXTS; mutating it from Claude is blocked. "
                "Use /deploy against staging, or the user can run the command themselves (or start "
                "Claude with CP_ALLOW_PROD_MUTATIONS=1 for an approved change window)." % context
            )
        if args and args[0] != sub:
            ctx.add_ask(
                "Mutating `kubectl %s` with global flags before the subcommand (permission prefix "
                "rules cannot match it); confirm the target context/namespace." % sub
            )


def check_helm(args: List[str], ctx: Ctx) -> None:
    pos, opts, _ = parse_cli(args, HELM_VALUE_FLAGS)
    if not pos:
        return
    sub = pos[0]
    mutating = sub in HELM_MUTATING
    if has_opt(opts, "--dry-run"):
        mutating = False
    if not mutating:
        return
    explicit = opt_values(opts, "--kube-context")
    kubeconfig = (opt_values(opts, "--kubeconfig") or [None])[-1]
    context = explicit[-1] if explicit else ctx.kube_context(kubeconfig)
    if context and ctx.protected.search(context) and os.environ.get("CP_ALLOW_PROD_MUTATIONS") != "1":
        ctx.add_deny(
            "kube context `%s` matches CP_PROTECTED_KUBE_CONTEXTS; `helm %s` against it is blocked. "
            "The user can run it themselves or start Claude with CP_ALLOW_PROD_MUTATIONS=1." % (context, sub)
        )
    if args and args[0] != sub:
        ctx.add_ask("Mutating `helm %s` with global flags before the subcommand; confirm the target." % sub)


def check_terraform(args: List[str], ctx: Ctx) -> None:
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 1
    if i >= len(args):
        return
    sub = args[i]
    rest = args[i + 1 :]
    flags: List[str] = []
    pos: List[str] = []
    j = 0
    while j < len(rest):
        a = rest[j]
        if a.startswith("-"):
            norm = a[1:] if a.startswith("--") else a
            flags.append(norm)
            if "=" not in norm and norm in TF_VALUE_FLAGS:
                j += 1
        else:
            pos.append(a)
        j += 1
    names = {f.split("=", 1)[0] for f in flags}
    auto = any(f == "-auto-approve" or (f.startswith("-auto-approve=") and not f.endswith("=false")) for f in flags)
    destroy_flow = (
        "Use `terraform plan -destroy -out=destroy.tfplan`, show the plan to the user, and let them "
        "apply it."
    )

    if sub == "destroy":
        ctx.add_deny("`terraform destroy` tears down billed Lambda Cloud GPU nodes. " + destroy_flow)
        return
    if sub == "apply":
        if auto:
            ctx.add_deny("`-auto-approve` skips human review of infrastructure changes.")
        if "-destroy" in names:
            ctx.add_deny("`terraform apply -destroy` tears down billed GPU nodes. " + destroy_flow)
        if not pos:
            ctx.add_deny(
                "`terraform apply` without a saved plan either waits for interactive input (the Bash "
                "tool has no TTY, so it hangs) or applies an unreviewed plan. Run `terraform plan "
                "-out=tfplan`, summarize it, then `terraform apply tfplan` after the user approves."
            )
        elif not auto:
            ctx.add_ask("`terraform apply %s` changes real Lambda Cloud infrastructure; confirm the plan was reviewed." % pos[0])
        return
    if sub == "state" and pos:
        if pos[0] == "pull":
            ctx.add_deny("`terraform state pull` prints the full state, including sensitive values, into the transcript.")
        elif pos[0] in ("rm", "mv", "push", "replace-provider"):
            ctx.add_ask("`terraform state %s` rewrites state directly; confirm." % pos[0])
        return
    if sub in ("import", "taint", "untaint", "force-unlock"):
        ctx.add_ask("`terraform %s` mutates state; confirm." % sub)
        return
    if sub == "workspace" and pos and pos[0] == "delete":
        ctx.add_ask("`terraform workspace delete` discards a workspace's state; confirm.")
        return
    if sub == "show" and "-json" in names:
        ctx.add_ask("`terraform show -json` prints sensitive values in plain text; confirm you need it.")
    if sub == "output" and ({"-json", "-raw"} & names):
        ctx.add_ask("`terraform output -json/-raw` prints sensitive outputs in plain text; confirm.")


def check_redis(args: List[str], ctx: Ctx) -> None:
    pos, _, _ = parse_cli(args, REDIS_VALUE_FLAGS)
    if not pos:
        return
    cmd = pos[0].upper()
    sub = pos[1].upper() if len(pos) > 1 else ""
    if cmd == "KEYS":
        ctx.add_deny("`KEYS` blocks Redis (shared by the rate limiter and control-plane state); use `redis-cli --scan --pattern ...`.")
    elif cmd in REDIS_FORBIDDEN:
        ctx.add_deny("`redis-cli %s` would wipe or stop the Redis backing tenant budgets and reservations." % cmd)
    elif cmd == "CONFIG" and sub in ("SET", "REWRITE", "RESETSTAT"):
        ctx.add_deny("`CONFIG %s` changes live Redis config (eviction policy must stay noeviction for control-plane state)." % sub)
    elif cmd in ("SCRIPT", "FUNCTION") and sub == "FLUSH":
        ctx.add_deny("`%s FLUSH` removes the Lua token-bucket/reservation scripts in use." % cmd)


def check_compose(args: List[str], ctx: Ctx) -> None:
    pos, opts, _ = parse_cli(args, COMPOSE_VALUE_FLAGS)
    if not pos or pos[0] != "down":
        return
    if has_opt(opts, "-v", "--volumes"):
        ctx.add_ask("`docker compose down -v` deletes the stack's named volumes (Prometheus, Grafana and Redis data); confirm.")
    if has_opt(opts, "--rmi"):
        ctx.add_ask("`docker compose down --rmi` deletes the stack's images (rebuilds take minutes); confirm.")


def check_docker(args: List[str], ctx: Ctx) -> None:
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in DOCKER_VALUE_FLAGS else 1
    if i >= len(args):
        return
    sub, rest = args[i], args[i + 1 :]
    if sub == "compose":
        check_compose(rest, ctx)
    elif sub == "system" and rest[:1] == ["prune"]:
        ctx.add_ask("`docker system prune` removes stopped containers, networks, build cache and images (volumes too with --volumes), including ones unrelated to this project; confirm.")
    elif sub == "volume" and rest[:1] and rest[0] in ("rm", "remove", "prune"):
        ctx.add_ask("`docker volume %s` permanently deletes volume data; confirm." % rest[0])
    elif sub == "image" and rest[:1] == ["prune"] and any(a in ("-a", "--all") for a in rest):
        ctx.add_ask("`docker image prune -a` removes every unused image, including pinned vLLM/Mooncake pulls; confirm.")
    elif sub == "push" and i > 0:
        ctx.add_ask("`docker push` with global flags before the subcommand (permission prefix rules cannot match it); confirm the registry and tag.")


def check_kind(args: List[str], ctx: Ctx) -> None:
    pos, opts, _ = parse_cli(args, KIND_VALUE_FLAGS)
    if len(pos) < 2 or pos[0] != "delete" or pos[1] not in ("cluster", "clusters"):
        return
    if has_opt(opts, "--all", "-A"):
        ctx.add_ask("`kind delete clusters --all` removes every kind cluster on this machine, not only llm-cp-dev; confirm.")
    else:
        name = (opt_values(opts, "-n", "--name") or pos[2:] or ["kind"])[-1]
        ctx.add_ask("`kind delete` destroys the local cluster `%s` and everything deployed in it; confirm." % name)


def check_rm(args: List[str], ctx: Ctx) -> None:
    recursive = False
    targets: List[str] = []
    end = False
    for a in args:
        if not end and a == "--":
            end = True
            continue
        if not end and a.startswith("--"):
            if a == "--recursive":
                recursive = True
            continue
        if not end and a.startswith("-") and len(a) > 1:
            if "r" in a[1:] or "R" in a[1:]:
                recursive = True
            continue
        targets.append(a)
    if not recursive:
        return
    proj = os.path.normcase(os.path.abspath(ctx.project))
    for t in targets:
        stripped = t.rstrip("/\\") or t
        name = stripped.replace("\\", "/").rsplit("/", 1)[-1]
        if RM_DANGEROUS_RE.match(t) or name in (".git", ".claude"):
            ctx.add_deny("Recursive delete of `%s` is blocked (root, home, project, .git or .claude)." % t)
            continue
        if t.startswith(("~", "$")):
            continue
        resolved = os.path.normcase(os.path.abspath(os.path.join(ctx.cwd, t)))
        if resolved == proj or proj.startswith(resolved.rstrip("\\/") + os.sep):
            ctx.add_deny("Recursive delete of `%s` would remove the project root or one of its parents." % t)


def check_git(args: List[str], ctx: Ctx) -> None:
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in ("-C", "-c") else 1
    if i >= len(args) or args[i] != "push":
        return
    rest = args[i + 1 :]
    value_flags = {"-o", "--push-option", "--repo", "--receive-pack", "--exec"}
    pos: List[str] = []
    flags: List[str] = []
    j = 0
    while j < len(rest):
        a = rest[j]
        if a.startswith("-"):
            flags.append(a)
            if a in value_flags:
                j += 1
        else:
            pos.append(a)
        j += 1
    force = any(
        f in ("--force", "--force-with-lease", "--force-if-includes")
        or f.startswith("--force-with-lease=")
        or re.match(r"^-[A-Za-z]*f[A-Za-z]*$", f)
        for f in flags
    )
    if "--mirror" in flags:
        ctx.add_deny("`git push --mirror` overwrites every remote ref.")
        return
    refspecs = pos[1:]
    plus = any(r.startswith("+") for r in refspecs)
    deleting = "--delete" in flags or "-d" in flags or any(r.startswith(":") for r in refspecs)
    targets = refspecs or [ctx.git_branch() or ""]
    hits_main = any(re.search(r"(?:^|[:/+])(?:main|master)$", r) for r in targets)
    if hits_main and (force or plus):
        ctx.add_deny("Force-pushing to main/master rewrites shared history; push a branch and open a PR.")
    if hits_main and deleting:
        ctx.add_deny("Deleting the remote main/master branch is blocked.")


def check_env_dump(tool: str, args: List[str], seg: str, ctx: Ctx) -> None:
    if tool in ("echo", "printf") and SECRET_VAR_RE.search(seg):
        ctx.add_deny("Printing a secret-looking variable (KEY/TOKEN/SECRET/PASSWORD) leaks it into the transcript; check presence with `[ -n \"$VAR\" ] && echo set`.")
    elif tool == "printenv" and (not args or any(SECRET_NAME_RE.match(a) for a in args)):
        ctx.add_deny("`printenv` without a specific non-secret name dumps credentials (Lambda API key, HF token).")
    elif tool == "set" and not args:
        ctx.add_deny("Bare `set` dumps every shell variable, including credentials.")
    elif tool in ("export", "declare", "typeset") and (not args or all(a in ("-p", "-x", "-px", "-xp") for a in args)):
        ctx.add_deny("`%s %s` dumps exported variables, including credentials." % (tool, " ".join(args)))


def analyze_tokens(tokens: Sequence[str], ctx: Ctx, depth: int, seg: str = "") -> Optional[str]:
    """Check one simple command. Returns the resolved tool name for pipeline checks."""
    if depth > MAX_DEPTH:
        return None
    toks, via_xargs, bare_env = strip_wrappers(tokens)
    if bare_env:
        ctx.add_deny("Bare `env` dumps every environment variable, including credentials.")
        return "env"
    if not toks:
        return None
    tool = base(toks[0])
    args = list(toks[1:])
    seg = seg or " ".join(tokens)

    if tool in SHELLS:
        for k, a in enumerate(args):
            if (re.match(r"^-[A-Za-z]*c[A-Za-z]*$", a) or a.lower() in ("-command", "-c")) and k + 1 < len(args):
                analyze_command(args[k + 1], ctx, depth + 1)
                break
    elif tool == "ssh":
        k = 0
        while k < len(args) and args[k].startswith("-"):
            k += 2 if args[k] in SSH_VALUE_FLAGS else 1
        if k + 1 < len(args):
            analyze_command(" ".join(args[k + 1 :]), ctx, depth + 1)
    elif tool == "kubectl":
        check_kubectl(args, ctx, via_xargs, depth)
    elif tool == "helm":
        check_helm(args, ctx)
    elif tool == "terraform":
        check_terraform(args, ctx)
    elif tool == "redis-cli":
        check_redis(args, ctx)
    elif tool == "docker":
        check_docker(args, ctx)
    elif tool == "docker-compose":
        check_compose(args, ctx)
    elif tool == "kind":
        check_kind(args, ctx)
    elif tool == "rm":
        check_rm(args, ctx)
    elif tool == "git":
        check_git(args, ctx)
    else:
        check_env_dump(tool, args, seg, ctx)

    if tool in READERS:
        secrets = [a for a in args if not a.startswith("-") and is_secret_path(a)]
        if secrets:
            ctx.add_deny(
                "Reading `%s` would print credentials/state into the transcript. Inspect the "
                "matching `.example` file, or ask the user for the specific non-secret value."
                % ", ".join(secrets)
            )
    return tool


def analyze_command(cmd: str, ctx: Ctx, depth: int = 0) -> None:
    if depth > MAX_DEPTH or not cmd.strip():
        return
    if re.search(r"/proc/[^\s]*/environ", cmd):
        ctx.add_deny("Reading /proc/*/environ dumps process credentials.")
    if re.search(r"(?:^|[\s;&|(])(?:ba|z|da|k)?sh\s+(?:-\w+\s+)*<\(\s*(?:curl|wget)\b", cmd) or re.search(
        r"(?:ba|z|da|k)?sh\s+-c\s+[\"']?\$\(\s*(?:curl|wget)\b", cmd
    ):
        ctx.add_deny("Executing a remotely fetched script (`sh <(curl ...)`) is blocked; download, review, then run.")
    for body in extract_substitutions(cmd):
        analyze_command(body, ctx, depth + 1)

    segments = split_segments(cmd)
    prev_tool: Optional[str] = None
    prev_op = ""
    for seg, op in segments:
        tool = analyze_tokens(tokenize(seg), ctx, depth, seg)
        if prev_op == "|" and prev_tool in ("curl", "wget") and tool in (SHELLS | INTERPRETERS):
            ctx.add_deny("Piping `%s` into `%s` executes unreviewed remote code; download, review, then run." % (prev_tool, tool))
        prev_tool, prev_op = tool, op


def main() -> int:
    event = read_event()
    if event.get("tool_name") not in (None, "Bash"):
        return 0
    command = str((event.get("tool_input") or {}).get("command") or "")
    if not command.strip():
        return 0
    project = project_dir(event)
    cwd = str(event.get("cwd") or project)
    ctx = Ctx(cwd, project)
    analyze_command(command, ctx)
    if ctx.deny:
        emit_pretool_decision("deny", "Blocked by .claude/hooks/guard_bash.py: " + " | ".join(ctx.deny))
    elif ctx.ask:
        emit_pretool_decision("ask", "guard_bash: " + " | ".join(ctx.ask))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # fail open: never block Bash on a hook bug
        sys.stderr.write("guard_bash.py internal error (allowing command): %r\n" % (exc,))
        sys.exit(0)
