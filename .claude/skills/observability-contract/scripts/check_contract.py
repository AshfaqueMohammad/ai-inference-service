#!/usr/bin/env python3
"""Check the repository against metrics_catalog.json (the machine-readable CLAUDE.md contract).

Sections (each is skipped when its files do not exist yet):
  code       prometheus_client declarations in control_plane/ (names, types, labels, buckets,
             duplicates, allowed modules), label enum values, rejection reasons and headers
  alerts     the four mandatory PrometheusRule alerts: expression fragments, severity, `for: 2m`
  k8s        ServiceMonitor/PodMonitor scrape targets + DCGM 1s interval, DCGM profiling fields,
             vLLM/Mooncake manifest settings including the required `vllm/vllm:v0.34.0` (or
             `vllm/vllm-openai:v0.34.0`) image
             (RDMA resource only warned, since it is conditional), invalid `https://nvidia.com`
             GPU resource name
  dashboard  Grafana dashboard coverage of every llm_cp_* metric and the CLAUDE.md sections
  legacy     pre-V1 vLLM metric names or names vLLM v0.34.0 does not export (k8s/, control_plane/,
             fakes/, dev/)
  fakes      hardware-free stack (CLAUDE.md Part 4): fake vLLM worker declares every
             vllm_exported_metrics name, fake DCGM emits the DCGM fields, and fake/reference
             images never appear in k8s/ outside k8s/overlays/dev-fake/

The alerts and k8s sections read base manifests only (k8s/overlays/ holds partial patches);
legacy and fakes also scan overlays.

Usage:
  python check_contract.py [--root DIR] [--section all|code|alerts|k8s|dashboard|legacy|fakes]
                           [--allow-missing] [--strict] [--json] [--summary]

Exit status 1 when errors remain (warnings too with --strict). `--allow-missing` downgrades
`missing_*` findings (not yet implemented items) to warnings for incremental development.
Stdlib only; uses PyYAML for structural scrape checks when it is installed.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CATALOG = os.path.join(os.path.dirname(HERE), "metrics_catalog.json")
METRIC_CTORS = {"Counter": "counter", "Gauge": "gauge", "Histogram": "histogram", "Summary": "summary", "Info": "info", "Enum": "enum"}
UNRESOLVED = object()
SECTIONS = ("code", "alerts", "k8s", "dashboard", "legacy", "fakes")


class Report:
    def __init__(self) -> None:
        self.errors: List[Dict[str, str]] = []
        self.warnings: List[Dict[str, str]] = []
        self.skipped: List[Dict[str, str]] = []
        self.notes: List[str] = []

    def error(self, section: str, code: str, message: str) -> None:
        self.errors.append({"section": section, "code": code, "message": message})

    def warn(self, section: str, code: str, message: str) -> None:
        self.warnings.append({"section": section, "code": code, "message": message})

    def skip(self, section: str, reason: str) -> None:
        self.skipped.append({"section": section, "reason": reason})


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def rel(path: str, root: str) -> str:
    return os.path.relpath(path, root).replace("\\", "/")


def walk_files(base: str, exts: Tuple[str, ...], exclude_dirs: Iterable[str] = ()) -> List[str]:
    out: List[str] = []
    if not os.path.isdir(base):
        return out
    excl = set(exclude_dirs) | {"__pycache__", ".venv", "node_modules", ".git"}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in excl]
        for f in filenames:
            if f.endswith(exts):
                out.append(os.path.join(dirpath, f))
    return sorted(out)


# --------------------------------------------------------------------------- code


def resolve(node: Optional[ast.AST], consts: Dict[str, Any]) -> Any:
    if node is None:
        return UNRESOLVED
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return consts.get(node.id, UNRESOLVED)
    if isinstance(node, (ast.Tuple, ast.List)):
        vals = [resolve(e, consts) for e in node.elts]
        return UNRESOLVED if any(v is UNRESOLVED for v in vals) else list(vals)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = resolve(node.operand, consts)
        return -v if isinstance(v, (int, float)) else UNRESOLVED
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = resolve(node.left, consts), resolve(node.right, consts)
        if a is UNRESOLVED or b is UNRESOLVED:
            return UNRESOLVED
        try:
            return a + b
        except TypeError:
            return UNRESOLVED
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("float", "tuple", "list") and len(node.args) == 1:
        v = resolve(node.args[0], consts)
        if v is UNRESOLVED:
            return UNRESOLVED
        try:
            return float(v) if node.func.id == "float" else list(v)
        except (TypeError, ValueError):
            return UNRESOLVED
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math" and node.attr == "inf":
        return math.inf
    return UNRESOLVED


def module_consts(tree: ast.Module, seed: Dict[str, Any]) -> Dict[str, Any]:
    consts = dict(seed)
    for stmt in tree.body:
        targets: List[ast.expr] = []
        value: Optional[ast.expr] = None
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        for t in targets:
            if isinstance(t, ast.Name):
                v = resolve(value, consts)
                if v is not UNRESOLVED:
                    consts[t.id] = v
    return consts


def dotted_module(path: str, root: str) -> str:
    r = rel(path, root)
    if r.endswith("/__init__.py"):
        r = r[: -len("/__init__.py")]
    elif r.endswith(".py"):
        r = r[:-3]
    return r.replace("/", ".")


def prom_aliases(tree: ast.Module) -> Tuple[Dict[str, str], Set[str]]:
    """Return ({local_name: ctor}, {module aliases of prometheus_client})."""
    names: Dict[str, str] = {}
    modules: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "prometheus_client":
            for a in node.names:
                if a.name in METRIC_CTORS:
                    names[a.asname or a.name] = a.name
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "prometheus_client":
                    modules.add(a.asname or a.name)
    return names, modules


def call_arg(call: ast.Call, idx: int, kw: str) -> Optional[ast.expr]:
    for k in call.keywords:
        if k.arg == kw:
            return k.value
    if len(call.args) > idx:
        return call.args[idx]
    return None


def exported_name(raw: str, ctype: str, namespace: str, subsystem: str, unit: str) -> str:
    full = "_".join(p for p in (namespace, subsystem, raw) if p)
    if unit and not full.endswith("_" + unit):
        full += "_" + unit
    if ctype == "counter":
        if full.endswith("_total"):
            full = full[: -len("_total")]
        full += "_total"
    return full


def check_code(root: str, catalog: Dict[str, Any], report: Report) -> None:
    base = os.path.join(root, "control_plane")
    files = [f for f in walk_files(base, (".py",), exclude_dirs=("tests",))]
    if not files:
        report.skip("code", "control_plane/ has no Python files yet")
        return

    trees: Dict[str, ast.Module] = {}
    for f in files:
        try:
            trees[f] = ast.parse(read_text(f), filename=f)
        except SyntaxError as exc:
            report.error("code", "syntax_error", "%s:%s cannot be parsed: %s" % (rel(f, root), exc.lineno, exc.msg))
    own: Dict[str, Dict[str, Any]] = {dotted_module(f, root): module_consts(t, {}) for f, t in trees.items()}

    declared: Dict[str, List[Dict[str, Any]]] = {}
    string_constants: Set[str] = set()
    for f, tree in trees.items():
        seed: Dict[str, Any] = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module and node.module in own:
                for a in node.names:
                    if a.name in own[node.module]:
                        seed[a.asname or a.name] = own[node.module][a.name]
        consts = module_consts(tree, seed)
        names, modules = prom_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                string_constants.add(node.value)
            if not isinstance(node, ast.Call):
                continue
            ctor = None
            if isinstance(node.func, ast.Name) and node.func.id in names:
                ctor = names[node.func.id]
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in modules
                and node.func.attr in METRIC_CTORS
            ):
                ctor = node.func.attr
            if ctor is None:
                continue
            ctype = METRIC_CTORS[ctor]
            where = "%s:%d" % (rel(f, root), node.lineno)
            raw = resolve(call_arg(node, 0, "name"), consts)
            if not isinstance(raw, str):
                report.warn("code", "unresolved_value", "%s: metric name is not a literal or module constant; cannot verify." % where)
                continue
            parts = []
            for idx, kw in ((3, "namespace"), (4, "subsystem"), (5, "unit")):
                v = resolve(call_arg(node, idx, kw), consts) if call_arg(node, idx, kw) is not None else ""
                parts.append(v if isinstance(v, str) else "")
            name = exported_name(raw, ctype, parts[0], parts[1], parts[2])
            labels_node = call_arg(node, 2, "labelnames")
            labels = resolve(labels_node, consts) if labels_node is not None else []
            buckets: Any = "default"
            if ctype == "histogram":
                bn = call_arg(node, 8, "buckets")
                buckets = resolve(bn, consts) if bn is not None else "default"
            declared.setdefault(name, []).append(
                {"type": ctype, "labels": labels, "buckets": buckets, "where": where, "file": rel(f, root)}
            )

    allowed = set(catalog.get("allowed_metric_modules", []))
    by_name = {m["name"]: m for m in catalog["metrics"]}
    matched: Set[str] = set()
    for name, decls in sorted(declared.items()):
        if len(decls) > 1:
            report.error("code", "duplicate_metric", "%s declared %d times (%s); declare once in a build_metrics(registry) factory." % (name, len(decls), ", ".join(d["where"] for d in decls)))
        d = decls[0]
        spec = by_name.get(name)
        if spec is None and d["type"] == "counter" and name.endswith("_total"):
            spec = by_name.get(name[: -len("_total")])
        if spec is None:
            if name.startswith("llm_cp_"):
                report.warn("code", "unknown_metric", "%s at %s is not in CLAUDE.md/metrics_catalog.json; add it via /add-metric or remove it." % (name, d["where"]))
            continue
        matched.add(spec["name"])
        if d["file"] not in allowed:
            report.warn("code", "metric_outside_allowed_module", "%s declared in %s; CLAUDE.md places metrics in %s." % (name, d["where"], spec.get("module")))
        if d["type"] != spec["type"]:
            report.error("code", "type_mismatch", "%s at %s is a %s; CLAUDE.md requires a %s." % (name, d["where"], d["type"], spec["type"]))
        if not spec.get("labels_unspecified"):
            if d["labels"] is UNRESOLVED:
                report.warn("code", "unresolved_value", "%s at %s: labelnames not resolvable statically." % (name, d["where"]))
            elif sorted(d["labels"]) != sorted(spec["labels"]):
                report.error("code", "label_mismatch", "%s at %s has labels %s; CLAUDE.md requires %s." % (name, d["where"], list(d["labels"]), spec["labels"]))
        if spec["type"] == "histogram":
            want = [float(b) for b in spec["buckets"]]
            got = d["buckets"]
            if got == "default":
                report.error("code", "bucket_mismatch", "%s at %s uses default buckets; CLAUDE.md requires %s." % (name, d["where"], spec["buckets"]))
            elif got is UNRESOLVED:
                report.warn("code", "unresolved_value", "%s at %s: buckets not resolvable statically." % (name, d["where"]))
            else:
                vals = [float(b) for b in got]
                if vals and math.isinf(vals[-1]):
                    vals = vals[:-1]
                if vals != want:
                    report.error("code", "bucket_mismatch", "%s at %s has buckets %s; CLAUDE.md requires %s." % (name, d["where"], got, spec["buckets"]))
        for label, values in (spec.get("label_values") or {}).items():
            unused = [v for v in values if v not in string_constants]
            if unused:
                report.warn("code", "enum_value_unused", "%s{%s}: value(s) %s never appear as string literals in control_plane/ (StrEnum values should equal the spec strings)." % (name, label, unused))

    for m in catalog["metrics"]:
        if m["name"] not in matched:
            report.error("code", "missing_metric", "%s (%s %s) not declared; expected in %s." % (m["name"], m["type"], m.get("spec", ""), m.get("module")))
    for stage, reasons in catalog.get("rejection_reasons", {}).items():
        missing = [r for r in reasons if r not in string_constants]
        if missing:
            report.error("code", "missing_rejection_reason", "stage=%s reason(s) %s not found as string literals." % (stage, missing))
    lowered = {s.lower() for s in string_constants}
    missing_headers = [h for h in catalog.get("rejection_headers", []) if h.lower() not in lowered]
    if missing_headers:
        report.error("code", "missing_rejection_header", "rejection header(s) %s not found as string literals." % missing_headers)
    report.notes.append("code: %d/%d catalog metrics declared" % (len(matched), len(catalog["metrics"])))


# --------------------------------------------------------------------------- alerts


def norm_expr(s: str) -> str:
    return re.sub(r"\s+", "", s.replace('\\"', '"'))


def k8s_yaml_files(root: str, include_overlays: bool = False) -> List[str]:
    files = walk_files(os.path.join(root, "k8s"), (".yaml", ".yml"))
    if include_overlays:
        return files
    overlays = os.path.join(root, "k8s", "overlays") + os.sep
    return [f for f in files if not f.startswith(overlays)]


def check_alerts(root: str, catalog: Dict[str, Any], report: Report) -> None:
    files = k8s_yaml_files(root)
    rule_texts = []
    for f in files:
        t = read_text(f)
        if re.search(r"^\s*kind:\s*PrometheusRule\b", t, re.M):
            rule_texts.append(t)
    monitoring = os.path.join(root, "k8s", "monitoring.yaml")
    if not rule_texts:
        if os.path.isfile(monitoring):
            for a in catalog["alerts"]:
                report.error("alerts", "missing_alert", "%s: no PrometheusRule found in k8s/ (CLAUDE.md requires it in k8s/monitoring.yaml)." % a["name"])
        else:
            report.skip("alerts", "k8s/monitoring.yaml not created yet")
        return
    text = "\n".join(rule_texts)
    starts = [(m.group(1), m.start()) for m in re.finditer(r"^\s*-\s*alert:\s*[\"']?([A-Za-z0-9_]+)", text, re.M)]
    stops = sorted(
        [m.start() for m in re.finditer(r"^---\s*$|^\s*-\s*(?:record|alert):|^\s*-\s*name:", text, re.M)]
    )
    blocks: Dict[str, str] = {}
    for name, start in starts:
        end = next((s for s in stops if s > start), len(text))
        blocks[name] = text[start:end]
    for a in catalog["alerts"]:
        block = blocks.get(a["name"])
        if block is None:
            report.error("alerts", "missing_alert", "%s (%s) not defined." % (a["name"], a["severity"]))
            continue
        nb = norm_expr(block)
        for frag in a["expr_fragments"]:
            if norm_expr(frag) not in nb:
                report.error("alerts", "alert_expr_mismatch", "%s: expression must contain (whitespace-insensitive) `%s`." % (a["name"], frag))
        m_for = re.search(r"^\s*for:\s*[\"']?([0-9a-z]+)", block, re.M)
        if not m_for or m_for.group(1) != a["for"]:
            report.error("alerts", "alert_for_mismatch", "%s: `for:` must be %s (found %s)." % (a["name"], a["for"], m_for.group(1) if m_for else "none"))
        m_sev = re.search(r"severity:\s*[\"']?([A-Za-z]+)", block)
        if not m_sev or m_sev.group(1) != a["severity"]:
            report.error("alerts", "alert_severity_mismatch", "%s: severity must be %s (found %s)." % (a["name"], a["severity"], m_sev.group(1) if m_sev else "none"))
        for token in a.get("expr_should_reference", []):
            if norm_expr(token) not in nb:
                report.warn("alerts", "alert_clause_incomplete", "%s: expected the GPU-limiter clause to reference `%s`." % (a["name"], token))


# --------------------------------------------------------------------------- k8s


def load_yaml_docs(files: Sequence[str]) -> Optional[List[Tuple[str, Dict[str, Any]]]]:
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return None
    docs: List[Tuple[str, Dict[str, Any]]] = []
    for f in files:
        try:
            for d in yaml.safe_load_all(read_text(f)):
                if isinstance(d, dict):
                    docs.append((f, d))
        except Exception:
            continue
    return docs


def check_k8s(root: str, catalog: Dict[str, Any], report: Report) -> None:
    files = k8s_yaml_files(root)
    if not files:
        report.skip("k8s", "k8s/ has no manifests yet")
        return
    texts = {f: read_text(f) for f in files}
    for f, t in texts.items():
        for lineno, line in enumerate(t.splitlines(), 1):
            if re.search(r"https://nvidia\.com(?!/)", line):
                report.error("k8s", "gpu_resource_typo", "%s:%d uses `https://nvidia.com`; the resource is `nvidia.com/gpu`." % (rel(f, root), lineno))

    for path, required in catalog.get("vllm_manifest_requirements", {}).items():
        full = os.path.join(root, path)
        if path.startswith("_") or not os.path.isfile(full):
            continue
        t = read_text(full)
        for token in required:
            options = token if isinstance(token, list) else [token]
            if not any(option in t for option in options):
                wanted = " or ".join("`%s`" % option for option in options)
                report.error("k8s", "manifest_setting_absent", "%s must include %s (CLAUDE.md Part 2)." % (path, wanted))

    conditional = catalog.get("vllm_manifest_conditional", {})
    condition = conditional.get("_condition", "conditional requirement")
    for path, tokens in conditional.items():
        full = os.path.join(root, path)
        if path.startswith("_") or not os.path.isfile(full):
            continue
        t = read_text(full)
        for token in tokens:
            if token not in t:
                report.warn("k8s", "manifest_setting_conditional", "%s does not include `%s`; %s." % (path, token, condition))

    dcgm = os.path.join(root, "k8s", "dcgm-exporter.yaml")
    if os.path.isfile(dcgm):
        t = read_text(dcgm)
        for fld in catalog.get("dcgm_required_fields", []):
            if fld not in t:
                report.error("k8s", "dcgm_field_absent", "k8s/dcgm-exporter.yaml must enable %s." % fld)
        rec = [fld for fld in catalog.get("dcgm_recommended_fields", []) if fld not in t]
        if rec:
            report.warn("k8s", "dcgm_field_recommended", "k8s/dcgm-exporter.yaml: consider PCIe counters %s." % rec)

    monitor_files = [f for f, t in texts.items() if re.search(r"^\s*kind:\s*(?:ServiceMonitor|PodMonitor)\b", t, re.M) or "scrape_configs" in t]
    if not monitor_files:
        if os.path.isfile(os.path.join(root, "k8s", "monitoring.yaml")):
            for tgt in catalog.get("scrape_targets", []):
                report.error("k8s", "missing_scrape_target", "no ServiceMonitor/PodMonitor/scrape_config for %s:%d%s." % (tgt["service"], tgt["port"], tgt["path"]))
        else:
            report.skip("k8s", "scrape checks: k8s/monitoring.yaml not created yet")
        return

    docs = load_yaml_docs(files)
    if docs is None:
        joined = "\n".join(texts[f] for f in monitor_files)
        for tgt in catalog.get("scrape_targets", []):
            if tgt["service"] not in joined:
                report.warn("k8s", "scrape_target_unverified", "%s not referenced by any monitor (install PyYAML for structural checks)." % tgt["service"])
        if not re.search(r"interval:\s*[\"']?1s\b", joined):
            report.warn("k8s", "scrape_interval_unverified", "no `interval: 1s` found for dcgm-exporter (install PyYAML for structural checks).")
        return

    monitors = [(f, d) for f, d in docs if d.get("kind") in ("ServiceMonitor", "PodMonitor")]
    static_text = "\n".join(texts[f] for f in monitor_files)
    for tgt in catalog.get("scrape_targets", []):
        svc = tgt["service"]
        match = None
        for f, d in monitors:
            meta = d.get("metadata") or {}
            spec = d.get("spec") or {}
            sel = ((spec.get("selector") or {}).get("matchLabels") or {})
            if svc in str(meta.get("name", "")) or svc in [str(v) for v in sel.values()]:
                match = (f, d)
                break
        if match is None:
            if "%s:%d" % (svc, tgt["port"]) in static_text:
                continue
            report.error("k8s", "missing_scrape_target", "no ServiceMonitor/PodMonitor selects %s (port %d, path %s)." % (svc, tgt["port"], tgt["path"]))
            continue
        spec = match[1].get("spec") or {}
        eps = spec.get("endpoints") or spec.get("podMetricsEndpoints") or []
        if not eps:
            report.error("k8s", "scrape_endpoint_absent", "%s monitor has no endpoints." % svc)
            continue
        paths = {str(e.get("path", "/metrics")) for e in eps if isinstance(e, dict)}
        if tgt["path"] not in paths:
            report.error("k8s", "scrape_path_mismatch", "%s monitor scrapes %s; CLAUDE.md requires %s." % (svc, sorted(paths), tgt["path"]))
        if "interval" in tgt:
            intervals = {str(e.get("interval", "")) for e in eps if isinstance(e, dict)}
            if tgt["interval"] not in intervals:
                report.error("k8s", "scrape_interval_mismatch", "%s monitor interval %s; CLAUDE.md requires %s." % (svc, sorted(intervals) or ["<default>"], tgt["interval"]))
        ports = set()
        for _, d in docs:
            if d.get("kind") == "Service" and str((d.get("metadata") or {}).get("name", "")) == svc:
                for p in ((d.get("spec") or {}).get("ports") or []):
                    if isinstance(p, dict):
                        ports.add(p.get("port"))
        if ports and tgt["port"] not in ports:
            report.error("k8s", "service_port_mismatch", "Service %s exposes ports %s; CLAUDE.md scrapes %d." % (svc, sorted(ports, key=str), tgt["port"]))
        elif not ports:
            report.warn("k8s", "service_port_unverified", "Service %s not found in k8s/; cannot verify port %d." % (svc, tgt["port"]))


# --------------------------------------------------------------------------- dashboard


def dashboard_texts(root: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    mon = os.path.join(root, "k8s", "monitoring.yaml")
    if os.path.isfile(mon):
        for doc in re.split(r"^---\s*$", read_text(mon), flags=re.M):
            if '"panels"' in doc or re.search(r"^\s*panels:", doc, re.M):
                out.append(("k8s/monitoring.yaml", doc))
    for f in walk_files(os.path.join(root, "k8s", "dashboards"), (".json", ".yaml", ".yml")):
        out.append((rel(f, root), read_text(f)))
    return out


def check_dashboard(root: str, catalog: Dict[str, Any], report: Report) -> None:
    docs = dashboard_texts(root)
    if not docs:
        report.skip("dashboard", "no Grafana dashboard (ConfigMap with \"panels\") found yet")
        return
    text = "\n".join(t for _, t in docs)
    used = set(re.findall(r"llm_cp_[a-z0-9_]+", text))
    for m in catalog["metrics"]:
        n = m["name"]
        variants = {n, n + "_bucket", n + "_sum", n + "_count"}
        if not (variants & used):
            report.warn("dashboard", "missing_dashboard_metric", "%s is not visualized in any dashboard panel." % n)
    low = text.lower()
    for s in catalog.get("dashboard_sections", []):
        if not any(k.lower() in low for k in s["keywords"]):
            report.warn("dashboard", "missing_dashboard_section", "no panel/row matching CLAUDE.md section \"%s\"." % s["title"])
    if "jain" not in low:
        report.warn("dashboard", "missing_dashboard_section", "no Jain's Fairness Index panel (J = (Σx)^2 / (n·Σx^2) over llm_cp_tenant_compute_tokens_total).")


# --------------------------------------------------------------------------- legacy


def check_legacy(root: str, catalog: Dict[str, Any], report: Report) -> None:
    files = (
        k8s_yaml_files(root, include_overlays=True)
        + walk_files(os.path.join(root, "k8s", "dashboards"), (".json",))
        + walk_files(os.path.join(root, "control_plane"), (".py",), exclude_dirs=("tests",))
        + walk_files(os.path.join(root, "fakes"), (".py", ".yaml", ".yml"), exclude_dirs=("tests",))
        + walk_files(os.path.join(root, "dev"), (".yaml", ".yml", ".json"))
    )
    if not files:
        report.skip("legacy", "no manifests, control-plane code or fakes yet")
        return
    legacy = catalog.get("vllm_legacy_metric_names", {})
    patterns = {
        old: re.compile(r"(?<![\w:])(?:vllm:)?%s(?:_bucket|_sum|_count|_total)?(?!\w)" % re.escape(old.split(":", 1)[-1]))
        for old in legacy
    }
    for f in files:
        t = read_text(f)
        for old, new in legacy.items():
            if patterns[old].search(t):
                report.warn("legacy", "legacy_vllm_metric", "%s references `%s`, which vLLM v0.34.0 does not export; use %s." % (rel(f, root), old, new))


# --------------------------------------------------------------------------- fakes


def check_fakes(root: str, catalog: Dict[str, Any], report: Report) -> None:
    fs = catalog.get("fake_stack", {})
    overlay = fs.get("dev_overlay_dir", "k8s/overlays/dev-fake").rstrip("/") + "/"
    patterns = fs.get("fake_image_patterns", [])
    k8s_files = k8s_yaml_files(root, include_overlays=True)
    for f in k8s_files:
        r = rel(f, root)
        if r.startswith(overlay):
            continue
        for lineno, line in enumerate(read_text(f).splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            for p in patterns:
                if p in line:
                    report.error("fakes", "fake_image_outside_dev_overlay", "%s:%d references `%s`; fake and reference images belong only in %s, fakes/, dev/ and tests (CLAUDE.md Part 4 §5)." % (r, lineno, p, overlay.rstrip("/")))

    vdir = os.path.join(root, *fs.get("fake_vllm_dir", "fakes/vllm_worker").split("/"))
    ddir = os.path.join(root, *fs.get("fake_dcgm_dir", "fakes/dcgm").split("/"))
    vfiles = walk_files(vdir, (".py",), exclude_dirs=("tests",))
    dfiles = walk_files(ddir, (".py",), exclude_dirs=("tests",))
    if not vfiles and not dfiles:
        report.skip("fakes", "fakes/vllm_worker and fakes/dcgm not created yet" + ("" if k8s_files else "; no k8s/ manifests either"))
        return
    if vfiles:
        text = "\n".join(read_text(f) for f in vfiles)
        for m in catalog.get("vllm_exported_metrics", {}).get("metrics", []):
            name = m["name"]
            if not re.search(r"[\"']%s(?:_total)?[\"']" % re.escape(name), text):
                report.error("fakes", "missing_fake_metric", "%s: the fake vLLM worker does not declare `%s` (%s); declare it as a full string literal with the v0.34.0 type and labels." % (fs.get("fake_vllm_dir", "fakes/vllm_worker"), name, m["type"]))
    else:
        report.skip("fakes", "fakes/vllm_worker not created yet")
    if dfiles:
        text = "\n".join(read_text(f) for f in dfiles)
        for fld in catalog.get("dcgm_required_fields", []):
            if fld not in text:
                report.error("fakes", "missing_fake_dcgm_field", "%s does not emit %s." % (fs.get("fake_dcgm_dir", "fakes/dcgm"), fld))
        for fld in catalog.get("dcgm_recommended_fields", []):
            if fld not in text:
                report.warn("fakes", "fake_dcgm_field_recommended", "%s does not emit %s (recommended)." % (fs.get("fake_dcgm_dir", "fakes/dcgm"), fld))
    else:
        report.skip("fakes", "fakes/dcgm not created yet")


# --------------------------------------------------------------------------- main


def print_summary(catalog: Dict[str, Any]) -> None:
    for m in catalog["metrics"]:
        labels = "(labels unspecified)" if m.get("labels_unspecified") else ",".join(m["labels"])
        extra = (" buckets=%s" % m["buckets"]) if "buckets" in m else ""
        print("%-44s %-9s %s%s" % (m["name"], m["type"], labels, extra))
    print()
    for stage, reasons in catalog["rejection_reasons"].items():
        print("reject stage=%-6s %s" % (stage, ", ".join(reasons)))
    print()
    for a in catalog["alerts"]:
        print("alert %-28s severity=%-8s for=%s" % (a["name"], a["severity"], a["for"]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--catalog", default=DEFAULT_CATALOG)
    ap.add_argument("--section", action="append", choices=("all",) + SECTIONS)
    ap.add_argument("--allow-missing", action="store_true", help="downgrade missing_* findings to warnings")
    ap.add_argument("--strict", action="store_true", help="treat warnings as errors")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--summary", action="store_true", help="print the catalog compactly and exit")
    args = ap.parse_args(argv)

    with open(args.catalog, "r", encoding="utf-8") as fh:
        catalog = json.load(fh)
    if args.summary:
        print_summary(catalog)
        return 0

    root = os.path.abspath(args.root)
    sections = SECTIONS if not args.section or "all" in args.section else tuple(args.section)
    report = Report()
    checks = {"code": check_code, "alerts": check_alerts, "k8s": check_k8s, "dashboard": check_dashboard, "legacy": check_legacy, "fakes": check_fakes}
    for s in sections:
        checks[s](root, catalog, report)

    if args.allow_missing:
        moved = [e for e in report.errors if e["code"].startswith("missing_")]
        report.errors = [e for e in report.errors if not e["code"].startswith("missing_")]
        report.warnings.extend(moved)

    failed = bool(report.errors) or (args.strict and bool(report.warnings))
    if args.json:
        print(json.dumps({"root": root, "errors": report.errors, "warnings": report.warnings, "skipped": report.skipped, "notes": report.notes, "ok": not failed}, indent=2))
    else:
        print("observability contract check  root=%s" % root)
        for n in report.notes:
            print("  note  %s" % n)
        for s in report.skipped:
            print("  SKIP  [%s] %s" % (s["section"], s["reason"]))
        for e in report.errors:
            print("  ERROR [%s/%s] %s" % (e["section"], e["code"], e["message"]))
        for w in report.warnings:
            print("  WARN  [%s/%s] %s" % (w["section"], w["code"], w["message"]))
        print("result: %d error(s), %d warning(s)%s" % (len(report.errors), len(report.warnings), " (strict)" if args.strict else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
