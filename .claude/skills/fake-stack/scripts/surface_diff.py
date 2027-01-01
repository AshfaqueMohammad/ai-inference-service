#!/usr/bin/env python3
"""Compare a Prometheus /metrics surface against the catalog or a recording.

Used to keep the fake vLLM worker and fake DCGM exporter in parity with the real
vLLM v0.34.0 and dcgm-exporter surfaces (CLAUDE.md Part 4 §5).

Examples:
  surface_diff.py http://localhost:8101/metrics --catalog
  surface_diff.py http://localhost:8101/metrics --reference fakes/tests/fixtures/vllm-cpu-v0.34.0.metrics.txt
  surface_diff.py http://localhost:8300/metrics --save fakes/tests/fixtures/vllm-cpu-v0.34.0.metrics.txt
  surface_diff.py http://localhost:9401/metrics --profile dcgm --catalog

Families are compared by declared name: a counter exported as `x_total` is the
family `x`, and histogram `_bucket`/`_sum`/`_count` samples belong to their base
family. Label sets ignore `le` and `quantile`. Exit codes: 0 no problems, 1 problems
found, 2 usage or fetch error. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

CATALOG_DEFAULT = Path(__file__).resolve().parents[2] / "observability-contract" / "metrics_catalog.json"
PROFILE_PREFIX = {"vllm": "vllm:", "dcgm": "DCGM_FI_"}
SAMPLE_SUFFIXES = ("_bucket", "_sum", "_count", "_created", "_total", "_gcount", "_gsum")
IGNORED_LABELS = {"le", "quantile"}


@dataclass
class Family:
    name: str
    type: str
    labels: set[str] = field(default_factory=set)
    samples: int = 0


@dataclass
class Finding:
    severity: str  # error | warning | note
    code: str
    family: str
    detail: str


def read_source(source: str, timeout: float) -> str:
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(source, headers={"Accept": "text/plain;version=0.0.4"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - user-supplied local URL
            return resp.read().decode("utf-8", errors="replace")
    return Path(source).read_text(encoding="utf-8")


def parse_labels(text: str, start: int) -> tuple[dict[str, str], int]:
    """Parse `{a="x",b="y"}` beginning at text[start] == '{'; return labels and index after '}'."""
    labels: dict[str, str] = {}
    i = start + 1
    n = len(text)
    while i < n:
        while i < n and text[i] in " ,":
            i += 1
        if i < n and text[i] == "}":
            return labels, i + 1
        eq = text.index("=", i)
        key = text[i:eq].strip()
        i = eq + 1
        while i < n and text[i] == " ":
            i += 1
        if i >= n or text[i] != '"':
            raise ValueError("label value must be quoted near: %r" % text[i : i + 20])
        i += 1
        value = []
        while i < n and text[i] != '"':
            if text[i] == "\\" and i + 1 < n:
                value.append({"n": "\n", '"': '"', "\\": "\\"}.get(text[i + 1], text[i + 1]))
                i += 2
            else:
                value.append(text[i])
                i += 1
        if i >= n:
            raise ValueError("unterminated label value for %r" % key)
        labels[key] = "".join(value)
        i += 1
    raise ValueError("unterminated label set")


def parse_exposition(text: str) -> dict[str, Family]:
    """Return families keyed by declared name (counters without `_total`)."""
    typed: dict[str, str] = {}
    samples: list[tuple[str, dict[str, str]]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line == "# EOF":
            continue
        if line.startswith("#"):
            parts = line.split(None, 3)
            if len(parts) >= 4 and parts[1] == "TYPE":
                typed[parts[2]] = parts[3].strip()
            continue
        brace = line.find("{")
        space = line.find(" ")
        if brace != -1 and (space == -1 or brace < space):
            name = line[:brace]
            labels, _ = parse_labels(line, brace)
        else:
            name = line[:space] if space != -1 else line
            labels = {}
        samples.append((name, labels))

    families: dict[str, Family] = {}
    owner: dict[str, str] = {}
    for type_name, mtype in typed.items():
        declared = type_name[: -len("_total")] if mtype == "counter" and type_name.endswith("_total") else type_name
        families[declared] = Family(declared, mtype)
        owner[type_name] = declared
    # prometheus_client's text format emits `x_created` as its own gauge family next to counters and histograms
    for declared in [d for d in families if d.endswith("_created")]:
        base = declared[: -len("_created")]
        if base in families and families[base].type in ("counter", "histogram", "summary"):
            del families[declared]
            owner = {k: v for k, v in owner.items() if v != declared}

    for name, labels in samples:
        declared = owner.get(name)
        if declared is None:
            for suffix in SAMPLE_SUFFIXES:
                if name.endswith(suffix):
                    base = name[: -len(suffix)]
                    declared = owner.get(base) or owner.get(base + "_total")
                    if declared is not None:
                        break
        if declared is None:
            if name.endswith("_created") and name[: -len("_created")] in families:
                continue
            declared = name
            families.setdefault(declared, Family(declared, "untyped"))
        fam = families[declared]
        fam.samples += 1
        fam.labels.update(k for k in labels if k not in IGNORED_LABELS)
    return families


def load_catalog(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def expected_from_catalog(catalog: dict, profile: str) -> tuple[dict[str, dict], dict[str, dict]]:
    """Return (required, optional) families: name -> {type, labels, labels_verified}."""
    required: dict[str, dict] = {}
    optional: dict[str, dict] = {}
    if profile == "vllm":
        section = catalog.get("vllm_exported_metrics", {})
        base = list(section.get("base_labels", []))
        for entry in section.get("metrics", []):
            spec = {
                "type": entry["type"],
                "labels": set(base) | set(entry.get("extra_labels", [])),
                "labels_verified": entry.get("labels_verified", True),
                "connector": entry.get("connector"),
            }
            (optional if entry.get("connector") else required)[entry["name"]] = spec
    else:
        labels = set(catalog.get("dcgm_expected_labels", []))
        for name in catalog.get("dcgm_required_fields", []):
            required[name] = {"type": "gauge", "labels": labels, "labels_verified": False, "connector": None}
        for name in catalog.get("dcgm_recommended_fields", []):
            optional[name] = {"type": "gauge", "labels": labels, "labels_verified": False, "connector": None}
    return required, optional


def compare_to_catalog(fams: dict[str, Family], catalog: dict, profile: str, require_connector: bool) -> list[Finding]:
    findings: list[Finding] = []
    required, optional = expected_from_catalog(catalog, profile)
    for name, spec in {**required, **optional}.items():
        fam = fams.get(name)
        is_required = name in required or (require_connector and spec.get("connector"))
        if fam is None:
            findings.append(Finding("error" if is_required else "warning", "missing_family", name,
                                    "declared in the catalog but absent" + ("" if is_required else " (optional here)")))
            continue
        if fam.type != spec["type"]:
            findings.append(Finding("error", "type_mismatch", name, "exported as %s, catalog says %s" % (fam.type, spec["type"])))
        if not fam.samples:
            findings.append(Finding("note", "no_samples", name, "TYPE line only; labels not checked"))
            continue
        missing = spec["labels"] - fam.labels
        if missing:
            severity = "error" if spec["labels_verified"] else "warning"
            findings.append(Finding(severity, "label_missing", name, "missing labels: %s" % ", ".join(sorted(missing))))
    return findings


def compare_to_reference(fams: dict[str, Family], ref: dict[str, Family], catalog_names: set[str]) -> list[Finding]:
    findings: list[Finding] = []
    for name, fam in sorted(fams.items()):
        other = ref.get(name)
        if other is None:
            if name in catalog_names:
                findings.append(Finding("note", "catalog_only", name, "absent from the reference but declared in the catalog"))
            else:
                findings.append(Finding("error", "unexpected_family", name, "not exported by the reference"))
            continue
        if fam.type != other.type:
            findings.append(Finding("error", "type_mismatch", name, "%s here, %s in reference" % (fam.type, other.type)))
        if fam.samples and other.samples and fam.labels != other.labels:
            findings.append(Finding("error", "label_mismatch", name, "labels %s here, %s in reference"
                                    % (sorted(fam.labels), sorted(other.labels))))
    for name in sorted(set(ref) - set(fams)):
        if name in catalog_names:
            findings.append(Finding("error", "missing_family", name, "exported by the reference and required by the catalog"))
        else:
            findings.append(Finding("warning", "not_implemented", name, "exported by the reference only"))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="metrics URL or file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", help="recorded or live metrics to compare against (URL or file)")
    mode.add_argument("--catalog", action="store_true", help="compare against metrics_catalog.json")
    parser.add_argument("--catalog-file", type=Path, default=CATALOG_DEFAULT, help="catalog path (default: observability-contract)")
    parser.add_argument("--profile", choices=sorted(PROFILE_PREFIX), default="vllm", help="surface kind (default vllm)")
    parser.add_argument("--prefix", help="only compare families with this prefix (default per profile)")
    parser.add_argument("--require-connector", action="store_true", help="treat Mooncake connector metrics as required")
    parser.add_argument("--save", type=Path, help="write the fetched source text to this file")
    parser.add_argument("--json", action="store_true", help="print findings as JSON")
    parser.add_argument("--warn-only", action="store_true", help="always exit 0")
    parser.add_argument("--timeout", type=float, default=10.0, help="HTTP timeout seconds (default 10)")
    args = parser.parse_args(argv)

    try:
        text = read_source(args.source, args.timeout)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(text, encoding="utf-8")
        prefix = args.prefix if args.prefix is not None else PROFILE_PREFIX[args.profile]
        fams = {k: v for k, v in parse_exposition(text).items() if k.startswith(prefix)}
        findings: list[Finding] = []
        catalog = load_catalog(args.catalog_file) if (args.catalog or args.reference) and args.catalog_file.exists() else {}
        if args.catalog:
            if not catalog:
                print("catalog not found: %s" % args.catalog_file, file=sys.stderr)
                return 2
            findings = compare_to_catalog(fams, catalog, args.profile, args.require_connector)
        elif args.reference:
            ref = {k: v for k, v in parse_exposition(read_source(args.reference, args.timeout)).items() if k.startswith(prefix)}
            required, optional = expected_from_catalog(catalog, args.profile) if catalog else ({}, {})
            findings = compare_to_reference(fams, ref, set(required) | set(optional))
    except (OSError, urllib.error.URLError, ValueError) as exc:
        print("surface_diff: %s" % exc, file=sys.stderr)
        return 2

    errors = [f for f in findings if f.severity == "error"]
    if args.json:
        print(json.dumps({"families": len(fams), "findings": [f.__dict__ for f in findings]}, indent=2))
    else:
        print("%d families with prefix %r in %s" % (len(fams), prefix, args.source))
        if args.save:
            print("saved to %s" % args.save)
        for f in findings:
            print("%-7s %-18s %s: %s" % (f.severity.upper(), f.code, f.family, f.detail))
        if args.catalog or args.reference:
            warnings = sum(f.severity == "warning" for f in findings)
            print("%d error(s), %d warning(s)" % (len(errors), warnings))
    return 0 if args.warn_only or not errors else 1


if __name__ == "__main__":
    sys.exit(main())
