#!/usr/bin/env bash
# Read-only view of what is billing on the Lambda Cloud account.
#   scripts/lambda-instances.sh             table of instances (status, type, arch, region, IPs, $/h)
#   scripts/lambda-instances.sh --brief     one line, used by the SessionStart hook
#   scripts/lambda-instances.sh --capacity  instance types: arch, $/h, regions with capacity now
# Needs LAMBDA_API_KEY (loaded from <repo>/.env when not already set) and jq.
# API: https://cloud.lambda.com/api/v1 with Bearer auth (cloud.lambda.ai / cloud.lambdalabs.com are deprecated).
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
if [ -z "${LAMBDA_API_KEY:-}" ] && [ -f "$root/.env" ]; then
  set +u -a
  # shellcheck disable=SC1091
  . "$root/.env"
  set -u +a
fi
: "${LAMBDA_API_KEY:?LAMBDA_API_KEY is not set (see .env.example)}"
api="${LAMBDA_API_BASE:-https://cloud.lambda.com/api/v1}"

get() {
  curl -fsS --max-time "${LAMBDA_API_TIMEOUT:-10}" \
    -H "Authorization: Bearer ${LAMBDA_API_KEY}" "$api/$1"
}

# Prices come in integer cents; format them as dollars without float noise.
JQ_USD='def usd: (. / 100 | floor) as $d | (. % 100) as $c | "$\($d).\(if $c < 10 then "0" else "" end)\($c)";'
tab=$(printf '\t')

case "${1:-}" in
  --brief)
    get instances | jq -r "$JQ_USD"'
      [(.data // .)[] | select(.status != "terminated" and .status != "terminating")] as $live
      | if ($live | length) == 0 then "Lambda: no instances running (no GPU spend)."
        else "Lambda: \($live | length) instance(s) live, \([$live[].instance_type.price_cents_per_hour // 0] | add | usd)/h ("
             + ([$live[] | "\(.name // .id): \(.instance_type.name) \(.status)"] | join("; "))
             + "). Billing continues until /gpu-down."
        end'
    ;;
  --capacity)
    get instance-types | jq -r "$JQ_USD"'
      (.data // .) | to_entries
      | map({name: .key,
             arch: (.value.instance_type.architecture // "?"),
             cents: (.value.instance_type.price_cents_per_hour // 0),
             regions: ([.value.regions_with_capacity_available[]?.name] | join(","))})
      | sort_by(.cents)[]
      | [.name, .arch, "\(.cents | usd)/h", (if .regions == "" then "-" else .regions end)]
      | @tsv' | column -t -s "$tab"
    ;;
  "")
    get instances | jq -r "$JQ_USD"'
      ["NAME", "STATUS", "TYPE", "ARCH", "REGION", "IP", "PRIVATE_IP", "USD/H"],
      ((.data // .)[] | [(.name // .id), .status, .instance_type.name,
          (.instance_type.architecture // "?"), (.region.name // "?"),
          (.ip // "-"), (.private_ip // "-"),
          ((.instance_type.price_cents_per_hour // 0) | usd)])
      | @tsv' | column -t -s "$tab"
    ;;
  *)
    echo "usage: $0 [--brief|--capacity]" >&2
    exit 64
    ;;
esac
