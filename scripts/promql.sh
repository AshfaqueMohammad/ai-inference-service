#!/usr/bin/env bash
# Instant PromQL query through the Kubernetes API server's service proxy (no port-forward).
#   scripts/promql.sh 'sum by (role) (vllm:num_requests_running)'
#   scripts/promql.sh 'max_over_time(sum(cp_queue_depth)[10m:15s])'    # a load-test window
# PROM_SVC=<namespace>/<service>:<port>  (default monitoring/kps-prometheus:9090)
set -euo pipefail

query="${1:?usage: scripts/promql.sh '<promql>'}"
svc="${PROM_SVC:-monitoring/kps-prometheus:9090}"
ns="${svc%%/*}"
name="${svc#*/}"
enc=$(jq -rn --arg q "$query" '$q | @uri')

kubectl get --raw "/api/v1/namespaces/${ns}/services/${name}/proxy/api/v1/query?query=${enc}" | jq -r '
  def series: (.metric.__name__ // "") + "{"
      + (.metric | del(.__name__) | to_entries | map("\(.key)=\"\(.value)\"") | join(","))
      + "}";
  if .status != "success" then "error: \(.errorType // "") \(.error // .)"
  elif .data.resultType == "vector" then
    if (.data.result | length) == 0 then "(empty result)"
    else .data.result[] | "\(series)  \(.value[1])" end
  elif .data.resultType == "scalar" then .data.result[1]
  else .data.result | tojson end'
