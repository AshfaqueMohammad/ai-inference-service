---
name: gpu-down
description: 'Tear the GPU cluster down. Saves anything that exists only on the cluster, destroys the Lambda instances through a reviewed Terraform destroy plan, and confirms through the Lambda API that nothing is still billing. Runs only when the user types /gpu-down.'
disable-model-invocation: true
---

# /gpu-down

Instances on the account right now:
!`"${CLAUDE_PROJECT_DIR}/scripts/lambda-instances.sh" 2>&1 || true`

## 1. Save what dies with the cluster

Ask the user once, briefly, and skip ahead if they say nothing needs saving.

- **Prometheus data and pod logs.** If a load test hasn't been written up yet, write its `summary.md` now (template in `/load-test`), including the PromQL evidence.
- **Grafana dashboards edited in the UI.** Export them to `deploy/monitoring/dashboards/` through the Grafana API (`/api/dashboards/uid/<uid>`, via a background `kubectl port-forward svc/kps-grafana`).
- **An open investigation.** Save the relevant error-stream entries (`/admin/errors` on the control plane) into its notes.

## 2. Destroy the ephemeral root only

Use the profile that was applied; `terraform -chdir=infra/terraform/cluster output` or the plan history shows which.

```bash
terraform -chdir=infra/terraform/cluster plan -destroy -var-file=profiles/<profile>.tfvars -out=destroy.tfplan
```

Show what will be destroyed: it should be instances and the rendered inventory only. If anything from `base` appears (filesystem, SSH key, firewall rules), stop, because the two roots have become entangled. Once the user approves:

```bash
terraform -chdir=infra/terraform/cluster apply destroy.tfplan
```

## 3. Confirm nothing bills

- **Instances.** `scripts/lambda-instances.sh` should show nothing in `booting`, `active` or `unhealthy`; `terminating` is fine. Instances that aren't in Terraform state, such as ones launched from the console, appear here too. Report them, but don't terminate them unless the user asks.
- **Stale access files.** Remove them: `rm -f .kube/config .ssh/known_hosts infra/ansible/inventory/hosts.yml`.
- **Filesystems.** The persistent filesystem in `base` keeps billing for storage. Say so, but leave it alone unless asked: it is the model cache.

## 4. Report

What was destroyed, anything still billing, and what was saved where.
