---
name: gpu-up
description: 'Bring the GPU cluster up. Launches Lambda Cloud instances with Terraform, converges k3s with the NVIDIA runtime, HAMi and KEDA using Ansible, then verifies kubectl access and GPU slices. Billing starts at launch, so this runs only when the user types /gpu-up.'
argument-hint: "[dev|perf]"
disable-model-invocation: true
---

# /gpu-up

Billing starts at launch and continues until `/gpu-down`. Take the cluster all the way to verified in one pass, then report what is running and its hourly cost.

Instances on the account right now:
!`"${CLAUDE_PROJECT_DIR}/scripts/lambda-instances.sh" 2>&1 || true`

Profile: `$ARGUMENTS` (default `dev`), read from `infra/terraform/cluster/profiles/<profile>.tfvars`.

## 1. Preflight

- **Existing instances.** If the list above shows instances already running, ask whether to reuse them (skip to step 3) or launch more. Never add to the bill without asking.
- **Environment.** `LAMBDA_API_KEY`, `OPERATOR_CIDR` and `LAMBDA_SSH_KEY_NAME` must be set. Check each with `test -n "$VAR" && echo set`; if one is missing, point the user at `.env.example`. Never print the values.
- **Instance type.** Read the profile for instance type, count and region.
  - Run `scripts/lambda-instances.sh --capacity` and confirm the type has capacity in that region and is `x86_64`.
  - If not, offer the nearest alternatives with their prices rather than letting the apply fail.
- **Base root.** `infra/terraform/base` (SSH key, firewall rules, model-cache filesystem) must already be applied: check `terraform -chdir=infra/terraform/base output`. If it isn't applied, plan and apply it first, the same way as step 2.

## 2. Terraform (cluster root)

```bash
terraform -chdir=infra/terraform/cluster init -input=false
terraform -chdir=infra/terraform/cluster plan -var-file=profiles/<profile>.tfvars -out=tfplan
```

Summarize the plan for the user:

- instances (type × count, region)
- cost per hour (`price_cents_per_hour` × count / 100)
- anything replaced or destroyed

Once the user approves:

```bash
terraform -chdir=infra/terraform/cluster apply -parallelism=1 tfplan   # the launch API allows 1 call per 12 s
```

Then wait for both of these, retrying for up to about 10 minutes (booting takes several):

- every instance shows `active` in `scripts/lambda-instances.sh`
- SSH answers: `ssh -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=.ssh/known_hosts ubuntu@<ip> true`

## 3. Converge

```bash
ansible-inventory --graph
ansible-playbook infra/ansible/site.yml
```

If a role fails, fix the role and re-run it; the playbook is idempotent, so a re-run is cheap. Hand fixes on a node disappear at the next launch, so avoid them. The failure table in `.claude/skills/converge/SKILL.md` covers the usual causes.

## 4. Verify

- `kubectl get nodes -o wide`: every node is Ready.
- `kubectl get node <gpu-node> -o jsonpath='{.status.allocatable}'`: `nvidia.com/gpu` equals GPUs × 10, HAMi's default split.
- The HAMi pods in `kube-system` and the KEDA pods in `keda` are Running.

## 5. Report

- instances (name, type, IP) and cost per hour
- kubeconfig path (`.kube/config`)
- next step: `/deploy all` on a fresh cluster
- a reminder that billing continues until `/gpu-down`
