---
paths:
  - "infra/terraform/**"
---

# Terraform (Lambda Cloud)

There are two roots, so tearing down GPUs never touches the long-lived pieces:

- **`base/`**: SSH key registration, global firewall rules, and the persistent filesystem used as the Hugging Face model cache. It rarely changes, and destroying it deletes the cached weights.
- **`cluster/`**: GPU instances plus the rendered Ansible inventory (`infra/ansible/inventory/hosts.yml` via `local_file`, gitignored). It reads `base` outputs through `terraform_remote_state` (local backend).
  - Profiles live in `cluster/profiles/{dev,perf}.tfvars`.
  - `dev` is one small GPU, with prefill and decode as HAMi slices on it.
  - `perf` gives each role its own GPUs.

## Provider: open decision

As of Dec 2026 there's no official Lambda Cloud provider: the registry's `lambdal/lambda` page is empty and github.com/lambdal has none. Before writing resources, pick either a maintained community provider or a generic REST provider against the Lambda API. Pin it in `versions.tf`, and record the choice and the reason here. Whatever you pick must:

- launch instances with region, instance type, SSH key names, filesystem names and firewall rulesets
- terminate instances on destroy
- import existing instances

## Lambda Cloud API facts (docs.lambda.com, checked Dec 2026)

- **Base URL**: `https://cloud.lambda.com/api/v1`. `cloud.lambda.ai` and `cloud.lambdalabs.com` are deprecated. Auth is `Authorization: Bearer $LAMBDA_API_KEY`.
- **Rate limits**: about 1 request/s overall, and 1 launch per 12 s. Launch several instances with `terraform apply -parallelism=1` unless the provider retries 429s.
- **`GET /instances`**:
  - `status` is one of `booting`, `active`, `unhealthy`, `terminating`, `terminated`, `preempted`.
  - Price is `instance_type.price_cents_per_hour`.
  - Architecture is `instance_type.architecture` (`x86_64` or `arm64`). Use x86_64 only; GH200 is arm64.
- **Capacity** is often missing for a type or region. Check `scripts/lambda-instances.sh --capacity` before planning.
- **Filesystems**:
  - They must be in the instance's region and can only be attached at launch, never to a running instance.
  - They mount at `/lambda/nfs/<name>` by default.
  - Changing the filesystem means relaunching.
- **Firewall**:
  - Inbound defaults to ICMP and TCP 22 only.
  - Per-instance rulesets are fixed at launch and can't be removed, so use global rules for anything you might change.
  - Rules don't apply in `us-south-1`.
  - Whether rules filter instance-to-instance private traffic is unverified. Between nodes, k3s needs 6443/tcp, 8472/udp (flannel VXLAN) and 10250/tcp, and Mooncake needs 8998 plus its transfer ports. Test a multi-node setup before relying on it.
- **Default image** (Lambda Stack) ships the NVIDIA driver, CUDA, NCCL, OFED and Docker. nvidia-container-toolkit isn't documented, so Ansible installs or verifies it. The SSH user is `ubuntu`.

## Conventions

- Open 6443, the gateway port and Open WebUI only to `var.operator_cidr` (from `OPERATOR_CIDR`). Never open anything else to `0.0.0.0/0`.
- `LAMBDA_API_KEY` comes from the environment. Profiles are committed, so keep secrets out of `*.tfvars`.
- State is local and gitignored. Inspect it with `terraform state list|show` and `terraform output -json`; reading `*.tfstate` directly is permission-denied, since it holds IPs and IDs.
- Commit `.terraform.lock.hcl`.
- Apply only saved plans: `plan -out=tfplan`, summarize it (count × type, $/h, anything replaced or destroyed), get the user's approval, then `apply tfplan`. Call out any planned *replace* of an instance, because it throws the node away.
