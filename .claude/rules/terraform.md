---
paths:
  - "terraform/**"
---

# Terraform conventions

- Provider `elct9620/lambdalabs` pinned with `~> 0.8` in `required_providers`; `api_key = var.lambdalabs_api_key` from a `sensitive = true` variable set through `TF_VAR_lambdalabs_api_key`, never a literal (the provider docs only document the `api_key` argument, so do not rely on an implicit env var without checking the provider source). `terraform.tfvars` is gitignored; commit `terraform.tfvars.example` with placeholders only.
- `lambdalabs_instance` has no `user_data`: bootstrap (RKE2/K3s, node labels `role=prefill|decode|kv-store`, NVIDIA driver check for CUDA 13.0 as required by `vllm/vllm:v0.34.0`, RDMA, NVMe mount at `/mnt/nvme/mooncake`) runs through `terraform_data` + `remote-exec`/`file` provisioners using the scripts in `terraform/cloud-init/` (CLAUDE.md Part 1 §1). Scripts must be idempotent and detect RDMA with `ibv_devices`, recording whether the node runs Mooncake over `rdma` or `tcp`.
- The provider cannot create firewall rules: assert TCP 6443/443 (and 9345 for RKE2 joins over public IPs) with a `check` block over `data.lambdalabs_firewall`, and tell the user which rules to open in the Lambda Cloud console if the check fails.
- Variables in `variables.tf` carry `description`, `type` and `validation` (prefill/decode instance type allowlist `gpu_1x_a100_sxm4`/`gpu_1x_a100`, the single-GPU A100 40GB types, prefill/decode counts ≥ 1, other counts ≥ 0, region string). Schema details and patterns: the `lambda-cloud-terraform` skill.
- Model weights are never Terraform-managed (CLAUDE.md Part 1 §2).
- Workflow: `terraform fmt` → `terraform validate` → `terraform plan -out=tfplan` → summarize the plan (resources, instance types, hourly cost impact) → the user approves → `terraform apply tfplan`. `-auto-approve`, bare `apply` and `destroy` are blocked by the guard hook.
- Remote state with locking for anything shared; never read or print `*.tfstate`.
