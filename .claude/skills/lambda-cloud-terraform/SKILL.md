---
name: lambda-cloud-terraform
user-invocable: false
description: Terraform for Lambda Cloud with the community elct9620/lambdalabs provider - verified resource schemas, instance and filesystem layout per node role, RKE2 bootstrap through remote-exec (the provider has no user_data), NVIDIA/RDMA host prep, idempotent NVMe mounts for Mooncake, firewall checks, remote state, and the 1-Click Cluster path. Use when writing or reviewing anything under terraform/.
---

# Lambda Cloud Terraform

## Provider facts (elct9620/lambdalabs 0.8.2, checked against the registry docs)
| Item | Schema |
|---|---|
| `provider "lambdalabs"` | optional `api_key` (sensitive), `base_url` |
| `lambdalabs_instance` | required `region_name`, `instance_type_name`, `ssh_key_names`; optional `name`, `file_system_names`, `timeouts { create }`; read-only `id`, `ip` (public) |
| `lambdalabs_ssh_key` | required `name`; optional `public_key`; read-only `id`, `private_key` (sensitive, only when Lambda generates the key) |
| `lambdalabs_filesystem` | required `name`, `region`; read-only `id`, `mount_point`, `created` |
| Data sources | `lambdalabs_instance_types`, `lambdalabs_images`, `lambdalabs_filesystems`, `lambdalabs_ssh_key`, `lambdalabs_firewall` (read-only `rules`) |

Consequences:
- **No `user_data`** (CLAUDE.md Part 1 §1): the `cloud-init/` directory holds bootstrap scripts that Terraform copies and runs over SSH (`terraform_data` + `file` + `remote-exec` provisioners). Name them for what they do.
- **Firewall is read-only** (CLAUDE.md Part 1 §1): open TCP 6443 and 443 (and 9345 between RKE2 nodes if traffic crosses the public interface) in the Lambda Cloud firewall settings, then assert it in Terraform with a `check` block over `data.lambdalabs_firewall.this.rules`:
  ```hcl
  data "lambdalabs_firewall" "this" {}

  check "required_ports_open" {
    assert {
      condition = alltrue([
        for port in [443, 6443] : anytrue([
          for r in data.lambdalabs_firewall.this.rules :
          r.protocol == "tcp" && r.port_range[0] <= port && port <= r.port_range[1]
        ])
      ])
      error_message = "Open TCP 443 and 6443 in the Lambda Cloud firewall settings (the provider cannot manage firewall rules)."
    }
  }
  ```
- **Always pass `public_key`** to `lambdalabs_ssh_key`; otherwise a generated private key is written into state.
- Re-verify after any provider bump: `terraform providers schema -json | jq '.provider_schemas[] | .resource_schemas | keys'`.

## Layout
```text
terraform/
  main.tf         # terraform{} + providers, ssh key, filesystem, instances per role, bootstrap terraform_data, firewall check
  variables.tf    # everything tunable; no defaults for secrets
  outputs.tf      # IPs per role, RKE2 server URL, kubeconfig fetch command (never kubeconfig contents)
  cloud-init/
    00-host-prep.sh      # sysctl, nvidia-smi check, RDMA probe, NVMe mount, ulimits
    10-rke2-server.sh    # first server: config.yaml + install + wait for node Ready
    20-rke2-agent.sh     # agents: config.yaml with server URL, token, node-label role=...
```
Extra files (`versions.tf`, `backend.tf`, `*.tftest.hcl`) are fine; the three required files must exist.

## variables.tf (minimum)
`lambdalabs_api_key` (sensitive, no default; pass with `TF_VAR_lambdalabs_api_key`), `region`, `prefill_instance_type` / `decode_instance_type` (default `gpu_1x_a100_sxm4`; `gpu_1x_a100` allowed), `kv_store_instance_type`, `control_instance_type`, `prefill_count`, `decode_count`, `kv_store_count`, `ssh_public_key`, `ssh_private_key_path` (used only by provisioner connections), `allowed_cidrs`, `filesystem_name`, `rke2_version` (pinned), `rke2_token` (sensitive), `cluster_name`, `rdma_enabled` (bool, default `false`). Add `validation` blocks for counts ≥ 1, and for the prefill and decode types being one of those two names: the serving target is the A100 40GB, and Lambda also sells A100s with more memory under similar names. Before the first plan, confirm both names and their 40 GB GPUs with `data.lambdalabs_instance_types`. Each count is a number of replicas (one GPU, one replica, one node). Default `prefill_count` and `decode_count` to 1, the first deployment (SI-038).

## main.tf patterns
```hcl
resource "lambdalabs_instance" "decode" {
  count              = var.decode_count
  name               = "${var.cluster_name}-decode-${count.index}"
  region_name        = var.region
  instance_type_name = var.decode_instance_type
  ssh_key_names      = [lambdalabs_ssh_key.this.name]
  file_system_names  = [lambdalabs_filesystem.models.name]
  timeouts { create = "30m" }
}

resource "terraform_data" "decode_join" {
  count            = var.decode_count
  triggers_replace = [lambdalabs_instance.decode[count.index].id, var.rke2_version]
  depends_on       = [terraform_data.server_bootstrap]
  connection {
    host        = lambdalabs_instance.decode[count.index].ip
    user        = "ubuntu"
    private_key = file(var.ssh_private_key_path)
  }
  provisioner "file" {
    source      = "${path.module}/cloud-init/"
    destination = "/tmp/bootstrap"
  }
  provisioner "remote-exec" {
    inline = [
      "sudo bash /tmp/bootstrap/00-host-prep.sh --role decode",
      "sudo RKE2_TOKEN='${var.rke2_token}' bash /tmp/bootstrap/20-rke2-agent.sh --server ${local.server_url} --role decode --version ${var.rke2_version}",
    ]
  }
}
```
- One `for_each`/`count` group per role; the role becomes the RKE2 `node-label: ["role=<role>"]`, which is what `nodeSelector` in `k8s/` uses.
- The provider only returns the public `ip`; bootstrap scripts discover the private interface (`ip -4 route get 1.1.1.1`, or the IB/RoCE interface) and set RKE2 `node-ip` so pod traffic and RDMA stay off the public NIC.
- Lambda often runs out of GPU capacity: check `data.lambdalabs_instance_types` for regions with capacity before `plan`, keep `timeouts.create`, and do not loop retries inside Terraform.
- Do not put model weights in Terraform; `lambdalabs_filesystem` provides the persistent filesystem mounted at `/lambda/nfs/<name>` and pods mount it read-only (hostPath) or stream weights from S3-compatible storage in an init container.

## Host bootstrap scripts (cloud-init/)
- `set -euo pipefail`, idempotent (safe on rerun), log to `/var/log/cp-bootstrap.log`.
- **NVIDIA**: Lambda Stack images ship drivers and CUDA. `vllm/vllm:v0.34.0` is a CUDA 13.0 image (CLAUDE.md Part 1 §1 and Part 2 §3), so the script fails fast unless `nvidia-smi` reports `CUDA Version` 13.0 or higher (R580 driver branch or newer); never upgrade drivers silently, report the mismatch. Do not load `nvidia-peermem` for vLLM: v0.34.0's Mooncake connector uses DMA-BUF and refuses `WITH_NVIDIA_PEERMEM=1`. In Kubernetes install GPU Operator with `driver.enabled=false` and RKE2 containerd paths (`CONTAINERD_CONFIG=/var/lib/rancher/rke2/agent/etc/containerd/config.toml`, `CONTAINERD_SOCKET=/run/k3s/containerd/containerd.sock`).
- **RDMA** (CLAUDE.md Part 1 §2): `ibv_devices` / `ibv_devinfo` decide the path. InfiniBand is available on 1-Click Clusters; on-demand instances are typically Ethernet-only, so Mooncake uses TCP (store JSON `protocol: tcp` and connector `mooncake_protocol: tcp`) and the k8s RDMA toggle stays off (no `rdma/rdma_shared_device_a` request). Provisioners cannot return values, so declare `var.rdma_enabled` (bool, set per offering), pass it to the script, and make the script fail fast when `rdma_enabled=true` but `ibv_devices` finds nothing; output `rdma_enabled` so the k8s layer sets the same toggle.
- **NVMe for Mooncake** (kv-store role): find an unmounted NVMe device, `mkfs.xfs` only if `blkid` shows no filesystem, mount at `/mnt/nvme/mooncake` with `nofail` in fstab; if no spare device exists use a directory on the local volume and log it.
- Kernel: `vm.max_map_count`, `net.core.rmem_max/wmem_max`, `ulimit -l unlimited` for RDMA pinned memory.
- RKE2 server config: `token`, `tls-san` (public IP and DNS), `node-label`, `node-ip`, `write-kubeconfig-mode: "0600"`, `disable: [rke2-ingress-nginx]` if Envoy Gateway handles ingress. Agents join `https://<server>:9345`.

## Testing without Lambda Cloud (CLAUDE.md Part 4)
- `terraform/tests/*.tftest.hcl` with `mock_provider "lambdalabs" {}` plus `override_resource`/`override_data` for `lambdalabs_instance` and `data.lambdalabs_firewall`, using `command = plan`. Assert per-role instance counts, the labels and `rdma_enabled` passed to bootstrap, and that the firewall `check` fails when 6443 or 443 is missing. Needs Terraform ≥ 1.7 and no credentials. Only run `terraform test` when every test file mocks the provider; an unmocked `apply` run would create billed instances.
- `cloud-init/` scripts run twice in a throwaway `ubuntu:22.04` container with shim `nvidia-smi` (printing `CUDA Version: 13.0` or an older version) and `ibv_devices` (device list or empty) on `PATH`, and `BOOTSTRAP_DRY_RUN=1` so they log instead of calling `systemctl`, `mount` or the RKE2 installer. Assert the CUDA 13.0 gate, both RDMA branches, the `rdma_enabled=true` with no devices failure, and that the second run changes nothing. Details: fake-stack → `reference/fake-components.md`.

## State and safety
- Remote state: S3-compatible backend with `use_lockfile = true` (Terraform ≥ 1.10) or a DynamoDB lock table; never local state in git. `.tfstate`, `.tfvars`, and kubeconfig files are denied to Claude.
- `/tf-plan` runs `fmt -check`, `validate`, `tflint`, and `plan -out` only. `apply`/`destroy`/`state` always ask, and GPU instances bill hourly, so summarize instance counts × types before asking.
- Secrets reach Terraform only through `TF_VAR_*` environment variables or a secrets manager; outputs that include tokens are `sensitive = true`.

## 1-Click Cluster / Lambda managed Kubernetes path
Not usable for the A100 40GB target: Lambda lists no A100 for 1-Click Clusters (checked December 2026). Kept for a future hardware change.

When the cluster already exists, skip `lambdalabs_instance`: configure `kubernetes` and `helm` providers from `var.kubeconfig_path` (not committed), install GPU Operator / Network Operator / KubeRay / Prometheus stack with `helm_release`, and label nodes `role=prefill|decode|kv-store` from a variable map. Keep both modes behind a `var.mode` (`on_demand` | `managed_k8s`) with `count` guards so `terraform validate` covers both.
