---
paths:
  - "infra/ansible/**"
---

# Ansible (nodes and platform)

`site.yml` converges in order: `nvidia_runtime`, `k3s_server`, `k3s_agent`, `hami`, `keda`, then fetches the kubeconfig.

- The inventory comes only from Terraform (`inventory/hosts.yml`, with groups `k3s_server`, `k3s_agents` and `gpu`). Never hardcode IPs.
- Pin versions in `group_vars/all.yml`.
- Each `ansible.cfg` setting is explained in a comment.

## Must-haves

- **NVIDIA.** Lambda Stack already ships the driver and CUDA.
  - Hold those packages (`ansible.builtin.dpkg_selections: hold`) and never upgrade them here: a driver change needs a reboot and can mismatch the loaded kernel module.
  - Install or verify nvidia-container-toolkit **before k3s starts**. k3s only detects NVIDIA runtimes on its PATH at startup; if the toolkit arrives later, restart k3s.
  - Check with `grep nvidia /var/lib/rancher/k3s/agent/etc/containerd/config.toml`.
- **Runtime.** Make `nvidia` the default runtime on GPU nodes (`default-runtime: nvidia` in `/etc/rancher/k3s/config.yaml`). Otherwise every GPU pod, including HAMi's device plugin and dcgm-exporter, needs `runtimeClassName: nvidia` (k3s ships that RuntimeClass).
- **k3s.** Version must be v1.32 or later, which the AI gateway requires.
  - `disable: [traefik]`, because Envoy owns ports 80 and 443.
  - Keep servicelb: it gives the Envoy Gateway LoadBalancer Service an external IP on Lambda.
  - Set `tls-san: [<public IP>]` so kubectl on the workstation can validate the certificate.
- **Kubeconfig.** Fetch `/etc/rancher/k3s/k3s.yaml`, point `server:` at the public IP, and write `<repo>/.kube/config` (mode 0600, gitignored). That's the only kubeconfig Claude uses.
- **SSH.** Lambda reuses IPs, so `ansible.cfg` uses `StrictHostKeyChecking=accept-new` with `UserKnownHostsFile=<repo>/.ssh/known_hosts`, and `/gpu-down` clears that file.
- **Installing HAMi and KEDA.** Install both as k3s `HelmChart` resources (`helm.cattle.io/v1`), templated into `/var/lib/rancher/k3s/server/manifests/`. The k3s helm-controller then applies them, so neither side needs a Helm binary or Python Kubernetes libraries. Afterwards, wait for the rollouts to finish.
- **HAMi.**
  - Repo `https://project-hami.github.io/HAMi/`, chart `hami`, namespace `kube-system`. Pin the version (v2.11.0 in Dec 2026).
  - Label GPU nodes `gpu=on`; that's the device plugin's default node selector.
  - The chart picks a kube-scheduler image to match the server version, but k3s versions carry a `+k3sN` suffix. Check that `hami-scheduler` actually runs, and set `scheduler.kubeScheduler.imageTag` explicitly if it doesn't.
  - If nvidia isn't the default runtime, set `devices.nvidia.runtimeClassName: nvidia`.
- **KEDA.** Repo `https://kedacore.github.io/charts`, chart `keda`, namespace `keda`, version pinned.

## Idempotency

Every task converges: a second run reports `changed=0`. Use modules rather than `shell`/`command`; when shell is unavoidable, add `creates:` or `changed_when:`. Run `--check --diff` first, and run twice after changing a role.

## Verify after converge

- `kubectl get nodes -o wide` shows every node Ready, and GPU nodes carry the `gpu=on` label.
- `kubectl get node <gpu-node> -o jsonpath='{.status.allocatable}'` shows `nvidia.com/gpu` equal to physical GPUs × `deviceSplitCount` (default 10).
- HAMi pods in `kube-system` and KEDA pods in `keda` are Running.
- A test pod requesting `nvidia.com/gpu: 1` and `nvidia.com/gpumem: 4000` sees 4000 MiB as total memory in `nvidia-smi`.
  - HAMi enforces slices with HAMi-core (`libvgpu.so`, loaded via `/etc/ld.so.preload`).
  - It rejects privileged pods that request HAMi resources.
  - Setting `CUDA_DISABLE_CONTROL=true` removes the limits, so never set it in workloads.
