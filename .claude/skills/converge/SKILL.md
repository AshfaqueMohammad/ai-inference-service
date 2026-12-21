---
name: converge
description: 'Runs or changes the Ansible layer that turns Lambda GPU nodes into the cluster (NVIDIA container runtime, k3s server and agents, HAMi GPU slicing, KEDA, kubeconfig): check mode first, then apply, then proof of idempotency and of GPU schedulability. Use it for any edit under infra/ansible, k3s/HAMi/KEDA upgrades, re-running after a failed /gpu-up, or node-level symptoms such as no nvidia.com/gpu on nodes, a crashing HAMi scheduler, a missing nvidia runtime, or kubectl TLS errors.'
argument-hint: "[--tags hami,keda] [--limit <host>]"
---

# Converge the platform layer

Read `.claude/rules/ansible.md` first; it holds the k3s and HAMi specifics this skill relies on.

1. **Reachability.** Run `ansible-inventory --graph` and `ansible all -m ansible.builtin.ping`. A missing inventory means either the cluster isn't up (`/gpu-up`) or Terraform didn't render it.
2. **Dry run.** Run `ansible-playbook --check --diff infra/ansible/site.yml $ARGUMENTS` and summarize what would change on each host. Check mode can't predict tasks that depend on earlier changes (for example, packages not installed yet), so errors from those are expected and don't count as failures.
3. **Apply.** Run `ansible-playbook infra/ansible/site.yml $ARGUMENTS`.
4. **Idempotency.** Run the same command again; every host must report `changed=0`. If a task changes on both runs, fix it. The usual causes are a missing `creates:`/`changed_when:`, templated timestamps, or `shell` where a module would do.
5. **Verify** whichever tags you ran:

| Tag | Check |
|---|---|
| nvidia | `ssh ubuntu@<gpu-node> nvidia-ctk --version`, and `grep nvidia /var/lib/rancher/k3s/agent/etc/containerd/config.toml` on the node |
| k3s | `kubectl get nodes -o wide` shows all Ready, and kubectl works from the workstation (TLS SAN) |
| hami | HAMi pods in `kube-system` Running; node allocatable `nvidia.com/gpu` equals GPUs × 10; a slice test pod reports its `gpumem` as total memory in `nvidia-smi` |
| keda | `kubectl get pods -n keda` Running; `kubectl get crd scaledobjects.keda.sh` exists |

## When it fails

| Symptom | Usual cause |
|---|---|
| Node has no `nvidia.com/gpu` | `gpu=on` label missing, HAMi device plugin not running, or nvidia isn't the default runtime |
| `hami-scheduler` crashes or can't pull its image | no kube-scheduler image tag exists for the k3s version (the `+k3sN` suffix); set `scheduler.kubeScheduler.imageTag` |
| GPU pod Pending with HAMi resources | not enough slots, or no single GPU has the requested `gpumem` free (fragmentation) |
| `nvidia-smi` fails inside a pod | the pod has no nvidia runtime (needs `runtimeClassName` or nvidia as the default runtime) |
| k3s ignores the nvidia runtime | toolkit was installed after k3s started; restart k3s |
| kubectl x509 error from the workstation | the public IP is missing from `tls-san` |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | Lambda reused the IP; clear `.ssh/known_hosts` |
| Ansible changes the NVIDIA driver | the packages aren't held; hold them and reboot only deliberately |
