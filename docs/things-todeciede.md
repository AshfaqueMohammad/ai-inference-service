Still to decide: the two A100s cover only the vLLM workers. The design also puts the shared KV cache (Mooncake) on its own node, and the control plane needs somewhere to run. Settle both before the Terraform is written, because they add to the $3.98/hour GPU cost.

