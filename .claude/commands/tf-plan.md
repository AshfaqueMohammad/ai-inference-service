---
description: Format, validate, lint, and plan the Lambda Cloud Terraform, then summarize the plan. Never applies.
argument-hint: "[-var-file=<file>] [extra plan args]"
---

Plan the Terraform in `terraform/` with: $ARGUMENTS

1. `terraform -chdir=terraform fmt -check -recursive` (if it fails, show the diff with `fmt -diff` and ask before formatting).
2. `terraform -chdir=terraform init -input=false` (use `-backend=false` if backend credentials are not configured, and say so), then `terraform -chdir=terraform validate`.
3. `tflint --chdir=terraform` if installed; `bash -n` on every script in `terraform/cloud-init/`.
4. `terraform -chdir=terraform plan -input=false -out=tfplan $ARGUMENTS`. The Lambda API key must come from `TF_VAR_lambdalabs_api_key` in the user's environment; if it is missing, stop and tell the user rather than asking them to paste it.
5. Summarize: resources to add/change/destroy, instance types × counts per role, filesystems, any replacement (`-/+`) of running GPU instances (call these out first), and the hourly cost implication.
6. Stop. Applying is a separate, explicit user action (`terraform -chdir=terraform apply tfplan`), which asks for permission.
