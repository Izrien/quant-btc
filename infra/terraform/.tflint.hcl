# tflint for CI's terraform job (ADR-016 §6). The cloud provider's ruleset is
# pinned by version; `tflint --init` installs exactly that release. Deep
# checking stays off, so no rule calls a cloud API and none needs credentials.
config {
  # Lint this configuration only; the registry modules are linted upstream.
  call_module_type = "local"
}

plugin "terraform" {
  enabled = true
  preset  = "recommended"
}

plugin "aws" {
  enabled    = true
  version    = "0.50.0"
  source     = "github.com/terraform-linters/tflint-ruleset-aws"
  deep_check = false
}
