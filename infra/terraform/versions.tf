# Every version is pinned exactly and was at least 14 days old on 2026-12-02.
# The four providers the community modules pull in (tls, time, cloudinit,
# null) are pinned here too, so no version is left to a module's ">=" range.
# .terraform.lock.hcl records each provider's hashes for linux_amd64 (CI) and
# windows_amd64.
#
# No backend block: state is local (ADR-016 §6). A real deployment would move
# it to a remote backend whose names stay out of the repository.
terraform {
  required_version = "= 1.17.2"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "= 6.73.0"
    }
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = "= 3.5.0"
    }
    tls = {
      source  = "hashicorp/tls"
      version = "= 4.4.2"
    }
    time = {
      source  = "hashicorp/time"
      version = "= 0.14.2"
    }
    cloudinit = {
      source  = "hashicorp/cloudinit"
      version = "= 2.4.1"
    }
    null = {
      source  = "hashicorp/null"
      version = "= 3.3.2"
    }
  }
}
