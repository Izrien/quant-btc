# Everything that names or locates the target is a variable without a default,
# so no region, name or address of a real account is in the repository. The
# placeholders are in terraform.tfvars.example; the real values go in
# terraform.tfvars, which is gitignored.

variable "region" {
  description = "Region every resource is created in."
  type        = string

  validation {
    condition     = can(regex("^[a-z]{2}(-[a-z]+)+-[0-9]+$", var.region))
    error_message = "region must be a region code: lower-case words joined by hyphens, ending in a number."
  }
}

variable "cluster_name" {
  description = "Name of the EKS cluster; also names the VPC and prefixes the deploy role."
  type        = string

  # The EKS module prefixes its cluster role with "<name>-cluster-", and IAM
  # allows at most 38 characters in a name prefix: hence 29 characters here.
  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{0,28}$", var.cluster_name))
    error_message = "cluster_name must be 1 to 29 characters: lower-case letters, digits and hyphens, starting with a letter."
  }
}

variable "ecr_repository_name" {
  description = "Name of the ECR repository the release workflow pushes the API image to."
  type        = string

  validation {
    condition     = can(regex("^[a-z0-9]+([._-][a-z0-9]+)*(/[a-z0-9]+([._-][a-z0-9]+)*)*$", var.ecr_repository_name))
    error_message = "ecr_repository_name must be a valid ECR repository name (lower case)."
  }
}

variable "github_repository" {
  description = "The GitHub repository, as owner/name, whose release tags may assume the deploy role."
  type        = string

  # The trust policy matches the subject with StringLike, where * and ? are
  # wildcards: the character set below excludes both, so this value cannot
  # widen the trust to other repositories.
  validation {
    condition     = can(regex("^[A-Za-z0-9-]+/[A-Za-z0-9._-]+$", var.github_repository))
    error_message = "github_repository must be owner/name, with no wildcard characters."
  }
}

variable "vpc_cidr" {
  description = "IPv4 range of the VPC. It must not overlap any network the VPC may ever be peered or connected with."
  type        = string

  # A VPC accepts /16 to /28. network.tf cuts subnets of a sixteenth of the
  # VPC, so the cap of /20 leaves /24 subnets: 251 usable addresses, a wide
  # margin over three nodes and their pods (the VPC CNI gives every pod an
  # address from its node's subnet, at most 12 per t3.small).
  validation {
    condition     = can(cidrnetmask(var.vpc_cidr)) && try(tonumber(split("/", var.vpc_cidr)[1]) >= 16 && tonumber(split("/", var.vpc_cidr)[1]) <= 20, false)
    error_message = "vpc_cidr must be an IPv4 CIDR block from /16 to /20."
  }
}

variable "api_public_access_cidrs" {
  description = "IPv4 ranges allowed to reach the cluster's public API endpoint."
  type        = list(string)

  # Every request to the endpoint still needs IAM authentication and an
  # access entry. GitHub-hosted runners have no fixed addresses, so a deploy
  # from Actions needs this list to admit every address; a narrower list
  # suits deploys only from known networks.
  validation {
    condition     = length(var.api_public_access_cidrs) > 0 && alltrue([for c in var.api_public_access_cidrs : can(cidrnetmask(c))])
    error_message = "api_public_access_cidrs must hold at least one IPv4 CIDR block."
  }
}

variable "kubernetes_version" {
  description = "Kubernetes minor version of the cluster."
  type        = string
  # The newest version in EKS standard support on 2026-12-02 (1.34 to 1.37
  # listed), and the version CI's kind cluster runs (v1.37.0).
  default = "1.37"

  validation {
    condition     = can(regex("^1\\.[0-9]+$", var.kubernetes_version))
    error_message = "kubernetes_version must be a minor version such as 1.37."
  }
}
