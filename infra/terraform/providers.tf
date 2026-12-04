provider "aws" {
  region = var.region

  default_tags {
    tags = {
      project    = "quant-btc"
      managed-by = "terraform"
    }
  }
}

# The kubernetes provider reaches the cluster this configuration creates, as
# the identity that runs Terraform (cluster admin through the creator's access
# entry, eks.tf). Its one resource is the namespace the deploy role is
# confined to. The token comes from an exec call on every request rather than
# from a token data source: such a token expires after 15 minutes, and the
# first run spends longer than that creating the cluster and its nodes before
# it reaches the namespace.
#
# The provider's docs advise against a cluster made in the same configuration.
# The first run works: the namespace waits for module.eks; each call gets a token.
# Replacing the cluster leaves its host unknown at plan: target module.eks first.
provider "kubernetes" {
  host                   = module.eks.cluster_endpoint
  cluster_ca_certificate = base64decode(module.eks.cluster_certificate_authority_data)

  exec {
    api_version = "client.authentication.k8s.io/v1beta1"
    command     = "aws"
    args        = ["eks", "get-token", "--cluster-name", module.eks.cluster_name, "--region", var.region]
  }
}
