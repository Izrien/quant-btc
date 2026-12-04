locals {
  # The one namespace the deploy role may change; k8s/overlays/eks sets the
  # same namespace on every resource it renders.
  namespace = "quant-btc"

  # t3.small: 2 burstable vCPUs and 2 GiB. A node holds one API replica (a
  # 64 MiB request and a 256 MiB limit, k8s/base/deployment.yaml) plus the
  # system pods (VPC CNI with its network policy agent, kube-proxy, CoreDNS),
  # well within its allocatable memory, and up to 11 pods (3 network
  # interfaces with 4 addresses each). The service is idle between requests,
  # so burstable CPU is enough. x86_64 rather than Graviton (t4g) because CI
  # builds the image for amd64 only.
  node_instance_type = "t3.small"
  # Two nodes, so the two replicas can run on different nodes
  # (topologySpreadConstraints in k8s/base/deployment.yaml); a third is
  # headroom for a manual scale-up. Nothing autoscales (ADR-016 §4).
  node_min_size     = 2
  node_desired_size = 2
  node_max_size     = 3
  # IMDSv2 only, with a hop limit of 1: the reply to a pod in its own network
  # namespace needs one more hop and is dropped, so the API pods cannot reach
  # the instance metadata service or the node role's credentials. Host-network
  # pods still can: the system ones (VPC CNI, kube-proxy) do, and the
  # namespace's Pod Security level (below) forbids any in quant-btc.
  node_metadata_hop_limit = 1
  # Pod Security "restricted", enforced on the namespace and pinned to the
  # cluster's version. k8s/base/deployment.yaml meets it.
  pod_security_level = "restricted"
}

data "aws_partition" "current" {}

module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "21.30.2"

  name               = var.cluster_name
  kubernetes_version = var.kubernetes_version

  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets

  # Access entries only: the aws-auth ConfigMap is not read at all.
  authentication_mode = "API"
  # The identity that runs Terraform gets cluster admin through an access
  # entry, because it creates the namespace below.
  enable_cluster_creator_admin_permissions = true

  # The public endpoint is how GitHub-hosted runners reach the API; see
  # variables.tf for the address list.
  endpoint_public_access       = true
  endpoint_public_access_cidrs = var.api_public_access_cidrs

  # No pod calls the cloud's APIs, so the cluster gets no OIDC provider for
  # service-account roles.
  enable_irsa = false

  addons = {
    coredns    = {}
    kube-proxy = {}
    vpc-cni = {
      # Installed before the nodes join, so they start with this config.
      before_compute = true
      # The VPC CNI's network policy agent makes this cluster enforce
      # k8s/base/networkpolicy.yaml.
      configuration_values = jsonencode({ enableNetworkPolicy = "true" })
    }
  }

  eks_managed_node_groups = {
    default = {
      ami_type       = "AL2023_x86_64_STANDARD"
      instance_types = [local.node_instance_type]
      min_size       = local.node_min_size
      desired_size   = local.node_desired_size
      max_size       = local.node_max_size

      metadata_options = {
        http_endpoint               = "enabled"
        http_tokens                 = "required"
        http_put_response_hop_limit = local.node_metadata_hop_limit
      }
    }
  }

  # The deploy role edits workloads in one namespace and nothing else.
  # AmazonEKSEditPolicy maps to Kubernetes' edit role, which covers every kind
  # in k8s/base (ServiceAccount, Deployment, Service, PodDisruptionBudget,
  # NetworkPolicy) but not namespaces, roles or role bindings. Edit rights
  # alone could still start a privileged or host-network pod and take over a
  # node; the namespace's Pod Security level refuses such pods, and the role
  # cannot change that label.
  access_entries = {
    github_deploy = {
      principal_arn = aws_iam_role.github_deploy.arn
      policy_associations = {
        edit = {
          policy_arn = "arn:${data.aws_partition.current.partition}:eks::aws:cluster-access-policy/AmazonEKSEditPolicy"
          access_scope = {
            type       = "namespace"
            namespaces = [local.namespace]
          }
        }
      }
    }
  }
}

# Created here because a role confined to one namespace cannot create it.
resource "kubernetes_namespace_v1" "app" {
  metadata {
    name = local.namespace
    labels = {
      "app.kubernetes.io/part-of"                  = "quant-btc"
      "pod-security.kubernetes.io/enforce"         = local.pod_security_level
      "pod-security.kubernetes.io/enforce-version" = "v${var.kubernetes_version}"
    }
  }

  # The creator's admin access entry must exist before the first call.
  depends_on = [module.eks]
}
