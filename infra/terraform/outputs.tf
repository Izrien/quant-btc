output "ecr_repository_url" {
  description = "Where the release workflow pushes the image; the REGISTRY/<name> part of k8s/overlays/eks."
  value       = aws_ecr_repository.api.repository_url
}

output "cluster_name" {
  description = "Name of the EKS cluster, for building a kubeconfig."
  value       = module.eks.cluster_name
}

output "github_deploy_role_arn" {
  description = "The role the release workflow assumes through OIDC."
  value       = aws_iam_role.github_deploy.arn
}

output "namespace" {
  description = "The namespace the deploy role is confined to; k8s/overlays/eks deploys into it."
  value       = kubernetes_namespace_v1.app.metadata[0].name
}
