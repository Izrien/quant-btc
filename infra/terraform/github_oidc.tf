# GitHub Actions deploys with short-lived credentials from OIDC: no access key
# exists anywhere (ADR-016 §6).

locals {
  # GitHub's OIDC issuer, and the audience the official credentials action
  # requests. Both are public protocol constants, not names of this account.
  github_oidc_host     = "token.actions.githubusercontent.com"
  github_oidc_audience = "sts.amazonaws.com"
  # Release tags only. A job that runs on a tag push gets the subject
  # repo:<owner>/<name>:ref:refs/tags/<tag>. A job that uses a GitHub
  # environment gets an environment subject instead and is refused, so the
  # release job must not set one.
  github_release_subject = "repo:${var.github_repository}:ref:refs/tags/v*"
}

# An account holds one provider per issuer URL: if GitHub's is already there,
# import it instead of creating a second.
resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://${local.github_oidc_host}"
  client_id_list = [local.github_oidc_audience]
}

data "aws_iam_policy_document" "github_trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }

    condition {
      test     = "StringEquals"
      variable = "${local.github_oidc_host}:aud"
      values   = [local.github_oidc_audience]
    }

    condition {
      test     = "StringLike"
      variable = "${local.github_oidc_host}:sub"
      values   = [local.github_release_subject]
    }
  }
}

resource "aws_iam_role" "github_deploy" {
  name               = "${var.cluster_name}-github-deploy"
  description        = "Assumed by this repository's release tags: push the API image, deploy into one namespace."
  assume_role_policy = data.aws_iam_policy_document.github_trust.json
}

data "aws_iam_policy_document" "github_deploy" {
  # The registry login call has no resource-level permissions: "*" is the
  # only resource it accepts. The token it returns can push only where the
  # statement below allows.
  statement {
    sid       = "RegistryLogin"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  # Push to this one repository; no delete, no other repository.
  statement {
    sid = "PushToThisRepository"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:CompleteLayerUpload",
      "ecr:InitiateLayerUpload",
      "ecr:PutImage",
      "ecr:UploadLayerPart",
    ]
    resources = [aws_ecr_repository.api.arn]
  }

  # Read this cluster's endpoint and certificate to build a kubeconfig. What
  # the role may do inside the cluster is set by its access entry (eks.tf).
  statement {
    sid       = "DescribeThisCluster"
    actions   = ["eks:DescribeCluster"]
    resources = [module.eks.cluster_arn]
  }
}

resource "aws_iam_role_policy" "github_deploy" {
  name   = "push-image-and-deploy"
  role   = aws_iam_role.github_deploy.id
  policy = data.aws_iam_policy_document.github_deploy.json
}
