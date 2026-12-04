locals {
  # The lifecycle rule keeps this many images, newest first: enough to roll
  # back several releases, since a rollback redeploys an earlier digest
  # (ADR-016 §1).
  ecr_images_kept = 10
}

resource "aws_ecr_repository" "api" {
  name = var.ecr_repository_name

  # A pushed tag can never be moved to another image. Deploys reference the
  # digest anyway (ADR-016 §1); immutability keeps every tag honest too.
  image_tag_mutability = "IMMUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "api" {
  repository = aws_ecr_repository.api.name

  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the last ${local.ecr_images_kept} images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = local.ecr_images_kept
      }
      action = {
        type = "expire"
      }
    }]
  })
}
