locals {
  # Two availability zones: the fewest an EKS control plane accepts, and
  # enough for the two replicas to run on nodes in different zones.
  az_count = 2
  # Each subnet is a sixteenth of the VPC (four more prefix bits): two
  # private subnets for the nodes, two public ones for the NAT gateway, and
  # room left for more zones.
  subnet_newbits = 4
}

# Regular zones only: local and wavelength zones need an opt-in and cannot host
# an EKS control plane.
data "aws_availability_zones" "available" {
  state = "available"

  filter {
    name   = "opt-in-status"
    values = ["opt-in-not-required"]
  }
}

module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "6.8.0"

  name = var.cluster_name
  cidr = var.vpc_cidr
  azs  = slice(data.aws_availability_zones.available.names, 0, local.az_count)

  # The nodes run in the private subnets and are not reachable from the
  # internet; the public subnets hold only the NAT gateway.
  private_subnets = [for i in range(local.az_count) : cidrsubnet(var.vpc_cidr, local.subnet_newbits, i)]
  public_subnets  = [for i in range(local.az_count) : cidrsubnet(var.vpc_cidr, local.subnet_newbits, local.az_count + i)]

  # One NAT gateway shared by both zones, not one per zone: half the NAT
  # gateway hours. The trade-off is availability: if the NAT gateway's zone
  # fails, the nodes in the other zone lose outbound access (image pulls from
  # ECR included) until it recovers. One per zone is the production choice.
  enable_nat_gateway     = true
  single_nat_gateway     = true
  one_nat_gateway_per_az = false

  # EKS requires DNS support and DNS hostnames in the VPC.
  enable_dns_support   = true
  enable_dns_hostnames = true
}
