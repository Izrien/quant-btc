# ADR 016: Deployment pipeline — Kubernetes, CI/CD and an AWS target

**Status:** Accepted
**Date:** 2026-12-01
**Deciders:** Izrien
**Supersedes:** -
**Superseded by:** -

## Context

v1.0.0 serves both PREREG-003 forecasts from a FastAPI service (ADR-014) with two endpoints, `/health` and `/forecast`. The image contains only `src/api/`, `src/vol1_core/` and the committed model file `src/api/artifacts/vol1_models.json`. It runs locally with `compose.yaml`. CI's `docker` job builds it, starts it with compose, and checks `/health`, `/forecast` and that it runs as a non-root user. There is no cloud deployment.

Three properties of the service shape any deployment:

1. **Stateless and offline.** Each request carries its own hourly closes. The service holds no state, reads no database and makes no outbound calls.
2. **No secrets.** It uses no credentials of any kind.
3. **The model is inside the image.** The image digest identifies the code and the model together, so a rollback is a redeploy of the previous digest.

The project closes with a showcase of the whole path from a commit to a running, health-checked deployment. This is not a production requirement: the service has no users and no SLO. Kubernetes is more than one stateless service needs. It is chosen to demonstrate the pattern, and this record says so.

## Decision

### 1. One image per commit, deployed by digest

CI builds one image per commit. Any deployment that pulls from a registry references the image by digest, never by a mutable tag. The CI cluster pulls nothing: the job loads the image it built straight into the kind node and checks that every pod runs exactly that image. The model stays inside the image, as ADR-014 decided.

### 2. Kubernetes manifests with Kustomize

`k8s/base/` holds a Deployment, a Service (ClusterIP), a PodDisruptionBudget, a NetworkPolicy and a ServiceAccount. Two overlays change only the image reference and environment-specific settings:

- `k8s/overlays/kind/`: the local and CI cluster;
- `k8s/overlays/eks/`: the AWS target (§6).

Kustomize rather than Helm: a single service needs no templating, and Kustomize is built into kubectl. Nothing is exposed outside the cluster; an Ingress is out of scope.

### 3. The same hardening as compose

- `runAsNonRoot` with the image's own user, `readOnlyRootFilesystem`, `allowPrivilegeEscalation: false`, all capabilities dropped, and the `RuntimeDefault` seccomp profile.
- `automountServiceAccountToken: false`, because the service never calls the Kubernetes API.
- A NetworkPolicy that denies all egress and allows ingress only on the service port. Whether a cluster enforces it depends on its network plugin; the policy states the intent either way.

### 4. Availability and resources

- Two replicas, spread across nodes where the cluster has more than one, and rolling updates with `maxUnavailable: 0` and `maxSurge: 1`, so a deploy never drops below two ready pods.
- Readiness and liveness probes on `/health`. Readiness decides when a pod receives traffic; liveness restarts a process that stops answering.
- A PodDisruptionBudget with `minAvailable: 1`, so node maintenance cannot evict both pods at once.
- A memory request and limit, and a CPU request without a CPU limit. A memory limit protects the node; a CPU limit throttles the process even when the node has CPU to spare. CI records the container's peak memory, and the limit is set from that measurement.
- No autoscaler: there is no load to scale on.

### 5. CI deploys every change to a real cluster

A new CI job, `k8s`, runs on every pull request and every push to `develop` and `main`:

1. build the image;
2. create a kind cluster on the runner and load the image into it;
3. apply `k8s/overlays/kind` and wait for the rollout;
4. repeat the `docker` job's `/health` and `/forecast` checks through the Service;
5. validate the rendered manifests of both overlays against the Kubernetes schemas with kubeconform.

Every tool is pinned by version and checksum, and every new action by commit SHA. Schema validation is the only check the `eks` overlay gets, because it is never applied.

### 6. AWS as code, validated but not applied

`infra/terraform/` describes the AWS target:

- an ECR repository with immutable tags and scan on push;
- an EKS cluster with a managed node group;
- an IAM role that GitHub Actions assumes through OIDC, limited to this repository's release tags (v*), which only the owner can create, so deploys use short-lived credentials and no key is ever stored.

CI runs `terraform fmt -check`, `terraform validate` and `tflint` on it. Nothing is applied: no cluster exists and nothing accrues a bill. The state backend is local; a real deployment would move it to a remote backend whose names stay out of the repository.

### 7. Releases

A workflow on version tags builds the image, scans it with Trivy, runs §5's kind checks on it, and only then pushes it to GitHub's container registry, so nothing unscanned or untested is published. Its EKS job is written but disabled until a cluster exists: a repository variable that only the owner sets enables it, and it reads the role and the target's names from repository secrets, so none of them is in the repository.

## Consequences

- **Gained.** Every change proves that the image deploys and serves on Kubernetes, not only under compose. The AWS path is reviewable code. Nothing runs at a cost, and no long-lived credential exists anywhere.
- **Cost.** A few minutes more CI per run for the kind cluster and the deploy, and more pinned tool versions to maintain. Kubernetes adds concepts this service does not need; compose remains the recommended way to run it locally.
- **Risk.** The `eks` overlay and the Terraform are never exercised against a real cluster, so they can drift from what EKS accepts. Both overlays share the tested base and differ only in how they reference the image and in the eks overlay's namespace, and the Terraform is validated on every change. Applying it would incur EKS control-plane and node charges; check current pricing first.

## Alternatives considered

- **Compose only.** Simplest, and enough for this service. Rejected only because the goal is to show the Kubernetes pattern.
- **ECS on Fargate, or App Runner.** Cheaper and simpler than EKS for one stateless service, and the honest production choice if this service ever ran on AWS alone. Rejected for the showcase because it does not carry over beyond AWS.
- **Helm.** Templating that one service does not need.
- **Argo CD.** Pull-based deploys with drift detection, worth it with several services or environments. Out of scope; the natural next step.
- **A real EKS cluster.** Real evidence, but a monthly bill and new credentials for a closed project. Rejected.

## Known gaps

Trivy's configuration scan of 2026-12-02 found seven settings that no decision above covers; five sit inside the downloaded registry modules. None is set, for the reason given; each line says what to set if the target is ever applied.

- **Workloads in the default namespace (KSV-0110, `k8s/base/deployment.yaml`).** The base and the kind overlay run in `default` on CI's throwaway kind cluster; the eks overlay already sets `quant-btc`. If another overlay is added: give it its own namespace, as eks does.
- **ECR without a customer-managed key (AWS-0033, `infra/terraform/ecr.tf`).** Images are encrypted with the AWS-managed key. Not set: nothing is applied, and a customer-managed KMS key is a standing charge plus a key policy to maintain. If applied: an `encryption_configuration` block with `encryption_type = "KMS"` and that key.
- **EKS controller-manager logs off (AWS-0038, module `eks`).** The module's default `enabled_log_types` is `api`, `audit` and `authenticator`. Not set: no cluster runs, and CloudWatch log ingestion and storage are charged. If applied: add `"controllerManager"` to `enabled_log_types`.
- **EKS scheduler logs off (AWS-0038, module `eks`).** Same input, same reason. If applied: add `"scheduler"` to `enabled_log_types`.
- **Public EKS API endpoint (AWS-0040, module `eks`).** `endpoint_public_access = true`, limited to `var.api_public_access_cidrs` (`infra/terraform/eks.tf`): a validate-only target has no VPN or bastion to reach a private endpoint, and adding one is a standing charge. If applied: `endpoint_public_access = false` with access through a VPN or SSM, or at least only the operator's own address in the CIDR list.
- **Node security group allows all egress (AWS-0104, module `eks`).** The module's recommended rules open node egress so nodes can pull images and fetch tokens; the pods themselves have none (§3's NetworkPolicy). Not set: closing it needs VPC endpoints (ECR API and DKR, S3, STS, CloudWatch Logs), each a standing charge. If applied: `node_security_group_enable_recommended_rules = false`, those endpoints, and node egress only to them through `node_security_group_additional_rules`.
- **No VPC flow logs (AWS-0178, module `vpc`).** Not set: no VPC exists, and flow-log ingestion and storage are charged. If applied: `enable_flow_log = true` with `create_flow_log_cloudwatch_log_group = true` and `create_flow_log_cloudwatch_iam_role = true`.

## References

- ADR-014 (serving both PREREG-003 models).
