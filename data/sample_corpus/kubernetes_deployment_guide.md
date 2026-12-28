# Kubernetes Production Deployment Guide

## Progressive Delivery with Argo Rollouts

Production microservices run on Amazon EKS (Kubernetes 1.30) and deploy exclusively through GitOps using Argo CD and **Argo Rollouts** canary strategies. Direct `kubectl apply` edits against production namespaces are blocked by RBAC.

A standard canary rollout progresses through four automated traffic weights:

1. **5% traffic** for 5 minutes: validates pod startup, readiness probes, and zero crash loops.
2. **25% traffic** for 10 minutes: compares canary error rate and p99 latency against stable baseline via Prometheus AnalysisTemplates.
3. **50% traffic** for 10 minutes: validates autoscaling headroom under sustained production load.
4. **100% promotion**: completes rollout and scales down the previous ReplicaSet.

If the canary 5xx rate exceeds **1.0%** or p99 latency increases by more than **20%** over baseline, Argo Rollouts automatically aborts and routes 100% of traffic back to the stable revision.

## Health Probes and Graceful Shutdown

Every production container must define three probes and a clean shutdown hook:

- `startupProbe`: Allows up to 60 seconds for cold model or index hydration before liveness checks begin.
- `readinessProbe`: Queries `/healthz` every 5 seconds; pods failing 2 consecutive checks are removed from Service endpoints.
- `livenessProbe`: Restarts deadlocked containers after 3 consecutive failures.
- `terminationGracePeriodSeconds`: Set to **45 seconds** alongside a `preStop` sleep of 5 seconds so Envoy drains in-flight HTTP and SSE connections cleanly with zero dropped requests.

## Autoscaling and High Availability

- **Horizontal Pod Autoscaler (HPA)**: Targets **65% average CPU utilization** or custom p95 queue depth metrics, scaling between a minimum of **3 replicas** and a maximum of **24 replicas** across at least 3 Availability Zones using `topologySpreadConstraints`.
- **Pod Disruption Budget (PDB)**: Every Tier-1 service defines `minAvailable: 2` so node drains and EKS cluster upgrades never cause quorum loss.
