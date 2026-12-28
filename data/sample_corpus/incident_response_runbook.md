# Incident Response Runbook

## Severity Classification and Targets

Our production SRE team classifies incidents into four severity tiers based on customer blast radius and revenue impact.

- **SEV-1 (Critical)**: Complete production outage, data loss risk, or active security breach affecting >10% of enterprise tenants. Mean Time to Acknowledge (MTTA) target is **5 minutes** via PagerDuty high-urgency escalation, and Mean Time to Resolve (MTTR) target is **60 minutes**.
- **SEV-2 (High)**: Major feature degradation, elevated 5xx error rates exceeding 2% for more than 5 minutes, or p99 latency above 1500ms. MTTA target is **15 minutes** and MTTR target is **4 hours**.
- **SEV-3 (Moderate)**: Minor degradation with an available workaround affecting a single non-critical service. MTTA target is **2 business hours**.

## Initial Triage and Command Roles

When a SEV-1 or SEV-2 alert fires, the on-call engineer opens a dedicated `#inc-YYYYMMDD-<slug>` Slack war room and assigns three explicit roles within 10 minutes:

1. **Incident Commander (IC)**: Owns overall mitigation strategy, coordinates rollback approval, and prevents uncoordinated production changes.
2. **Communications Lead**: Posts external status page updates on `status.acme-cloud.io` every **30 minutes** for SEV-1 incidents and notifies Enterprise Support.
3. **Operations Lead**: Executes diagnostics, inspects OpenTelemetry traces, and runs approved remediation commands.

## Mitigation and Rollback Procedure

Stabilization always takes priority over root-cause investigation. If an incident correlates with a deployment from the last 2 hours, execute an immediate rollback before deep debugging:

1. Freeze the CI/CD release pipeline by running `deploy-ctl freeze --env prod`.
2. Roll back the affected Kubernetes service using `kubectl argo rollouts abort <service>` followed by `kubectl argo rollouts undo <service>`.
3. Verify error rate returns below 0.5% and p99 latency drops below 300ms for 10 consecutive minutes.

## Postmortem and Action Item SLA

Every SEV-1 and SEV-2 incident requires a blameless Root Cause Analysis (RCA) postmortem published within **48 business hours** of resolution. All P0 remediation action items identified in the postmortem must be scheduled in the immediate next sprint and completed within **14 calendar days**.
