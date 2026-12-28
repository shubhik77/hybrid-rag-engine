# Data Privacy and PII Handling Policy

## Data Classification Tiers

All customer and employee data processed by our platform is categorized into four strict security classifications:

1. **Restricted (PII / Financial)**: Social Security Numbers, payment card numbers, government IDs, raw email addresses, phone numbers, and authentication credentials.
2. **Confidential**: Customer business documents, API payloads, vector embeddings derived from tenant corpora, and internal architecture specifications.
3. **Internal**: Aggregate operational telemetry, anonymized latency histograms, and internal engineering runbooks.
4. **Public**: Marketing documentation, published OpenAPI specs, and public status page announcements.

## Encryption Standards

- **Encryption at Rest**: All Restricted and Confidential data stored in PostgreSQL, S3 buckets, and vector index snapshots must be encrypted using **AES-256-GCM** with envelope encryption managed by AWS KMS. Customer-managed keys (CMK) are rotated automatically every **365 days**.
- **Encryption in Transit**: All external and internal service-to-service traffic requires **TLS 1.3** with mutual TLS (mTLS) enforced inside the Kubernetes service mesh.

## Log Redaction and Tokenization

Raw PII must never be written to application logs, distributed traces, or analytics warehouses. Our structured logging middleware automatically applies regex and NER-based redaction filters that replace emails, phone numbers, bearer tokens, and credit card numbers with deterministic irreversible tokens (`[REDACTED_EMAIL]`, `[REDACTED_TOKEN]`) prior to emitting JSON logs to CloudWatch and Datadog.

## GDPR and CCPA Data Subject Requests

Upon receiving a verified **GDPR Article 17 Right to Erasure** or CCPA deletion request, the Privacy Operations pipeline must purge all primary records, search indices, vector chunks, and S3 staging artifacts within **30 calendar days**. Encrypted database backups expire naturally via a **35-day rolling retention window**, and a cryptographic tombstone table guarantees deleted records are never restored during disaster recovery drills.
