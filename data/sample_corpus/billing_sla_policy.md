# Enterprise Billing and Service Level Agreement (SLA) Policy

## Monthly Uptime Commitment

We guarantee a **99.95% Monthly Uptime Percentage** for all Enterprise plan production APIs, measured across 5-minute availability intervals excluding scheduled maintenance windows announced at least 72 hours in advance. Pro plan workspaces carry a **99.9% Monthly Uptime Percentage** target.

## Service Credit Tiers

If monthly availability falls below the Enterprise SLA commitment, affected customers are eligible for automatic service credits applied to their next monthly invoice:

| Monthly Uptime Percentage | Service Credit Percentage |
| --- | --- |
| 99.00% to 99.94% | **10%** of monthly platform fee |
| 95.00% to 98.99% | **25%** of monthly platform fee |
| Below 95.00% | **50%** of monthly platform fee |

To claim a service credit, customers must submit a support ticket referencing the incident ID within **30 calendar days** of the end of the billing cycle in which the downtime occurred.

## Usage Metering and Overage Billing

Platform subscriptions include a monthly base allocation of indexed chunks and query executions. Usage exceeding the contracted tier allowance is metered hourly and billed in arrears at the end of each calendar month:

- **Additional Indexed Chunks**: $0.15 per 10,000 chunks per month.
- **Overage Queries**: $1.20 per 10,000 hybrid RAG queries above plan quota.
- **Soft Quota Alerts**: Automated webhook and email notifications fire at **80%** and **100%** of monthly allocation so teams can adjust limits without unexpected invoice spikes.

## Invoicing and Support Response SLAs

Enterprise invoices are issued on the 1st of each month with **Net-30** payment terms via ACH, wire transfer, or Stripe Billing. Enterprise Support guarantees an initial engineer response within **1 hour** for P1 Production Down tickets (24x7) and **4 business hours** for P2 Degraded Service tickets.
