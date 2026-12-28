# API Rate Limiting Architecture

## Overview and Enforcement Layer

All public API traffic enters through our Envoy API Gateway tier, which enforces distributed rate limiting backed by a multi-AZ Redis Cluster. Rate limiting protects downstream microservices from noisy-neighbor traffic spikes, credential stuffing, and runaway client retry loops.

## Token Bucket and Sliding Window Algorithms

We use a dual-layer algorithm to balance short bursts with sustained fairness:

- **Token Bucket (Burst Control)**: Each API key is assigned a bucket capacity and steady refill rate executed atomically via a Redis Lua script (`EVALSHA`). Atomic Lua execution eliminates race conditions between read-check-decrement steps across concurrent gateway pods.
- **Sliding Window Counter (Quota Governance)**: Tracks rolling 60-minute and 24-hour request volumes per `tenant_id` to enforce contractual plan limits.

## Tier Quotas and Burst Allowances

| Plan Tier | Sustained Rate | Burst Capacity | Concurrent Streams |
| --- | --- | --- | --- |
| Free | 60 requests/min | 15 requests | 2 |
| Pro | 600 requests/min | 120 requests | 15 |
| Enterprise | 6,000 requests/min | 1,000 requests | 100 |

Enterprise customers may request custom per-endpoint overrides via their Technical Account Manager.

## HTTP 429 Response Headers and Client Backoff

When a caller exceeds its quota, the gateway rejects the request with status code **HTTP 429 Too Many Requests** and includes standard rate-limit telemetry headers:

- `X-RateLimit-Limit`: Total requests permitted in the current window.
- `X-RateLimit-Remaining`: Remaining tokens before throttling occurs.
- `X-RateLimit-Reset`: Unix epoch timestamp when the bucket refills.
- `Retry-After`: Minimum number of seconds the client must wait before retrying.

Clients must implement **exponential backoff with full jitter** capped at 32 seconds rather than tight retry loops.

## Fail-Open Circuit Breaker

If the Redis rate-limiter cluster latency exceeds **25ms p99** or becomes unreachable for 5 consecutive seconds, Envoy trips a local fail-open circuit breaker and falls back to an in-memory per-pod emergency limiter set to 2x normal tenant burst capacity so customer API availability is preserved.
