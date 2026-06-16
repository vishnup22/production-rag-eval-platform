# Service Level Agreement (SLA)

## Availability

The platform guarantees **99.9% uptime** measured monthly, excluding scheduled maintenance windows.

## Latency

The API SLA guarantees:

- **p95 latency under 2 seconds** for retrieval and generation combined
- **p99 latency under 5 seconds** for end-to-end RAG queries
- Retrieval-only queries: p95 under 200ms

## Evaluation Pipeline

CI evaluation runs must complete within 10 minutes for datasets up to 100 golden QA samples.

## Support Response Times

| Tier       | Critical | High  | Normal |
|------------|----------|-------|--------|
| Standard   | 4 hours  | 8 hrs | 24 hrs |
| Enterprise | 1 hour   | 4 hrs | 8 hrs  |

## Remediation

SLA breaches entitle customers to service credits per the MSA terms.
