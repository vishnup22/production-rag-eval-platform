# Security Policy

## Data Encryption

Customer data is encrypted at rest using **AES-256** encryption. Encryption keys are managed via AWS KMS with automatic rotation every 90 days.

Data in transit is protected using TLS 1.3 for all API endpoints and internal service communication.

## Compliance Certifications

The platform is **SOC 2 Type II** certified. Annual audits are conducted by a third-party auditor. We also maintain GDPR compliance for EU customer data.

## Access Control

- Role-based access control (RBAC) for all admin functions
- Multi-factor authentication required for production access
- API keys are scoped to minimum required permissions

## Incident Response

Security incidents are reported within 24 hours to affected customers. Our incident response team operates 24/7.
