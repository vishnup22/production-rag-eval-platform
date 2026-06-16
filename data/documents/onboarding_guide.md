# Enterprise Onboarding Guide

## Overview

This guide covers the standard enterprise customer onboarding process for the Production RAG Evaluation Platform.

## Onboarding Steps

### 1. Security Review
Complete the security questionnaire and sign the Data Processing Agreement (DPA).

### 2. SSO Configuration
Configure SAML 2.0 or OIDC single sign-on with your identity provider.

### 3. Document Ingestion
Upload enterprise documents (policies, manuals, code docs) via the `/documents/upload` API or bulk ingest endpoint.

### 4. Golden QA Dataset Setup
Create a golden QA dataset with expected answers and source references. This powers regression testing.

### 5. CI Gate Configuration
Configure quality gate thresholds in `config/thresholds.yaml`. Connect GitHub Actions to block deployments on quality regression.

## Timeline

Standard enterprise onboarding takes 2-4 weeks depending on document volume and compliance requirements.

## Support

Dedicated solutions engineer assigned during onboarding. Contact: enterprise-support@example.com
