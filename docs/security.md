# Security and Deployment Notes

FinAssist is an educational prototype. It is not approved for handling real banking data, account credentials,
or real account actions.

## Current safeguards

- Product answers are retrieved from a project-owned knowledge base and citations are restricted to ids
  retrieved during the current agent turn.
- Requests to reveal an actual password, passphrase, OTP, PIN, CVV, or security code are refused.
- Informational policy questions (for example, whether support ever asks for an OTP) remain answerable.
- Account-changing tools can create a pending proposal only. A separate confirmation endpoint is required.
- Pending actions are scoped to the caller-supplied demo user id and expire after a configured time-to-live.
- Transaction analytics use deterministic calculations rather than model-generated numeric estimates.

## Known limitations

- There is no authentication, authorization, session management, or trusted user identity binding.
- User ids are caller-supplied and are not proof of account ownership.
- The confirmation endpoint does not verify a real user's identity.
- Secrets and production credentials have not been integrated or threat-modelled.
- Rate limiting, tamper-evident audit logs, data-retention controls, and security monitoring are absent.
- The LLM and retrieval layer are not a substitute for financial, legal, or security review.

## Before any real deployment

1. Add a trusted identity provider and bind the authenticated principal to every database query.
2. Enforce server-side authorization for transactions, cards, tickets, and every action proposal.
3. Require step-up authentication and an auditable confirmation flow for account-changing actions.
4. Add rate limits, abuse detection, request-size limits, and structured security event logging.
5. Store secrets in a managed secret store; rotate credentials and use TLS for all service connections.
6. Encrypt sensitive data at rest and define retention, deletion, backup, and incident-response procedures.
7. Add dependency scanning, threat modelling, penetration testing, and independent security review.
8. Evaluate the assistant against prompt injection, data leakage, retrieval poisoning, and tool misuse cases.

Do not connect this prototype to real accounts or customer data.
