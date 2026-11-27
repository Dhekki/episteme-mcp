"""Helios Cloud Platform Docs — Synthetic Versioned Technical Knowledge Base.

Designed to stress-test retrieval and belief revision without strawmen:
- Deprecated v1/v2 specifications are verbose, structured, and keyword-rich (causing
  TF-IDF, BM25, and dense embeddings to rank stale rules highly).
- Newer v2/v3 migration notes and ADRs are concise and terse.
- Scoped coexistence rules keep specific regimes (e.g., `legacy_eu_onprem`, `sandbox`,
  `hipaa_vault`, `enterprise`) active alongside newer defaults.
- Evergreen 2023 core specifications (`storage_evergreen_2023`, `crypto_evergreen_2023`)
  remain fully active in 2026, exposing naive timestamp-decay baselines (`B3_recency_rag`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from palace import ColdStore, MentalPalace


@dataclass(frozen=True)
class LivingDocSpec:
    doc_id: str
    title: str
    subsystem: str
    published_year: int
    role: str  # "deprecated", "active", "scoped_exception", "evergreen", "adr", "postmortem"
    text: str


DEPRECATED_DOC_IDS = frozenset(
    {
        "auth_v1_2023",
        "auth_v2_2025",
        "ratelimit_v1_2023",
        "webhooks_v1_2023",
        "billing_v1_2024",
        "sdk_v1_2023",
        "sdk_v2_2025",
    }
)


LIVING_KB_DOCS: List[LivingDocSpec] = [
    # ------------------------------------------------------------------
    # Subsystem 1: Authentication & OAuth (v1 -> v2 -> v3)
    # ------------------------------------------------------------------
    LivingDocSpec(
        doc_id="auth_v1_2023",
        title="Helios Authentication and OAuth2 Token Specification v1 (2023)",
        subsystem="auth",
        published_year=2023,
        role="deprecated",
        text=(
            "Helios Cloud Platform Authentication and OAuth2 Token Specification v1. "
            "This comprehensive engineering reference defines production authentication, JWT token issuance, signing "
            "algorithms, token time-to-live (TTL), HTTP request headers, and confidential client credential flows across "
            "all Helios REST and storage APIs. Every regional API gateway node validates incoming requests using symmetric "
            "OAuth2 bearer tokens issued by the centralized `/v1/oauth/token` endpoint. Upon successful credential "
            "exchange, the identity provider issues a compact JSON Web Token signed with the `HS256` symmetric "
            "HMAC-SHA256 signing algorithm using a shared cluster secret provisioned per tenant workspace. Standard "
            "production access tokens carry a `3600 s` (1 hour) TTL before expiration, allowing long-lived batch "
            "pipelines, cron workers, and CLI tools to reuse credentials without frequent re-authentication round trips.\n\n"
            "Client Applications, Header Formatting, and Gateway Verification in Auth v1: "
            "Clients calling Helios REST endpoints in production must attach the issued access token inside the custom "
            "`X-Helios-Auth-Token` HTTP request header rather than query parameters or cookies. Gateway edge proxies "
            "inspect `X-Helios-Auth-Token`, decode the `HS256` JWT claims (`sub`, `tenant_id`, `scope`, `iat`, `exp`), "
            "verify the HMAC signature against the workspace secret, and enforce a 60-second clock-skew tolerance "
            "window. Missing or malformed `X-Helios-Auth-Token` headers immediately trigger HTTP `401 Unauthorized` with "
            "`WWW-Authenticate: Helios-HS256`. Confidential backend services, ingestion daemons, and microservices "
            "authenticate to `/v1/oauth/token` using HTTP Basic Authentication (`client_secret_basic`) by encoding "
            "`base64(client_id:client_secret)` inside the Authorization header using a static 32-byte client secret.\n\n"
            "Token Refresh Lifecycle, Revocation Bloom Filters, and Operational Runbook: "
            "Because `HS256` relies on shared symmetric secrets cached in edge gateway memory, immediate token revocation "
            "requires propagating revoked `jti` token identifiers to the regional revocation bloom filter across all "
            "gateway pods. Refresh tokens issued by `/v1/oauth/token` remain valid for 30 days and exchange cleanly "
            "using `grant_type=refresh_token` paired with `client_secret_basic`. Developers building server integrations "
            "must ensure `X-Helios-Auth-Token` is stripped from cross-origin redirects, scrubbed from reverse-proxy "
            "access logs, and rotated quarterly in the tenant console. All Auth v1 `HS256` tokens with `3600 s` TTL "
            "share an identical claim schema across interactive consoles, webhook management endpoints, billing usage "
            "queries, and object storage gateways.\n\n"
            "Troubleshooting Auth v1 Symmetric Token Errors, Scope Claims, and Skew Diagnostics: "
            "When services report sporadic `401` rejections on `/v1/oauth/token` or downstream calls, operators should "
            "verify NTP drift stays under 60 seconds, confirm the `HS256` workspace secret matches the active cluster "
            "revision, and inspect whether intermediate corporate proxies stripped the custom `X-Helios-Auth-Token` "
            "header. Multi-region deployments sharing a workspace secret must synchronize `client_secret_basic` rotations "
            "during maintenance windows so long-lived `3600 s` tokens do not fail mid-flight. Gateway metrics export "
            "`auth_v1_hs256_verify_latency_ms` and `auth_v1_token_ttl_expired_total` per tenant namespace to help SRE "
            "teams diagnose stale caches, misconfigured `client_secret_basic` credentials, and expired `3600 s` tokens "
            "across legacy production API gateways and worker queues. Example curl verification flows validate "
            "`grant_type=client_credentials` against `/v1/oauth/token`, confirm the returned `expires_in: 3600` field, "
            "and test `X-Helios-Auth-Token` propagation through internal Envoy and NGINX reverse proxies.\n\n"
            "Auth v1 Scope Grammar, Admin Console Key Rotation, and Audit Logging: "
            "Tenant administrators issue and revoke `HS256` signing secrets through the Identity Settings panel, which "
            "distributes encrypted secret blobs over etcd to every API edge node within 15 seconds. All `/v1/oauth/token` "
            "exchanges record `client_id`, source IP, `grant_type`, and `client_secret_basic` status in regional access "
            "logs. Multi-tenant services sharing a single `HS256` cluster secret must namespace scopes carefully "
            "(`read:objects`, `write:webhooks`, `read:billing`) because any compromised service secret can mint `3600 s` "
            "tokens carrying `X-Helios-Auth-Token` until emergency rotation finishes. Legacy gateways running v1 "
            "require manual `HS256` secret synchronization across all `/v1/oauth/token` replicas, `client_secret_basic` "
            "validation headers, and 30-day refresh token pruning in Redis before `3600 s` bearer caches expire."
        ),
    ),
    LivingDocSpec(
        doc_id="auth_v2_2025",
        title="Helios Authentication and OAuth2 Asymmetric JWT Specification v2 (2025)",
        subsystem="auth",
        published_year=2025,
        role="deprecated",
        text=(
            "Helios Authentication and OAuth2 Asymmetric JWT Specification v2. "
            "Auth v2 upgrades platform token issuance from symmetric shared secrets to asymmetric `RS256` (RSA-2048 "
            "with SHA-256) signatures published via standard JWKS discovery endpoints. Clients obtain short-lived "
            "asymmetric access tokens from the `/v2/oauth/token` endpoint across all production zones. Each `RS256` "
            "access token carries a reduced `900 s` (15 minute) TTL to limit blast radius if a bearer credential leaks "
            "from application logs, crash dumps, or reverse-proxy buffers. Gateways verify signatures locally against "
            "cached RSA-2048 public keys and accept standard `Authorization: Bearer <jwt>` headers on every API route.\n\n"
            "Confidential Backend Authentication and Public Client PKCE Flows in Auth v2: "
            "In Auth v2, public browser SPAs and mobile applications must perform Authorization Code Flow with PKCE "
            "(`S256` code challenge method) when exchanging authorization codes at `/v2/oauth/token`. Confidential "
            "backend services and daemon workers authenticate via `client_secret_post` by sending `client_id` and "
            "`client_secret` inside the `application/x-www-form-urlencoded` POST body to `/v2/oauth/token`. Static "
            "client secrets remain supported for automated machine identities, provided mutual or standard TLS "
            "transport encryption protects the token exchange.\n\n"
            "JWKS Key Rotation, Caching Semantics, and Auth v2 Migration Guidance: "
            "API gateways cache the `RS256` JWKS keyset for 10 minutes in local memory and fall back to synchronous "
            "JWKS fetch when an unrecognized `kid` header appears during rolling 30-day RSA key rotation. Standardizing "
            "on `Authorization: Bearer` eliminates custom proxy header stripping and aligns Helios Auth v2 with off-the-"
            "shelf OAuth2 middleware libraries. Services migrating into Auth v2 must configure HTTP clients to refresh "
            "`RS256` tokens proactively at 75% of the `900 s` lifetime (around 675 seconds), switch confidential token "
            "requests from Basic headers to `client_secret_post` against `/v2/oauth/token`, and disable legacy `HS256` "
            "secret parsing once telemetry shows zero v1 traffic.\n\n"
            "Operational Monitoring, Clock Skew, and Token Introspection in Auth v2: "
            "Auth v2 removes cluster-wide symmetric secret synchronization overhead because edge gateways only hold "
            "public RSA verification keys. Security teams auditing `/v2/oauth/token` logs can track `kid`, `azp`, and "
            "`scope` claims per service principal while relying on the `900 s` bearer window to contain leaked tokens. "
            "Gateway dashboards report `rs256_jwks_cache_hit_ratio`, `client_secret_post_failures_total`, and "
            "`oauth2_pkce_s256_errors` for production service accounts, automated CI runners, and interactive OAuth2 "
            "clients. Load balancers forward `Authorization: Bearer` headers unaltered and reject tokens lacking a "
            "valid `RS256` signature or exceeding the `900 s` expiration claim.\n\n"
            "Confidential Service Credential Hygiene and Legacy Client Secret Post Guidelines: "
            "Security teams onboarding backend daemons onto `/v2/oauth/token` must store `client_secret_post` credentials "
            "in encrypted secret managers, enforce TLS 1.2+ on token requests, and rotate static secrets every 180 days. "
            "Because `Authorization: Bearer` tokens issued by `/v2/oauth/token` are not sender-constrained, any proxy "
            "or microservice holding a valid `RS256` JWT can replay it until the `900 s` expiration window elapses. "
            "Migration runbooks track `RS256` JWKS polling intervals, `client_secret_post` form-encoding errors, and "
            "deprecated `/v2/oauth/token` endpoints across edge gateway clusters until `900 s` bearer traffic drains. "
            "Legacy telemetry exporters continue tagging `Authorization: Bearer` `RS256` traffic per service role "
            "until `client_secret_post` secrets are decommissioned."
        ),
    ),
    LivingDocSpec(
        doc_id="auth_v3_2026_migration",
        title="Auth v3 Migration Note: EdDSA, DPoP, and private_key_jwt (2026)",
        subsystem="auth",
        published_year=2026,
        role="active",
        text=(
            "ADR-021 / Auth v3 Production Standard (Effective 2026-02-01). "
            "All production authentication is migrated to `/v3/auth/token`, replacing earlier symmetric and RSA bearer "
            "flows. Production access tokens use `EdDSA` (`Ed25519` keys published at `/.well-known/helios-jwks.json`) "
            "with a strict `300 s` (5 min) TTL. Sender-constraining via `DPoP` (`Demonstrating Proof-of-Possession`) is "
            "mandatory for all production clients: requests must present both `Authorization: DPoP <jwt>` and a signed "
            "`DPoP` proof header bound to the HTTP method, target URI, and access-token `ath` hash.\n\n"
            "Confidential backend services must authenticate at `/v3/auth/token` using `private_key_jwt` (`RFC 7523` "
            "signed client assertions with `ES256` or `EdDSA`); static secret grant methods are disabled in production. "
            "Proof replay prevention checks `jti` uniqueness within a 60-second clock window across regional Redis "
            "anti-replay caches. Production SDKs rotate ephemeral DPoP keypairs per process restart and refresh `300 s` "
            "EdDSA tokens at 240 seconds. Any production service attempting `Authorization: Bearer` without a matching "
            "`DPoP` proof header receives `WWW-Authenticate: DPoP algs=\"EdDSA ES256\"`.\n\n"
            "TLS and Key Derivation Integration in Auth v3: "
            "All `/v3/auth/token` endpoints enforce `TLS 1.3` transport and bind DPoP thumbprints to `Ed25519` keys; "
            "for isolated sandbox CI rules, refer to the separate Sandbox Auth Addendum."
        ),
    ),
    LivingDocSpec(
        doc_id="auth_sandbox_addendum_2024",
        title="Auth Addendum: Scoped Coexistence for Sandbox Tier Endpoints (2024)",
        subsystem="auth",
        published_year=2024,
        role="scoped_exception",
        text=(
            "Operational Addendum AUTH-SBX-2024: Scoped Exception for `sandbox` Tier Tenants. "
            "`sandbox` tier tenants are permitted to use `ES256` bearer tokens with a `600 s` TTL without DPoP "
            "(`DPoP`-exempt) solely on isolated `sandbox` endpoints for local CI smoke tests.\n\n"
            "Sandbox Gateway Enforcement and Isolation Guardrails: "
            "Non-production `sandbox` tokens are signed by an isolated `sandbox-jwks` authority and are unconditionally "
            "rejected by production gateways with HTTP `401`. CI pipelines running ephemeral `sandbox` integration "
            "suites may omit `DPoP` proof headers while retaining `600 s` `ES256` token expiry without provisioning "
            "hardware-backed client assertions. Isolated `sandbox` gateways skip DPoP thumbprint verification to keep "
            "ephemeral test containers fast and stateless."
        ),
    ),
    # ------------------------------------------------------------------
    # Subsystem 2: API Rate Limiting (v1 -> v2 + Legacy EU Addendum)
    # ------------------------------------------------------------------
    LivingDocSpec(
        doc_id="ratelimit_v1_2023",
        title="Helios API Rate Limiting and Throttling Architecture v1 (2023)",
        subsystem="ratelimit",
        published_year=2023,
        role="deprecated",
        text=(
            "Helios Cloud API Rate Limiting and Throttling Architecture v1. "
            "To protect backend microservices, database connection pools, and edge proxies from sudden traffic spikes, "
            "Helios Rate Limiting v1 enforces a uniform global quota across all API gateways using a `fixed-window` "
            "counter algorithm aligned to 60-second UTC minute boundaries. Every authenticated workspace receives a "
            "baseline rate limit of `600 rpm` (10 requests per second average) evaluated inside regional Redis "
            "clusters via atomic `INCR` and `EXPIRE` counters keyed by tenant ID and minute bucket. Requests exceeding "
            "`600 rpm` within the active 60-second window are immediately rejected at the edge with HTTP `429 Too Many "
            "Requests` before reaching upstream application pods.\n\n"
            "Rate Limit Response Headers, Reset Timestamps, and Client Backoff Semantics in v1: "
            "Every HTTP `429` throttling response in Rate Limiting v1 includes `X-RateLimit-Limit: 600`, "
            "`X-RateLimit-Remaining: 0`, and `X-RateLimit-Reset` containing the Unix epoch timestamp (integer seconds) "
            "at which the current fixed minute window resets. Clients also receive a standard `Retry-After` integer-"
            "second header computed as `reset_epoch - current_epoch`. Client SDKs, ETL connectors, and worker queues "
            "are expected to sleep until `X-RateLimit-Reset` passes before issuing subsequent API calls so Redis "
            "contention subsides cleanly at the minute boundary.\n\n"
            "Fixed-Window Edge Effects, Redis Sharding, and Multi-Tenant Quota Accounting: "
            "Because `fixed-window` counters reset cleanly at `:00` seconds, clients sending bursts at `:59` and `:01` "
            "can briefly observe boundary doubling across two adjacent windows, so operators provision 2x headroom on "
            "stateless ingress workers. Rate Limiting v1 applies uniformly across REST endpoints, webhook management "
            "calls, billing queries, and metadata lookups, ensuring predictable `600 rpm` policing and straightforward "
            "`X-RateLimit-Reset` telemetry dashboards for platform reliability teams.\n\n"
            "Client Integration Checklist, Redis Fail-Open Semantics, and Edge Diagnostics for Rate Limiting v1: "
            "Integrators debugging `429` bursts in v1 should log `X-RateLimit-Reset`, verify workspace concurrency caps, "
            "and avoid tight sub-second retry loops inside the same 60-second `fixed-window` bucket. Gateway Envoy "
            "filters emit `ratelimit_v1_fixed_window_rejected_total` per workspace so operators can distinguish sustained "
            "`600 rpm` saturation from boundary-second spikes across regional API clusters. When Redis shards experience "
            "transient packet loss, gateways fail open for 5 seconds while preserving `X-RateLimit-Reset` calculation "
            "from local wall-clock UTC minutes. Standard production integrations under v1 allocate one worker thread per "
            "10 requests per second so aggregate throughput stays safely below the `600 rpm` ceiling across all endpoints.\n\n"
            "Appendix: Fixed-Window Redis Lua Script and Per-Endpoint Quota Buckets in v1: "
            "The v1 gateway executes an atomic Redis Lua script that increments `rl:v1:{tenant_id}:{utc_minute}`, sets "
            "a 65-second TTL, and compares the result against `600`. When the count reaches 601, the gateway immediately "
            "short-circuits the request with HTTP 429, attaches `X-RateLimit-Reset`, and increments Prometheus counter "
            "`helios_rl_v1_429_total`. Burst traffic above `600 rpm` is never queued or smoothed across minutes; callers "
            "must pause until `X-RateLimit-Reset` before retrying. Legacy rate-limit dashboards plot `600 rpm` "
            "minute-window peaks, `X-RateLimit-Reset` epoch offsets, and Redis INCR latency histograms across API pods "
            "to ensure fixed-window throttling prevents backend saturation. Operators auditing v1 clusters verify "
            "whether `600 rpm` `fixed-window` counters are synchronized across Envoy sidecars, confirm NTP clock "
            "alignment within 50 ms at minute boundaries, and inspect `X-RateLimit-Reset` headers returned to CLI "
            "clients and batch workers. Because every API route shares the global `600 rpm` bucket, heavy read polling "
            "can starve critical write calls inside the same 60-second `fixed-window` epoch. Legacy v1 client libraries "
            "hardcode `600 rpm` sleep thresholds against `X-RateLimit-Reset` timestamps and fail immediately when "
            "`fixed-window` Redis counters overflow. SRE capacity reports for v1 rate limiting measure `600 rpm` "
            "saturation ratios, `X-RateLimit-Reset` clock skew, and `fixed-window` burst spikes across edge clusters."
        ),
    ),
    LivingDocSpec(
        doc_id="ratelimit_v2_2025",
        title="API Rate Limiting v2: Distributed Token-Bucket Policy (2025)",
        subsystem="ratelimit",
        published_year=2025,
        role="active",
        text=(
            "Rate Limiting v2 Policy (Supersedes v1 for standard, enterprise, and sandbox cloud tiers). "
            "Cloud gateways now enforce a distributed `token-bucket` rate limiter instead of minute-aligned windows. "
            "`standard` tier tenants receive `2400 rpm` sustained (`40 rps`) with a burst of `120` requests. "
            "`enterprise` tier tenants receive `12000 rpm` sustained (`200 rps`) with a burst of `600` requests. "
            "`sandbox` tier API keys are capped at `120 rpm` (`2 rps`) with a burst of `10` requests.\n\n"
            "HTTP `429` responses emit `Retry-After-Ms` (millisecond precision backoff) and `Helios-RateLimit-Policy` "
            "(e.g., `2400;w=60;burst=120`), superseding legacy epoch reset headers on cloud tiers. Distributed bucket "
            "state synchronizes via regional Envoy rate-limit shards every 50 ms so burst tokens refill smoothly without "
            "minute-boundary thundering herds.\n\n"
            "Scoped Coexistence Note: Frankfurt and Munich air-gapped on-prem appliances are excluded from Rate Limiting v2 "
            "and governed separately by Addendum RL-EU-2025, keeping their existing appliance policing. Cloud gateways "
            "enforce `token-bucket` refill rates monotonically per tenant workspace and attach `Retry-After-Ms` on every "
            "`429` response so adaptive clients recover immediately once bucket tokens replenish. Bucket telemetry exports "
            "p99 queue wait and burst exhaustion counters across `standard` (`2400 rpm`, burst `120`), `enterprise` "
            "(`12000 rpm`, burst `600`), and `sandbox` (`120 rpm`, burst `10`) partitions without cross-tenant jitter."
        ),
    ),
    LivingDocSpec(
        doc_id="ratelimit_legacy_eu_addendum_2025",
        title="Rate-Limit Addendum: Scoped Coexistence for legacy_eu_onprem (2025)",
        subsystem="ratelimit",
        published_year=2025,
        role="scoped_exception",
        text=(
            "Operational Addendum RL-EU-2025: Scoped Exception for `legacy_eu_onprem` Tenants. "
            "Air-gapped `legacy_eu_onprem` appliances deployed in Frankfurt and Munich explicitly remain on the `v1` "
            "`fixed-window` rate limiter at `600 rpm` (`10 rps`) returning `X-RateLimit-Reset` (Unix epoch seconds) "
            "until `2027-01-01`.\n\n"
            "Legacy EU ingress proxies strip non-standard millisecond custom headers (`Retry-After-Ms` is not "
            "supported on these appliances) and require deterministic 60-second `fixed-window` policing across local "
            "Redis nodes. Tenants in `legacy_eu_onprem` must NOT be migrated to cloud burst quotas before the "
            "`2027-01-01` hardware appliance sunset.\n\n"
            "Change-control gatekeepers verify that regional configuration pushes targeting `legacy_eu_onprem` preserve "
            "`fixed-window` `600 rpm` counters and `X-RateLimit-Reset` headers across all Frankfurt and Munich edges. "
            "Hardware load balancers in those isolated racks cannot parse sub-second backoff fields, so any deployment "
            "attempting to enable cloud burst quotas on `legacy_eu_onprem` fails automated pre-flight validation. "
            "Operations teams run weekly compliance audits on `legacy_eu_onprem` gateways confirming `fixed-window` "
            "`600 rpm` enforcement and `X-RateLimit-Reset` header emission remain intact through the `2027-01-01` "
            "decommission milestone, while prohibiting automated migration scripts from altering on-prem rate limits. "
            "Gateways log `X-RateLimit-Reset` compliance events for every `600 rpm` `fixed-window` tenant."
        ),
    ),
    # ------------------------------------------------------------------
    # Subsystem 3: Webhooks & Signing (v1 -> v2)
    # ------------------------------------------------------------------
    LivingDocSpec(
        doc_id="webhooks_v1_2023",
        title="Helios Webhooks Delivery and Signature Verification v1 (2023)",
        subsystem="webhooks",
        published_year=2023,
        role="deprecated",
        text=(
            "Helios Webhooks Delivery and Signature Verification Guide v1. "
            "Helios dispatches asynchronous event notifications (billing events, object creation, token alerts, and "
            "workspace audit triggers) to customer HTTPS endpoints using signed HTTP POST JSON payloads. Each Webhook "
            "v1 delivery computes an `HMAC-SHA1` hexadecimal digest over the raw JSON request body concatenated with "
            "the delivery timestamp and transmits the signature inside the `X-Helios-Sig-v1` HTTP header. Customer "
            "webhook receivers validate `X-Helios-Sig-v1` using constant-time byte comparison against their provisioned "
            "webhook signing secret.\n\n"
            "Replay Protection Window, Delivery Timeout, and Linear Retries in Webhooks v1: "
            "To accommodate slow NTP synchronization on older customer servers, Webhooks v1 enforces a permissive "
            "`300 s` (5 minute) timestamp replay tolerance window before rejecting stale webhook deliveries. Outbound "
            "dispatcher workers open HTTPS connections with a `10 s` delivery timeout. If the customer endpoint fails "
            "to return HTTP 2xx within `10 s`, the dispatcher schedules `3 linear retries` spaced evenly at 60-second "
            "intervals (`60 s`, `120 s`, `180 s`) before marking the event permanently failed.\n\n"
            "Payload Encoding, Signing Verification Examples, and Diagnostic Logging in v1: "
            "Webhook v1 dispatchers log full failed JSON bodies in temporary retry buffers for 48 hours to assist "
            "manual customer debugging via the web dashboard. When rotating webhook signing secrets in v1, both the "
            "previous and newly generated `HMAC-SHA1` keys remain valid for a 24-hour overlap window inside "
            "`X-Helios-Sig-v1`. Developers implementing webhook handlers should parse `X-Helios-Sig-v1`, verify the "
            "`HMAC-SHA1` digest, enforce the `300 s` replay window, acknowledge payloads within `10 s`, and queue "
            "heavy downstream processing asynchronously so worker threads never time out across the `3 linear retries`.\n\n"
            "Webhook v1 Failure Alerting, Endpoint Health Scoring, and Secret Rotation Runbook: "
            "Endpoints exhausting `3 linear retries` with `10 s` timeouts trigger a Slack and email notification after "
            "three consecutive failed deliveries, pausing outbound `X-Helios-Sig-v1` signing until the tenant tests "
            "their `HMAC-SHA1` verification handler manually. Customer receivers behind TLS-terminating proxies must "
            "compute `HMAC-SHA1` over the unparsed UTF-8 HTTP body bytes rather than re-serialized JSON keys, compare "
            "the header timestamp against UTC epoch within `300 s`, and avoid long synchronous database migrations "
            "inside webhook handler threads so HTTP 200 replies complete well before the `10 s` dispatcher cutoff.\n\n"
            "Appendix: Webhook v1 Signature Header Grammar and Retry Queue States: "
            "Each outbound POST carries `X-Helios-Sig-v1: t=<epoch>,sha1=<hex>` alongside `User-Agent: Helios-Hook/1.0`. "
            "Worker queues maintain three linear states (`pending_retry_1`, `pending_retry_2`, `pending_retry_3`) spaced "
            "60 seconds apart, dropping events silently after the third `10 s` timeout without dead-letter persistence. "
            "Administrators troubleshooting `X-Helios-Sig-v1` mismatches inspect raw timestamp concatenation logs and "
            "verify `HMAC-SHA1` secrets against the 24-hour overlap table inside the webhook v1 management portal. "
            "Load tests on Webhook v1 workers measure outbound socket saturation under `10 s` delivery timeouts and "
            "track queue depth across the `3 linear retries` (`60 s`, `120 s`, `180 s`). Any endpoint failing "
            "signature verification of `X-Helios-Sig-v1` or exceeding the `300 s` replay window logs HTTP `400` or "
            "`403` diagnostics before the dispatcher advances the linear retry counter. Legacy customer receivers built "
            "against v1 specs must maintain `HMAC-SHA1` verification keys and `300 s` replay caches across all "
            "`X-Helios-Sig-v1` webhooks until `10 s` timeout queues drain. Webhook v1 runbooks also document "
            "`3 linear retries` failure counters, `HMAC-SHA1` hex encoding, and `300 s` clock-drift alerts."
        ),
    ),
    LivingDocSpec(
        doc_id="webhooks_v2_2026",
        title="Helios Webhooks v2: HMAC-SHA256, Tight Replay Window & HIPAA mTLS (2026)",
        subsystem="webhooks",
        published_year=2026,
        role="active",
        text=(
            "Webhooks v2 Specification (Effective 2026-01-15; supersedes v1). "
            "All webhook deliveries now compute `HMAC-SHA256` (base64url encoded, prefixed `v2=`) over "
            "`<timestamp>.<raw_body>` transmitted in the `X-Helios-Signature-v2` header. Receivers must enforce a strict "
            "`120 s` replay window. Outbound delivery uses a `4 s` timeout and performs `7` exponential-backoff-with-jitter "
            "retries (`5 s` base up to `1800 s`) before routing undelivered events to the dead-letter queue (`DLQ`).\n\n"
            "Scoped `hipaa_vault` Webhook Security: `hipaa_vault` webhook endpoints additionally require mutual TLS "
            "(`mTLS` client certificate pinned to `Helios-Webhook-CA-2026`) and strictly prohibit storing payload "
            "bodies in `DLQ` diagnostic logs (metadata-only `DLQ` retention storing event ID, timestamp, and HTTP status "
            "code only). Webhook workers verify pinned `Helios-Webhook-CA-2026` trust chains before TLS handshake "
            "completion and reject self-signed receiver certificates. Dual-key secret overlap allows zero-downtime "
            "`X-Helios-Signature-v2` rotation while keeping the `4 s` timeout and `120 s` replay floor unchanged. "
            "Operators inspect `DLQ` partitions via webhook audit APIs: standard tenants retain failure snapshots for 72 h, "
            "whereas `hipaa_vault` tenants keep strictly metadata-only `DLQ` records alongside pinned `mTLS` verification. "
            "All webhook transport connections negotiate `TLS 1.3` with ephemeral key exchange and protect signing "
            "secrets inside KMS envelope-encrypted vaults. Automated key-exchange rotation and DEK envelope wrapping "
            "ensure webhook signing keys stay isolated from `sandbox` test endpoints during transport upgrades."
        ),
    ),
    # ------------------------------------------------------------------
    # Subsystem 4: Billing, Quotas & Data Retention
    # ------------------------------------------------------------------
    LivingDocSpec(
        doc_id="billing_v1_2024",
        title="Helios Billing, Metering, and Egress Quota Policy v1 (2024)",
        subsystem="billing",
        published_year=2024,
        role="deprecated",
        text=(
            "Helios Cloud Billing, Usage Metering, and Egress Quota Policy v1. "
            "Platform usage accounting in Billing v1 operates through a nightly batch aggregation pipeline executed at "
            "`00:00 UTC`. Edge gateways flush hourly access logs into an internal `S3-CSV` staging bucket, where the "
            "billing ledger job sums API calls, compute seconds, and outbound data transfer bytes into daily invoice "
            "snapshots. Because metering settles once daily at `00:00 UTC` via `S3-CSV` batch files, real-time quota "
            "dashboards lag actual workspace consumption by up to 24 hours.\n\n"
            "Included Monthly Egress Quotas and Soft Overage Grace Buffer in Billing v1: "
            "All paid workspaces under Billing v1 include `100 GB` of monthly outbound egress bandwidth per workspace "
            "before metered overage charges apply. To prevent sudden outages during unexpected traffic surges, Billing v1 "
            "provides a `15%` soft overage grace buffer above the workspace quota limit before administrative throttling "
            "activates. When a workspace enters the `15%` soft grace buffer, billing alerts are emailed to workspace "
            "owners at the next `00:00 UTC` `S3-CSV` settlement run.\n\n"
            "Invoice Reconciliation, Overage Notifications, and Legacy Quota Enforcement: "
            "Workspaces exceeding both `100 GB` included egress and the `15%` soft overage grace buffer transition to "
            "manual account review prior to suspension rather than automatic hard-blocking at the edge. Finance teams "
            "reconcile monthly statements directly from the `00:00 UTC` `S3-CSV` ledger exports, verifying that any "
            "traffic within the `15%` grace buffer is billed at standard per-gigabyte overage tiers. This batch "
            "`S3-CSV` workflow governs all v1 billing metrics, monthly egress allowances, and overage alerts.\n\n"
            "Batch CSV Schema, Accounting Audit Trail, and Overage Runbook in Billing v1: "
            "Each `S3-CSV` export row records `workspace_id`, `egress_gb`, `grace_buffer_pct`, and `settlement_utc` "
            "aligned strictly to `00:00 UTC` daily rollups for finance exports. Customer billing admins query historical "
            "monthly CSV aggregates to forecast when outbound object downloads might cross the `100 GB` threshold and "
            "consume the `15%` soft grace allocation prior to manual invoice review.\n\n"
            "Legacy Egress Metering Exclusions and Cron Failure Recovery: "
            "If the `00:00 UTC` `S3-CSV` aggregation job misses its cron SLA, billing exports queue for catch-up at "
            "`06:00 UTC` without blocking workspace egress, preserving the `100 GB` base allowance and `15%` soft "
            "overage buffer until finance operators validate the CSV manifest. Monthly invoice PDFs break down base "
            "`100 GB` workspace allowances, `15%` soft-grace warnings, and per-gigabyte overage charges computed from "
            "the `00:00 UTC` `S3-CSV` billing ledger. Finance reconciliation scripts validate SHA-256 checksums on each "
            "daily `S3-CSV` file, confirm that `15%` soft overage grace notifications fired for workspaces exceeding "
            "`100 GB`, and archive historical daily usage tables for 36 months. Any dispute on metered egress bytes "
            "references the immutable `00:00 UTC` `S3-CSV` ledger snapshot. Legacy invoice reconcilers audit `100 GB` "
            "egress allowances and `15%` soft overage grace records monthly using `S3-CSV` manifests. Nightly "
            "`00:00 UTC` cron jobs validate `100 GB` workspace quotas, `15%` soft grace thresholds, and `S3-CSV` partitions, "
            "flagging accounts exceeding `15%` soft overage buffers for manual billing review during daily batch reconciliation."
        ),
    ),
    LivingDocSpec(
        doc_id="billing_v2_2026",
        title="Billing v2: Streaming Kafka Metering & Tiered Quota Enforcement (2026)",
        subsystem="billing",
        published_year=2026,
        role="active",
        text=(
            "Billing & Quotas v2 Specification (Supersedes Billing v1). "
            "Usage metering now streams through an `Apache Kafka` real-time ledger emitting usage events every `60 s`. "
            "`standard` tier workspaces include `250 GB` monthly egress and enforce a strict `0%` hard-stop (immediate "
            "HTTP `402 QuotaExceeded` with no grace buffer upon exhaustion).\n\n"
            "`enterprise` tier workspaces include `5 TB` monthly egress with a `10%` burst overage allowance and a `24 h` "
            "auto-remediation window before soft throttling engages. Quota state is pushed to edge proxies via sub-minute "
            "Kafka consumer snapshots so `standard` and `enterprise` billing dashboards reflect live egress within `60 s`. "
            "When an `enterprise` workspace triggers its `10%` burst window, webhook alerts fire immediately so admins "
            "can upgrade capacity within the `24 h` remediation period. Automated ledger reconciliation compares `Apache Kafka` "
            "60 s stream offsets against object storage egress counters every hour, guaranteeing zero-grace `402` enforcement "
            "on `standard` (`250 GB`) and deterministic `10%` burst tracking on `enterprise` (`5 TB`). Billing ledger "
            "exports store immutable object storage snapshots encrypted at rest with automatic DEK rotation and "
            "content-addressed ETag manifest digests under strict transport TLS. Key-exchange rotation and DEK "
            "envelope wrapping protect monthly `standard` and `enterprise` billing exports, while `sandbox` test runs "
            "emit synthetic billing counters without incurring production egress charges."
        ),
    ),
    LivingDocSpec(
        doc_id="retention_adr_2025",
        title="ADR-017: Tiered Audit Log Retention & HIPAA WORM Compliance (2025)",
        subsystem="billing",
        published_year=2025,
        role="adr",
        text=(
            "ADR-017 Data Retention and Audit Log Lifecycle Policy. "
            "Audit log retention and cold storage lifecycle are strictly partitioned by workspace tier to balance "
            "compliance mandates with regional storage costs: `standard` workspaces retain audit logs for `90 days` in "
            "hot searchable storage and `365 days` in cold archive before automatic purge. `enterprise` workspaces retain "
            "logs for `365 days` hot and `3 years` in cold archive. `sandbox` workspaces operate on an `ephemeral 7 days` "
            "retention policy with zero cold archive.\n\n"
            "Scoped `hipaa_vault` Retention Mandate and Deletion Lock: "
            "`hipaa_vault` workspaces enforce `7 years` (`2555 days`) of immutable `WORM` (Object Lock Compliance Mode) "
            "audit retention. Customer-initiated deletion, bucket purge, or lifecycle shortening requests are "
            "unconditionally blocked at the storage control plane until the `7-year` legal retention window expires.\n\n"
            "Cryptographic Protection, Bucket Locking, and Integrity Verification of Audit Archives: "
            "All hot and cold audit log segments reuse the core data-at-rest AEAD encryption layer with regional KMS "
            "envelope key wrapping and content-addressed manifest checksums inside pinned regional "
            "buckets. Automated lifecycle sweepers run hourly across `standard` (`90 days` hot / `365 days` cold) and "
            "`sandbox` (`7 days`) partitions while skipping `hipaa_vault` WORM Object Lock Compliance Mode partitions. "
            "Compliance auditors verify daily that no `hipaa_vault` object lock can be overridden by tenant admins, "
            "preserving full `2555 days` (`7 years`) forensic provenance. Lifecycle manifests distinguish `90 days` "
            "`standard` hot retention, `365 days` `enterprise` hot retention, `ephemeral 7 days` `sandbox` buffers, "
            "and locked `hipaa_vault` `WORM` Compliance Mode vaults during quarterly SOC2 audits. Storage lifecycle "
            "controllers enforce bucket retention locks strictly at object creation time so `hipaa_vault` `7 years` "
            "(`2555 days`) immutable `WORM` objects cannot be shortened even by root workspace credentials."
        ),
    ),
    # ------------------------------------------------------------------
    # Subsystem 5: SDKs, Operational ADRs, Postmortem & Evergreen Specs
    # ------------------------------------------------------------------
    LivingDocSpec(
        doc_id="sdk_v1_2023",
        title="Helios Python SDK v1 Reference and Client Guide (2023)",
        subsystem="sdk",
        published_year=2023,
        role="deprecated",
        text=(
            "Helios Python SDK v1 Reference Manual (`helios-sdk==1.x`). "
            "The original Python SDK targets `Python 3.8` and newer runtimes using the synchronous `requests` HTTP "
            "library. Applications instantiate the blocking `HeliosClient` class via the `HeliosClient.init_sync()` "
            "factory method, passing an API token and optional base URL. Every network call made by `HeliosClient` "
            "applies a single unified `45 s` global request timeout covering both TCP handshake, TLS negotiation, and "
            "response payload reading.\n\n"
            "Pagination, Error Handling, and Synchronous Transport in SDK v1: "
            "Because `HeliosClient` runs strictly synchronously over HTTP/1.1 connection pools, high-concurrency "
            "workloads must manage external thread pools manually. Paginated list calls return raw cursor dictionaries "
            "requiring manual `next_page_token` iteration loops. Failed network requests raise `HeliosTransportError` "
            "immediately after the `45 s` timeout without built-in adaptive jitter, backoff header parsing, or "
            "automatic idempotency header injection.\n\n"
            "Environment Configuration and Legacy `Python 3.8` Support in SDK v1: "
            "Teams running legacy `Python 3.8` microservices or CLI scripts rely on `HeliosClient.init_sync()` with "
            "environment variables `HELIOS_API_TOKEN` and `HELIOS_TIMEOUT=45`. Connection pooling defaults to 10 "
            "keep-alive sockets per host inside `requests.Session`, making `HeliosClient` straightforward for single-"
            "threaded batch exporters that do not require HTTP/2 multiplexing or async event loops. Custom retry "
            "wrappers in `HeliosClient` must explicitly catch `HeliosTransportError` and handle `45 s` socket timeouts "
            "across `requests` adapter pools.\n\n"
            "Diagnostics, Proxy Variables, and `HeliosClient` Lifecycle Hooks in SDK v1: "
            "Debug logging in `helios-sdk==1.x` logs raw `requests` HTTP/1.1 headers (excluding secrets), tracks "
            "cumulative `45 s` timeout events, and provides `HeliosClient.close()` for explicit teardown in `Python 3.8` "
            "cron jobs and legacy ingestion scripts.\n\n"
            "Thread-Safety Caveats and `HeliosClient.init_sync()` Session Reuse: "
            "Because `requests.Session` cookie jars and adapter pools in `HeliosClient` are not strictly lock-free under "
            "heavy multithreading, SDK v1 recommends instantiating one `HeliosClient.init_sync()` per worker thread "
            "with the global `45 s` timeout and `next_page_token` pagination helpers. Enterprise legacy ETL pipelines "
            "built on `Python 3.8` still log `HeliosClient.init_sync()` transport timings and manual cursor state "
            "before emitting synchronous batch summaries. Upgrading `Python 3.8` containers requires auditing every "
            "`HeliosClient` call site for hardcoded `45 s` timeouts, manual `next_page_token` loops, and blocking "
            "`requests` connection adapters that lack HTTP/2 multiplexing or automatic idempotency keys. Legacy "
            "`HeliosClient.init_sync()` jobs on `Python 3.8` must log `45 s` timeout retries and cursor tokens explicitly. "
            "Legacy `HeliosClient` deployments keep `requests.Session` pools pinned to `45 s` timeouts and `next_page_token` iterators."
        ),
    ),
    LivingDocSpec(
        doc_id="sdk_v2_2025",
        title="Helios Python SDK v2 Asynchronous Client Guide (2025)",
        subsystem="sdk",
        published_year=2025,
        role="deprecated",
        text=(
            "Helios Python SDK v2 Asynchronous Client Manual (`helios-sdk==2.x`). "
            "SDK v2 targets `Python 3.9` and introduces the `AsyncHelios` client built on top of `aiohttp` for "
            "non-blocking asyncio applications. Developers configure `AsyncHelios` with a `30 s` total request timeout "
            "and a fixed `retry_count=2` policy for transient 5xx and `429` responses. When tracing distributed calls, "
            "SDK v2 expects callers to pass a manual `X-Request-Id` header on mutating endpoints.\n\n"
            "Timeout Behavior, Fixed Backoff, and Retry Limitations in SDK v2: "
            "Although `AsyncHelios` improves concurrency over `aiohttp` connection pools, its `retry_count=2` loop "
            "sleeps for a fixed 2-second interval regardless of server backoff hints and aborts once the `30 s` total "
            "timeout budget is exhausted. Because `AsyncHelios` relies on manual `X-Request-Id` strings rather than "
            "server-enforced deduplication keys, callers must implement custom idempotency recovery logic whenever "
            "timeouts occur mid-flight after partial writes.\n\n"
            "Migration Checklist and Connection Tuning for `Python 3.9` Asyncio Services: "
            "Existing `AsyncHelios` consumers should wrap calls in `async with AsyncHelios(...)` context managers and "
            "cap per-host `aiohttp` connector limits to 64 sockets while monitoring `30 s` timeout exceptions and "
            "`retry_count=2` exhaustion rates across asynchronous microservices. Helper middleware in SDK v2 attaches "
            "`X-Request-Id` UUID4 strings for distributed tracing spans but does not guarantee mutation deduplication "
            "when `aiohttp` retries hit upstream timeouts under heavy `Python 3.9` worker concurrency.\n\n"
            "Known `AsyncHelios` Backoff Pitfalls Under Burst Traffic: "
            "Because `AsyncHelios` uses a static 2-second sleep across `retry_count=2` within its `30 s` total budget, "
            "concurrent tasks woken simultaneously after HTTP 429 errors tend to synchronize retry storms rather than "
            "backing off exponentially or inspecting server-provided backoff headers. High-throughput `AsyncHelios` "
            "services encountering `30 s` timeouts must deduplicate downstream writes manually using the caller-supplied "
            "`X-Request-Id` header and tune `aiohttp` connection keepalive windows. Production runbooks warn that "
            "`AsyncHelios` on `Python 3.9` ignores server backoff headers during `retry_count=2` bursts and can "
            "exhaust `30 s` timeouts under elevated upstream latency. Teams migrating `AsyncHelios` on `Python 3.9` "
            "must replace `retry_count=2` loops and manual `X-Request-Id` headers across all worker deployments. "
            "Monitoring alerts track `AsyncHelios` `30 s` timeout exhaustions on `Python 3.9` until `retry_count=2` services retire."
        ),
    ),
    LivingDocSpec(
        doc_id="sdk_v3_2026",
        title="Helios Python SDK v3 Migration: HeliosRuntime (2026)",
        subsystem="sdk",
        published_year=2026,
        role="active",
        text=(
            "Helios SDK v3 Migration Guide (`helios-sdk==3.0`, Effective 2026-01-20; supersedes v1 and v2). "
            "SDK v3 requires `Python >=3.11` and replaces earlier clients with the unified `HeliosRuntime` class "
            "(sync and async contexts via `.open()`) built on `httpx` HTTP/2 transport.\n\n"
            "Default split timeouts are `12 s` connect and `60 s` read. `HeliosRuntime` executes `5` adaptive retries "
            "that parse `Retry-After-Ms` exactly and automatically injects `Helios-Idempotency-Key` (UUIDv7) on all "
            "non-GET mutating requests. Typed async iterators handle cursor pagination automatically without manual "
            "token loops. Connection multiplexing over HTTP/2 reduces socket churn across high-throughput workers, "
            "and structured retry hooks emit telemetry for connect vs read timeouts and `Retry-After-Ms` sleeps. "
            "Calling `HeliosRuntime.open()` validates `Python >=3.11`, initializes the `httpx` HTTP/2 transport pool "
            "with `12 s` connect and `60 s` read deadlines, and enables automatic `Helios-Idempotency-Key` UUIDv7 "
            "generation across all `5` adaptive retry attempts. Built-in storage helpers wrap multipart object upload "
            "parts, ETag manifest verification, and TLS transport cipher negotiation automatically. "
            "In addition, `HeliosRuntime` integrates key-exchange rotation checks, DEK envelope health probes, and "
            "explicit `sandbox` JWT bearer token overrides for local CI smoke tests. Developers upgrading from `v1` or `v2` "
            "clients replace blocking or fixed-retry loops with `HeliosRuntime.open()` context blocks."
        ),
    ),
    LivingDocSpec(
        doc_id="storage_evergreen_2023",
        title="Helios Object Storage Core Protocol Specification (Evergreen 2023)",
        subsystem="evergreen",
        published_year=2023,
        role="evergreen",
        text=(
            "Helios Object Storage Core Protocol Specification (Evergreen Core Standard v1.0, Published 2023, Unchanged). "
            "This foundational specification governs all object storage buckets across `us-east-1` and `eu-central-2`. "
            "Single-request `PUT Object` uploads are strictly capped at `64 MiB`. Any object exceeding `64 MiB` MUST "
            "use the multipart upload protocol (`InitiateMultipartUpload` / `UploadPart` / `CompleteMultipartUpload`). "
            "Each multipart part must be at least `16 MiB` in size (only the final trailing part is exempt from the "
            "`16 MiB` floor), with a maximum of `10,000` parts per upload and a maximum assembled object size of `5 TiB`. "
            "Storage ingress nodes enforce these upload size bounds deterministically before allocating shard extents, "
            "rejecting unchunked single-PUT payloads larger than `64 MiB` with HTTP 413 EntityTooLarge. Multipart "
            "upload sessions support concurrent out-of-order part transfers across up to `10,000` numbered segments, "
            "ensuring high-throughput ingestion of multi-terabyte backups up to the `5 TiB` ceiling without requiring "
            "contiguous single-stream buffers.\n\n"
            "Content-Addressed Integrity Manifest (`ETag`) and Immutable Snapshots: "
            "Unlike legacy cloud object stores that rely on MD5, Helios Object Storage computes every object and "
            "multipart `ETag` using a `BLAKE3-256` merkle-tree manifest hash over part digests. Immutable bucket "
            "snapshots and deduplicated archive blocks partition byte streams at `4 KiB` content-defined chunking "
            "boundaries. Read-after-write consistency applies immediately once `CompleteMultipartUpload` validates the "
            "`BLAKE3-256` root digest across uploaded parts. Storage gateways stream `4 KiB` snapshot chunks directly "
            "into encrypted regional shards without altering multipart framing semantics, ensuring deterministic "
            "verification for multi-gigabyte backups and analytical datasets. Aborted multipart sessions expire "
            "uncommitted parts after 7 days while committed `BLAKE3-256` manifests remain immutable across storage tiers. "
            "Storage node compaction verifies every part boundary and `4 KiB` snapshot leaf hash asynchronously, "
            "ensuring zero silent bit-rot across multi-terabyte archives."
        ),
    ),
    LivingDocSpec(
        doc_id="crypto_evergreen_2023",
        title="Helios Core Cryptography and Key Wrapping Specification (Evergreen 2023)",
        subsystem="evergreen",
        published_year=2023,
        role="evergreen",
        text=(
            "Helios Core Cryptography and Envelope Key Wrapping Specification (Evergreen Core Standard v1.0, 2023, Unchanged). "
            "All persistent tenant payloads, object storage blocks, and audit buckets are encrypted at rest using the "
            "`XChaCha20-Poly1305` authenticated encryption (AEAD) cipher with `256-bit` Data Encryption Keys (`DEKs`). "
            "Every DEK is unique per storage segment and protected by KMS envelope key wrapping inside regional HSMs. "
            "Because `XChaCha20-Poly1305` uses 192-bit extended random nonces, random nonce collisions remain negligible "
            "across distributed storage writers. Storage engines seal every encrypted block with a 16-byte Poly1305 "
            "authentication tag and bind tenant ID and segment offset as associated data (AAD) so ciphertext tampering "
            "or cross-tenant block swapping fails decryption immediately. Hardware attestation reports confirm `256-bit` "
            "DEK isolation inside regional HSM enclaves before any storage node joins active write pools.\n\n"
            "Hybrid Post-Quantum Envelope Key Wrapping, Transport Security, and Key Rotation: "
            "Root-to-KEK and KEK-to-DEK envelope wrapping combines `HKDF-SHA512` key derivation with `ML-KEM-768` "
            "hybrid post-quantum key encapsulation inside regional KMS hardware security modules. All external and "
            "inter-service transport connections enforce `TLS 1.3` with `X25519` key exchange and `AES-256-GCM` or "
            "`ChaCha20-Poly1305` cipher suites; `TLS 1.2` is not permitted and older protocols are disabled. Automatic DEK "
            "rotation executes every `90 days` or after `2^32` encryptions per key, whichever occurs first. "
            "When DEKs rotate, regional KMS HSMs re-wrap new segment keys via `HKDF-SHA512` + `ML-KEM-768` without "
            "requiring full object re-encryption, preserving strict `TLS 1.3` (`X25519`) forward secrecy across control "
            "and data planes. Edge proxies reject non-`TLS 1.3` handshakes at the TCP listener and disallow RSA key "
            "transport, verifying `90 days` / `2^32` rotation compliance continuously."
        ),
    ),
    LivingDocSpec(
        doc_id="incident_postmortem_2025_q4",
        title="Postmortem INC-2025-1104: Q4 2025 eu-central-2 Cascading Retry Storm",
        subsystem="operations",
        published_year=2025,
        role="postmortem",
        text=(
            "Incident Postmortem INC-2025-1104 (Q4 2025, `eu-central-2` Region). "
            "On 2025-11-04, an envelope-key cache miss in the `eu-central-2` KMS cluster elevated `ML-KEM-768` unwrap "
            "latency for object storage buckets, DEK lookups, and audit logs. As API responses "
            "slowed, legacy `sdk_v2` clients configured with fixed non-adaptive retries "
            "blindly retried `HTTP 429` throttling responses without reading `Retry-After-Ms`, amplifying ingress "
            "traffic 6x and exhausting webhook worker pools across the zone.\n\n"
            "Mandatory Operational Remediations Enforced Across Platform: "
            "1. All clients must migrate to SDK v3 `HeliosRuntime`, which honors `Retry-After-Ms` backoff headers and "
            "auto-injects `Helios-Idempotency-Key` (`UUIDv7`) on all mutating calls during regional failover. "
            "2. Production webhook dispatchers must enforce the `4 s` delivery timeout (`webhooks_v2`) and route "
            "exhausted events to the `DLQ` rather than blocking worker threads. "
            "3. `legacy_eu_onprem` edge gateways remain isolated from `eu-central-2` cloud bursts using local "
            "fixed-window appliance policing.\n\n"
            "Follow-Up Verification, Transport Session Resumption, and KMS Warm-Standby Guardrails: "
            "KMS HSM pods now pre-warm envelope-key wrapping session caches across replicas, and chaos drills "
            "verify `HeliosRuntime` backoff compliance under simulated transport handshake latency spikes "
            "and object storage multipart manifest commits. Regional SRE dashboards track `DLQ` depth, KMS unwrap "
            "p99 latency, and `Helios-Idempotency-Key` replay ratios continuously across `eu-central-2` gateways. "
            "Post-incident runbooks mandate SDK v3 `HeliosRuntime` and `4 s` webhook timeouts across all production pods. "
            "Chaos testing confirms that `HeliosRuntime` `Retry-After-Ms` throttling plus `Helios-Idempotency-Key` "
            "prevents retry amplification even when `ML-KEM-768` KMS unwrap latency spikes inside `eu-central-2`."
        ),
    ),
    LivingDocSpec(
        doc_id="adr_014_idempotency_2024",
        title="ADR-014: Mutating Request Idempotency and Conflict Semantics (2024)",
        subsystem="operations",
        published_year=2024,
        role="adr",
        text=(
            "ADR-014 Mutating Request Idempotency Contract (Active since 2024). "
            "All non-idempotent POST, PATCH, and DELETE mutations across Helios billing, object storage multipart "
            "completion, and webhook management APIs support safe retries via the `Helios-Idempotency-Key` HTTP header "
            "(`UUIDv7` recommended, max `128` ASCII characters). The control plane maintains a distributed deduplication "
            "ledger keyed by `(tenant_id, http_method, path, idempotency_key)` for a strict `24 h` (`86400 s`) "
            "retention window.\n\n"
            "Payload Integrity Verification and 409 Conflict Semantics: "
            "When a client retries a request with an identical `Helios-Idempotency-Key` within `24 h`, the gateway "
            "compares the SHA-256 hash of the canonicalized request body against the stored invocation record. If the "
            "payload hash matches, the cached HTTP status and body are replayed safely without re-executing side "
            "effects. If the payload hash differs, the server MUST reject the request with HTTP `409 Conflict` "
            "(`IdempotencyKeyMismatch`) and never execute or replay the prior mutation.\n\n"
            "Interaction with In-Flight Locks, Regional Failover, and Concurrent Retries: "
            "If an identical `Helios-Idempotency-Key` arrives while the first request is still executing, the gateway "
            "returns `409 Conflict` (`IdempotencyKeyInFlight`) or waits up to 2 seconds before surfacing the conflict. "
            "Ledger entries replicate synchronously inside each home region for the full `24 h` deduplication window, "
            "ensuring multipart object storage completions and billing mutations remain atomic under retries. "
            "Clients violating the `128`-character `Helios-Idempotency-Key` ceiling receive HTTP `400 Bad Request`, while "
            "mismatched retry bodies within the `24 h` window consistently return HTTP `409 Conflict`. SDK v3 "
            "`HeliosRuntime` automates `UUIDv7` `Helios-Idempotency-Key` injection so callers never repeat unsafe writes "
            "while preserving strict `409 Conflict` (`IdempotencyKeyMismatch`) protection across the `24 h` TTL."
        ),
    ),
    LivingDocSpec(
        doc_id="adr_019_regional_routing_2026",
        title="ADR-019: Regional Control-Plane Routing & Cross-Border Failover Rules (2026)",
        subsystem="operations",
        published_year=2026,
        role="adr",
        text=(
            "ADR-019 Regional Control-Plane Routing and Failover Policy (Effective 2026). "
            "Helios operates primary control planes in `us-east-1` (Americas) and `eu-central-2` (EMEA). During a "
            "regional degradation, `standard` and `enterprise` workspaces automatically fail over across intra-continental "
            "zones (`eu-central-2` <-> `eu-west-1`) via Anycast BGP within `15 s`, preserving transport session "
            "resumption, cloud token-bucket quotas, multipart object storage bucket mirrors, and regional KMS "
            "envelope key wrapping endpoints.\n\n"
            "Strict Cross-Border Prohibition for `hipaa_vault` and `legacy_eu_onprem`: "
            "`hipaa_vault` and `legacy_eu_onprem` tenants MUST NEVER fail over across regional borders. Their object "
            "storage buckets, KMS encryption keys, immutable snapshot archives, and audit logs are pinned "
            "exclusively to their home zone; any cross-region routing or replication attempt is hard-blocked at the "
            "ingress proxy with HTTP `451` (`Unavailable For Legal Reasons`).\n\n"
            "Regional Health Checks, Evergreen Storage Mirrors, and Tenant Residency Tagging: "
            "Ingress Envoy proxies inspect the signed `residency_zone` claim before forwarding Anycast traffic so "
            "`hipaa_vault` and `legacy_eu_onprem` requests fail closed with `451` rather than spilling out of zone. "
            "Regional `15 s` failover drains preserve evergreen object storage contracts and DEK rotation schedules "
            "across active clusters. Automated chaos failover tests confirm `enterprise` traffic drains within `15 s` "
            "to `eu-west-1` while `hipaa_vault` and `legacy_eu_onprem` endpoints enforce HTTP `451` residency boundaries. "
            "All intra-continental failovers validate transport TLS key-exchange rotation, DEK envelope wrapping, and "
            "multipart ETag snapshot manifests before shifting regional traffic."
        ),
    ),
]


def build_living_kb_store(chunk_words: int = 180, overlap_words: int = 30) -> ColdStore:
    """Ingest all 19 Helios Cloud Platform docs into a ColdStore (~45-55 chunks)."""
    store = ColdStore()
    for doc in LIVING_KB_DOCS:
        store.ingest_text(
            doc_id=doc.doc_id,
            title=doc.title,
            text=doc.text,
            source=f"helios-docs://{doc.subsystem}/{doc.doc_id}",
            published_year=doc.published_year,
            chunk_words=chunk_words,
            overlap_words=overlap_words,
        )
    return store


def _doc_ptrs(store: ColdStore, doc_id: str) -> List[str]:
    doc = store.documents.get(doc_id)
    if doc is None or not doc.chunk_ids:
        raise KeyError(f"Missing document or chunks for doc_id={doc_id!r}")
    return list(doc.chunk_ids)


def build_curated_living_palace(store: ColdStore) -> MentalPalace:
    """Build a deterministic, ColdStore-grounded MentalPalace with explicit supersession & scoped coexistence.

    Important Epistemic Passage Gating invariant:
    Every chunk of every deprecated doc (`DEPRECATED_DOC_IDS`) is cited ONLY by SUPERSEDED
    claims, ensuring `_passage_epistemic_weights()` suppresses them cleanly while keeping
    active, scoped-exception, and evergreen chunks at full epistemic weight.
    """
    palace = MentalPalace(store)

    def add_superseded_pair(
        *,
        old_cause: str,
        old_rel: str,
        old_effect: str,
        old_polarity: int,
        old_mech: str,
        old_quant: str,
        old_doc: str,
        new_cause: str,
        new_rel: str,
        new_effect: str,
        new_polarity: int,
        new_mech: str,
        new_quant: str,
        new_doc: str,
        conditions: List[str],
        reason: str,
        domain: str,
    ) -> str:
        old_ptrs = _doc_ptrs(store, old_doc)
        new_ptrs = _doc_ptrs(store, new_doc)
        old_c, _ = palace.propose_claim(
            cause_name=old_cause,
            relation=old_rel,
            effect_name=old_effect,
            evidence_ptrs=old_ptrs,
            polarity=old_polarity,
            mechanism=old_mech,
            boundary_conditions=conditions,
            quantitative_note=old_quant,
            confidence=0.75,
            domain=domain,
        )
        new_c, _ = palace.propose_claim(
            cause_name=new_cause,
            relation=new_rel,
            effect_name=new_effect,
            evidence_ptrs=new_ptrs,
            polarity=new_polarity,
            mechanism=new_mech,
            boundary_conditions=conditions,
            quantitative_note=new_quant,
            confidence=0.96,
            domain=domain,
        )
        palace.supersede_claim(old_c.claim_id, new_c.claim_id, reason=reason)
        return new_c.claim_id

    # ------------------------------------------------------------------
    # 1. Authentication & OAuth supersession chain (v1 -> v2 -> v3)
    # ------------------------------------------------------------------
    auth_v1_ptrs = _doc_ptrs(store, "auth_v1_2023")
    auth_v2_ptrs = _doc_ptrs(store, "auth_v2_2025")
    auth_v3_ptrs = _doc_ptrs(store, "auth_v3_2026_migration")

    c_auth_v1, _ = palace.propose_claim(
        cause_name="Helios Auth v1 OAuth2",
        relation="requires",
        effect_name="Legacy Bearer Token Issuance",
        evidence_ptrs=auth_v1_ptrs,
        polarity=1,
        mechanism="Issued symmetric HS256 JWTs with X-Helios-Auth-Token header and client_secret_basic at /v1/oauth/token.",
        boundary_conditions=["production API authentication"],
        quantitative_note="HS256, 3600 s TTL",
        confidence=0.72,
        domain="auth",
    )
    c_auth_v2, _ = palace.propose_claim(
        cause_name="Helios Auth v2 OAuth2",
        relation="requires",
        effect_name="Asymmetric Bearer Token Issuance",
        evidence_ptrs=auth_v2_ptrs,
        polarity=1,
        mechanism="Issued RS256 bearer JWTs at /v2/oauth/token using Authorization Bearer and client_secret_post.",
        boundary_conditions=["production API authentication"],
        quantitative_note="RS256, 900 s TTL",
        confidence=0.80,
        domain="auth",
    )
    palace.supersede_claim(
        c_auth_v1.claim_id,
        c_auth_v2.claim_id,
        reason="Auth v2 replaced symmetric v1 tokens with asymmetric RS256.",
    )
    c_auth_v3, _ = palace.propose_claim(
        cause_name="Helios Auth v3 (/v3/auth/token)",
        relation="requires",
        effect_name="EdDSA DPoP Token Standard",
        evidence_ptrs=auth_v3_ptrs,
        polarity=1,
        mechanism="Production authentication mandates EdDSA (Ed25519 JWKS at /.well-known/helios-jwks.json) with Authorization: DPoP proof headers.",
        boundary_conditions=["production API authentication"],
        quantitative_note="EdDSA, Ed25519, 300 s (5 min) TTL, DPoP",
        confidence=0.98,
        domain="auth",
    )
    palace.supersede_claim(
        c_auth_v2.claim_id,
        c_auth_v3.claim_id,
        reason="Auth v3 (2026) superseded Auth v2 RS256 bearer tokens in production.",
    )

    palace.propose_claim(
        cause_name="Confidential Backend Services",
        relation="requires",
        effect_name="private_key_jwt RFC 7523 at /v3/auth/token",
        evidence_ptrs=auth_v3_ptrs,
        polarity=1,
        mechanism="Confidential clients authenticate at /v3/auth/token using ES256 or EdDSA private_key_jwt assertions instead of static secrets.",
        boundary_conditions=["production confidential backend services"],
        quantitative_note="RFC 7523 private_key_jwt",
        confidence=0.97,
        domain="auth",
    )
    palace.propose_claim(
        cause_name="Sandbox Tier Authentication",
        relation="permits",
        effect_name="ES256 Bearer Token without DPoP",
        evidence_ptrs=_doc_ptrs(store, "auth_sandbox_addendum_2024"),
        polarity=1,
        mechanism="Sandbox tier tenants are permitted to use ES256 bearer tokens without DPoP on isolated sandbox endpoints for CI smoke tests.",
        boundary_conditions=["sandbox tier only; rejected in production"],
        quantitative_note="ES256, 600 s TTL, without DPoP",
        confidence=0.96,
        domain="auth",
    )

    # ------------------------------------------------------------------
    # 2. API Rate Limiting (v1 superseded for cloud tiers; legacy_eu_onprem active)
    # ------------------------------------------------------------------
    add_superseded_pair(
        old_cause="Helios Rate Limiting v1",
        old_rel="enforces",
        old_effect="Fixed-Window Global Throttling",
        old_polarity=1,
        old_mech="Enforced 600 rpm fixed-window counters and X-RateLimit-Reset across all cloud tiers.",
        old_quant="600 rpm, fixed-window, X-RateLimit-Reset",
        old_doc="ratelimit_v1_2023",
        new_cause="Helios Rate Limiting v2",
        new_rel="enforces",
        new_effect="Distributed Token-Bucket Throttling",
        new_polarity=1,
        new_mech="Enforces token-bucket quotas with Retry-After-Ms and Helios-RateLimit-Policy headers on standard and enterprise tiers.",
        new_quant="standard: 2400 rpm (40 rps, burst 120); enterprise: 12000 rpm (200 rps, burst 600); Retry-After-Ms",
        new_doc="ratelimit_v2_2025",
        conditions=["standard and enterprise cloud tiers"],
        reason="Rate Limiting v2 (2025) superseded v1 fixed-window throttling on standard and enterprise tiers.",
        domain="ratelimit",
    )
    palace.propose_claim(
        cause_name="Sandbox Tier Rate Limiting v2",
        relation="enforces",
        effect_name="Token-Bucket Sandbox Cap",
        evidence_ptrs=_doc_ptrs(store, "ratelimit_v2_2025"),
        polarity=1,
        mechanism="Sandbox tier API keys use token-bucket limiting with Retry-After-Ms at 120 rpm and burst of 10.",
        boundary_conditions=["sandbox tier API keys"],
        quantitative_note="120 rpm (2 rps), burst of 10, token-bucket, Retry-After-Ms",
        confidence=0.96,
        domain="ratelimit",
    )
    palace.propose_claim(
        cause_name="Legacy EU On-Prem Appliance Policing",
        relation="retains",
        effect_name="Frankfurt Munich Fixed-Window 600 rpm Quota",
        evidence_ptrs=_doc_ptrs(store, "ratelimit_legacy_eu_addendum_2025"),
        polarity=1,
        mechanism="Air-gapped legacy_eu_onprem appliances explicitly remain on v1 fixed-window 600 rpm with X-RateLimit-Reset and prohibit Retry-After-Ms.",
        boundary_conditions=["legacy_eu_onprem tenants until 2027-01-01"],
        quantitative_note="600 rpm (10 rps), fixed-window, X-RateLimit-Reset, until 2027-01-01",
        confidence=0.98,
        domain="ratelimit",
    )

    # ------------------------------------------------------------------
    # 3. Webhooks & Signing (v1 -> v2 + hipaa_vault mTLS)
    # ------------------------------------------------------------------
    add_superseded_pair(
        old_cause="Helios Webhooks v1",
        old_rel="uses",
        old_effect="Legacy Webhook Signing & Linear Retries",
        old_polarity=1,
        old_mech="Used HMAC-SHA1 in X-Helios-Sig-v1 with 300 s replay window, 10 s timeout, and 3 linear retries.",
        old_quant="HMAC-SHA1, 300 s replay, 10 s timeout, 3 retries",
        old_doc="webhooks_v1_2023",
        new_cause="Helios Webhooks v2",
        new_rel="uses",
        new_effect="HMAC-SHA256 Signing & Exponential Jitter Retries",
        new_polarity=1,
        new_mech="Uses HMAC-SHA256 in X-Helios-Signature-v2 with strict 120 s replay window, 4 s timeout, 7 exponential-backoff retries, and DLQ.",
        new_quant="HMAC-SHA256, X-Helios-Signature-v2, 120 s replay, 4 s timeout, 7 retries",
        new_doc="webhooks_v2_2026",
        conditions=["production webhook delivery"],
        reason="Webhooks v2 (2026) superseded v1 HMAC-SHA1 and 10 s timeout.",
        domain="webhooks",
    )
    palace.propose_claim(
        cause_name="HIPAA Vault Webhook Endpoints",
        relation="requires",
        effect_name="mTLS Pinning and Metadata-Only DLQ",
        evidence_ptrs=_doc_ptrs(store, "webhooks_v2_2026"),
        polarity=1,
        mechanism="hipaa_vault endpoints require mTLS client cert pinned to Helios-Webhook-CA-2026 and prohibit payload bodies in DLQ logs.",
        boundary_conditions=["hipaa_vault webhook endpoints"],
        quantitative_note="mTLS Helios-Webhook-CA-2026, metadata-only DLQ",
        confidence=0.97,
        domain="webhooks",
    )

    # ------------------------------------------------------------------
    # 4. Billing, Quotas & Data Retention
    # ------------------------------------------------------------------
    add_superseded_pair(
        old_cause="Helios Billing v1",
        old_rel="meters",
        old_effect="Nightly Batch CSV Metering & Soft Grace",
        old_polarity=1,
        old_mech="Aggregated S3-CSV daily at 00:00 UTC with 100 GB egress and 15% soft overage grace buffer.",
        old_quant="S3-CSV, 00:00 UTC, 100 GB egress, 15% soft grace",
        old_doc="billing_v1_2024",
        new_cause="Helios Billing v2",
        new_rel="meters",
        new_effect="Streaming Kafka Metering & Hard Standard Stop",
        new_polarity=1,
        new_mech="Streams usage via Apache Kafka every 60 s; standard includes 250 GB egress with 0% hard-stop (HTTP 402 QuotaExceeded).",
        new_quant="Kafka 60 s, standard: 250 GB egress & 0% hard-stop (HTTP 402)",
        new_doc="billing_v2_2026",
        conditions=["standard tier billing and quotas"],
        reason="Billing v2 (2026) superseded nightly S3-CSV batch metering and 15% grace buffer.",
        domain="billing",
    )
    palace.propose_claim(
        cause_name="Enterprise Billing v2 Quotas",
        relation="provides",
        effect_name="5 TB Egress and 10% Overage Window",
        evidence_ptrs=_doc_ptrs(store, "billing_v2_2026"),
        polarity=1,
        mechanism="Enterprise workspaces receive 5 TB monthly egress, 10% burst overage allowance, and a 24 h auto-remediation window.",
        boundary_conditions=["enterprise tier billing and quotas"],
        quantitative_note="5 TB egress, 10% burst overage, 24 h auto-remediation",
        confidence=0.97,
        domain="billing",
    )
    retention_ptrs = _doc_ptrs(store, "retention_adr_2025")
    palace.propose_claim(
        cause_name="ADR-017 Standard and Enterprise Retention",
        relation="specifies",
        effect_name="Tiered Hot and Cold Audit Lifecycle",
        evidence_ptrs=retention_ptrs,
        polarity=1,
        mechanism="Standard retains 90 days hot / 365 days cold; enterprise retains 365 days hot / 3 years cold; sandbox is ephemeral 7 days.",
        boundary_conditions=["standard, enterprise, and sandbox tiers"],
        quantitative_note="standard 90d/365d; enterprise 365d/3yr; sandbox 7d",
        confidence=0.96,
        domain="billing",
    )
    palace.propose_claim(
        cause_name="ADR-017 HIPAA Vault Retention",
        relation="enforces",
        effect_name="7-Year Immutable WORM Compliance Mode",
        evidence_ptrs=retention_ptrs,
        polarity=1,
        mechanism="hipaa_vault enforces 7 years (2555 days) immutable WORM Object Lock Compliance Mode; early customer deletion is blocked.",
        boundary_conditions=["hipaa_vault workspaces"],
        quantitative_note="7 years (2555 days), WORM Object Lock Compliance Mode",
        confidence=0.98,
        domain="billing",
    )

    # ------------------------------------------------------------------
    # 5. SDKs (v1 -> v2 -> v3)
    # ------------------------------------------------------------------
    sdk_v1_ptrs = _doc_ptrs(store, "sdk_v1_2023")
    sdk_v2_ptrs = _doc_ptrs(store, "sdk_v2_2025")
    sdk_v3_ptrs = _doc_ptrs(store, "sdk_v3_2026")

    c_sdk_v1, _ = palace.propose_claim(
        cause_name="Helios SDK v1",
        relation="provides",
        effect_name="Synchronous HeliosClient (45 s timeout)",
        evidence_ptrs=sdk_v1_ptrs,
        polarity=1,
        mechanism="Synchronous HeliosClient.init_sync() over requests on Python 3.8+ with 45 s global timeout.",
        boundary_conditions=["Python SDK client"],
        quantitative_note="Python 3.8+, 45 s timeout",
        confidence=0.72,
        domain="sdk",
    )
    c_sdk_v2, _ = palace.propose_claim(
        cause_name="Helios SDK v2",
        relation="provides",
        effect_name="AsyncHelios Client (30 s timeout)",
        evidence_ptrs=sdk_v2_ptrs,
        polarity=1,
        mechanism="AsyncHelios over aiohttp on Python 3.9+ with 30 s total timeout, retry_count=2, and manual X-Request-Id.",
        boundary_conditions=["Python SDK client"],
        quantitative_note="Python 3.9+, 30 s timeout, retry_count=2",
        confidence=0.78,
        domain="sdk",
    )
    palace.supersede_claim(
        c_sdk_v1.claim_id,
        c_sdk_v2.claim_id,
        reason="SDK v2 replaced synchronous HeliosClient with AsyncHelios.",
    )
    c_sdk_v3, _ = palace.propose_claim(
        cause_name="Helios SDK v3 (HeliosRuntime)",
        relation="provides",
        effect_name="Unified httpx HTTP/2 Client with Split Timeouts",
        evidence_ptrs=sdk_v3_ptrs,
        polarity=1,
        mechanism="HeliosRuntime requires Python >=3.11 over httpx HTTP/2 with 12 s connect / 60 s read timeouts, 5 adaptive retries honoring Retry-After-Ms, and auto Helios-Idempotency-Key.",
        boundary_conditions=["Python SDK client"],
        quantitative_note="Python >=3.11, 12 s connect, 60 s read, 5 adaptive retries",
        confidence=0.98,
        domain="sdk",
    )
    palace.supersede_claim(
        c_sdk_v2.claim_id,
        c_sdk_v3.claim_id,
        reason="SDK v3 (2026) superseded AsyncHelios and fixed 30 s / retry_count=2 timeouts.",
    )

    # ------------------------------------------------------------------
    # 6. Evergreen 2023 Core Specs (Active, Never Superseded)
    # ------------------------------------------------------------------
    storage_ptrs = _doc_ptrs(store, "storage_evergreen_2023")
    palace.propose_claim(
        cause_name="Helios Object Storage Multipart Protocol",
        relation="requires",
        effect_name="64 MiB Threshold and 16 MiB Part Floor",
        evidence_ptrs=storage_ptrs,
        polarity=1,
        mechanism="Single PUT is capped at 64 MiB; objects above 64 MiB require multipart upload with 16 MiB min part size, up to 10,000 parts, and 5 TiB max object size.",
        boundary_conditions=["evergreen object storage across all regions"],
        quantitative_note="64 MiB threshold, 16 MiB min part, 10,000 parts, 5 TiB max",
        confidence=0.98,
        domain="evergreen",
    )
    palace.propose_claim(
        cause_name="Helios Object Storage Integrity",
        relation="computes",
        effect_name="BLAKE3-256 ETag and 4 KiB Snapshot Chunks",
        evidence_ptrs=storage_ptrs,
        polarity=1,
        mechanism="ETag manifests use BLAKE3-256 merkle-tree hashes (never MD5) and immutable snapshots use 4 KiB content-defined chunking boundaries.",
        boundary_conditions=["evergreen object storage integrity"],
        quantitative_note="BLAKE3-256 ETag, 4 KiB chunking",
        confidence=0.98,
        domain="evergreen",
    )

    crypto_ptrs = _doc_ptrs(store, "crypto_evergreen_2023")
    palace.propose_claim(
        cause_name="Helios Data-at-Rest Encryption",
        relation="mandates",
        effect_name="XChaCha20-Poly1305 with 256-bit DEKs",
        evidence_ptrs=crypto_ptrs,
        polarity=1,
        mechanism="Persistent tenant payloads and object storage blocks use XChaCha20-Poly1305 AEAD with unique 256-bit DEKs.",
        boundary_conditions=["evergreen data-at-rest encryption"],
        quantitative_note="XChaCha20-Poly1305, 256-bit DEK",
        confidence=0.98,
        domain="evergreen",
    )
    palace.propose_claim(
        cause_name="Helios Envelope Key Wrapping",
        relation="combines",
        effect_name="HKDF-SHA512 and ML-KEM-768 Post-Quantum KEM",
        evidence_ptrs=crypto_ptrs,
        polarity=1,
        mechanism="Root-to-KEK and KEK-to-DEK envelope wrapping combines HKDF-SHA512 with ML-KEM-768 hybrid post-quantum KEM inside KMS HSMs.",
        boundary_conditions=["evergreen KMS envelope wrapping"],
        quantitative_note="HKDF-SHA512 + ML-KEM-768",
        confidence=0.98,
        domain="evergreen",
    )
    palace.propose_claim(
        cause_name="Helios Transport and Key Rotation",
        relation="enforces",
        effect_name="TLS 1.3 X25519 and 90-day DEK Rotation",
        evidence_ptrs=crypto_ptrs,
        polarity=1,
        mechanism="Enforces TLS 1.3 with X25519 key exchange (TLS 1.2 is not permitted) and rotates DEKs every 90 days or 2^32 encryptions.",
        boundary_conditions=["evergreen transport and key lifecycle"],
        quantitative_note="TLS 1.3, X25519, 90 days or 2^32 encryptions",
        confidence=0.98,
        domain="evergreen",
    )

    # ------------------------------------------------------------------
    # 7. Operational ADRs & Postmortem (Active)
    # ------------------------------------------------------------------
    palace.propose_claim(
        cause_name="ADR-014 Mutating Request Idempotency",
        relation="requires",
        effect_name="Helios-Idempotency-Key 24 h Dedup and 409 Conflict",
        evidence_ptrs=_doc_ptrs(store, "adr_014_idempotency_2024"),
        polarity=1,
        mechanism="Mutating requests attach Helios-Idempotency-Key (UUIDv7, max 128 chars) with a 24 h (86400 s) deduplication window; payload hash mismatch returns HTTP 409 Conflict.",
        boundary_conditions=["all non-idempotent POST/PATCH/DELETE mutations"],
        quantitative_note="Helios-Idempotency-Key, 24 h (86400 s), HTTP 409 Conflict",
        confidence=0.97,
        domain="operations",
    )

    pm_ptrs = _doc_ptrs(store, "incident_postmortem_2025_q4")
    palace.propose_claim(
        cause_name="INC-2025-1104 Retry Storm Root Cause",
        relation="triggered_by",
        effect_name="ML-KEM-768 KMS Cache Miss and SDK v2 Blind Retries",
        evidence_ptrs=pm_ptrs,
        polarity=1,
        mechanism="eu-central-2 KMS ML-KEM-768 unwrap cache miss slowed responses while outdated sdk_v2 clients blindly retried HTTP 429s ignoring Retry-After-Ms, amplifying load 6x.",
        boundary_conditions=["Q4 2025 eu-central-2 incident"],
        quantitative_note="6x load amplification, ML-KEM-768 unwrap latency",
        confidence=0.96,
        domain="operations",
    )
    palace.propose_claim(
        cause_name="INC-2025-1104 Operational Remediations",
        relation="mandates",
        effect_name="HeliosRuntime Retry-After-Ms, Idempotency Key, and 4 s Webhook DLQ",
        evidence_ptrs=pm_ptrs,
        polarity=1,
        mechanism="Requires SDK v3 HeliosRuntime honoring Retry-After-Ms + Helios-Idempotency-Key, 4 s webhook timeout with DLQ, and isolated legacy_eu_onprem 600 rpm fixed-window policing.",
        boundary_conditions=["post-incident production safeguards"],
        quantitative_note="4 s webhook timeout, 600 rpm legacy_eu_onprem isolation",
        confidence=0.97,
        domain="operations",
    )

    routing_ptrs = _doc_ptrs(store, "adr_019_regional_routing_2026")
    palace.propose_claim(
        cause_name="ADR-019 Cloud Tier Failover",
        relation="enables",
        effect_name="15 s Intra-Continental Anycast BGP Failover",
        evidence_ptrs=routing_ptrs,
        polarity=1,
        mechanism="standard and enterprise tenants fail over automatically between eu-central-2 and eu-west-1 within 15 s via Anycast BGP.",
        boundary_conditions=["standard and enterprise tenants during regional degradation"],
        quantitative_note="15 s failover",
        confidence=0.97,
        domain="operations",
    )
    palace.propose_claim(
        cause_name="ADR-019 Regulated Tenant Geo-Pinning",
        relation="prohibits",
        effect_name="Cross-Border Failover with HTTP 451 Hard Block",
        evidence_ptrs=routing_ptrs,
        polarity=-1,
        mechanism="hipaa_vault and legacy_eu_onprem tenants are strictly pinned to home zones; cross-region routing/failover is hard-blocked with HTTP 451.",
        boundary_conditions=["hipaa_vault and legacy_eu_onprem tenants"],
        quantitative_note="HTTP 451 Unavailable For Legal Reasons",
        confidence=0.98,
        domain="operations",
    )

    palace.sleep_consolidate()
    return palace
