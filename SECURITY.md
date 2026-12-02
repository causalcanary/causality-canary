# Security Policy

## Reporting a vulnerability

Please report security issues privately to **`causalcanary@proton.me`**.

Do not open a public issue for a vulnerability until we have had a chance to respond. Include a short reproduction (input, expected vs actual, and whether the issue is in the canary itself or in a documented demo leak).

This is a zero-dependency standard-library core. Please do not send production data, account credentials, or proprietary trading code in the initial report; a minimal synthetic fixture is enough.

## Scope

In scope: the `causality-canary` library, CLI, and the synthetic demo / teardown scripts in this repository.

Out of scope: third-party linters mentioned in the docs, and any separately arranged audit engagement.
