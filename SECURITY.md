# Security

lockblame is a personal learning project. It runs against a test cluster and has no production users, but reports are still welcome.

## Reporting a problem

Please don't open a public issue for a security problem. Use GitHub's private reporting instead: go to the **Security** tab of this repository and click **Report a vulnerability**. Only the maintainer can see the report.

Please include what you found, how to reproduce it, and which commit you looked at. I'll reply within a week.

## What counts

- Code in this repository that could leak credentials, run untrusted input, or change infrastructure it should not touch.
- Secrets or personal data committed by mistake, in any branch or in the history.

## Supported versions

Only the latest commit on `main`.
