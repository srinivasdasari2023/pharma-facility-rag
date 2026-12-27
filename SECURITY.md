# Security

## Reporting

Please report a vulnerability privately through **Security > Report a vulnerability** on GitHub,
not in a public issue.

## What is in place

- The API does not start without API keys unless development mode is set. Keys are stored as
  SHA-256 hashes, so use long random keys.
- Document access is filtered before ranking. Sessions belong to the user who started them.
- The web page inserts text as text, never as HTML.
- Search terms are quoted and SQL values are bound as parameters.
- The embedding model download is checked against a fixed SHA-256.
- Dependencies are locked with hashes. CI runs `pip-audit`, and GitHub Actions are pinned to commits.

## What is not in place

- No rate limiting, single sign-on or TLS. Put the service behind a gateway that provides them.
- The audit log is an ordinary table. Someone with access to the file can change it.
- A document could contain text written to steer a language model. The answer checks limit the
  effect but do not remove it, so index only controlled documents.
- With a hosted language model, questions and passages are sent to that provider.
