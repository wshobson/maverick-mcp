# Glama listing

**Status (2026-12-24):** the listing at
<https://glama.ai/mcp/servers/wshobson/maverick-mcp> is claimed, builds from
this repository, and has releases from v1.3.0 on. The description, build settings,
and related servers are edited on Glama, not in this repository.

`glama.json` at the repository root names the maintainers. Its schema is
<https://glama.ai/mcp/schemas/server.json>.

## Build settings

Glama builds its own image from these settings (Admin > Dockerfile). It does
not use this repository's `Dockerfile`.

| Setting | Value |
| --- | --- |
| Build steps | `["uv sync --frozen --no-dev"]` |
| CMD arguments | `["mcp-proxy","--","uv","run","--no-sync","python","-m","maverick.server","--transport","stdio"]` |
| Placeholder parameters | `{}` |
| Pinned commit | none |
| Environment variables | `DATABASE_URL`, `REDIS_HOST`, `REDIS_PORT`, `CACHE_ENABLED`, `CACHE_TTL_SECONDS`, `LOG_LEVEL`, all optional |

It installs the core package only, so the listing shows no `backtesting_*` or
`research_*` tools.

**If the server's entry point changes, change the CMD on Glama too.** Every
build from 2026-07-22 to 2026-12-23 failed because the CMD still ran
`maverick_mcp.api.server`, which v1.0.0 deleted.

## After each release

First create the GitHub release, because Auto-Release follows GitHub releases. Then
click Admin > Repository > **Sync Server**, so that Glama sees the new commit. For
v1.3.1, Glama then built the server and published the release, with the GitHub
release notes, in about a minute.

If Admin > Releases still does not show the new version after a few minutes, as
happened with v1.3.0:

1. Admin > Dockerfile > **Build**, and wait until the test passes.
2. **Make Release** beside that test. Set the version, because Glama suggests the
   next patch number.

A listing description can have at most 400 characters.

## Score

Glama grades each tool's description and the set as a whole, and shows the
result under Admin > Discovery score. It counts a failed job on a release
commit as failing CI, including `publish-pypi`.
