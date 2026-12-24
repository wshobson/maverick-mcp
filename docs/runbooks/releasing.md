# Releasing

`.github/workflows/publish.yml` automates steps 1-3: a `v*` tag push, or a
manual `workflow_dispatch` run with `confirm=publish`, runs `build`, then
`publish-pypi` and `publish-ghcr` in parallel, then `publish-mcp-registry`.
Steps 4 and 5 are by hand. Every step is **owner-run**: none of this runs as
part of an agent's standing goal; the Phase 9 exec plan
(`docs/exec-plans/active/2026-07-20-phase-9-distribution.md`) marks each of
these as a "P-task" that requires explicit owner authorization because the
actions are public and mostly irreversible.

The canonical server identity across every step is `io.github.wshobson/maverick-mcp`.
`README.md` carries the `<!-- mcp-name: io.github.wshobson/maverick-mcp -->`
provenance comment the official registry uses to verify PyPI ownership,
and `server.json` declares the package/transport surface registries read.

v1.0.0 was released on GitHub only and never reached PyPI. Pushing the
v1.1.0 tag on 2026-09-05 ran the publish workflow: `build` and `publish-ghcr`
succeeded, `publish-pypi` failed with `invalid-publisher` (see Step 1), and
`publish-mcp-registry`, which then depended on PyPI, was skipped. v1.2.0 and
v1.2.1 (both 2026-10-17) went the same way. From v1.2.2 the registry entry
lists the GHCR image instead of the PyPI package, so it no longer waits for
the PyPI name. v1.2.2 (2026-12-21) was the first version in the registry.
From v1.3.0 the package is named `maverick-stock-mcp`, publishes to PyPI, and
the registry entry lists both the PyPI package and the image.

## Sequence overview

1. PyPI publish (the wheel/sdist people actually install).
2. Official MCP Registry publish via `mcp-publisher` (depends on steps 1 and 3:
   the registry checks the published package and a label on the image).
3. GHCR image push (independent of step 1; can happen any time).
4. Third-party registry submissions (Smithery, Glama, PulseMCP, mcp.so).
5. Attach the `.mcpb` bundle to the latest GitHub release.

Steps 1 and 3 are independent of each other. Step 2 needs both done first.
Step 4 can happen any time after step 1 (most third-party catalogs just want
a working `pip install`/`uvx` command). Step 5 needs step 1: the bundle
(Phase 9, Task 2) launches the PyPI package.

Before tagging, replace the version in `pyproject.toml`, `maverick/__init__.py`,
`tests/structure/test_package.py`, `server.json` (three places), `README.md`, and
`docs/runbooks/database-setup.md`, run `uv lock`, and write the release notes in
`docs/generated/release-notes/`.

## Step 1: PyPI publish

**Credential needed:** none in the repository. PyPI trusts the workflow through
OIDC. The trusted publisher is owner `wshobson`, repository `maverick-mcp`,
workflow `publish.yml`, environment `pypi`. The workflow's `publish-pypi` job runs
in the GitHub environment named `pypi`, so all four values must match, or PyPI
rejects the run as `invalid-publisher`.

**Reversible?** No. A version number published to PyPI can never be reused,
even if yanked. Publishing a version is a one-time, permanent action.

**The old name:** `maverick-mcp-server` on PyPI belongs to an unrelated, dormant
project. A transfer request is on file with PyPI support
(<https://github.com/pypi/support/issues/12150>). If it succeeds, the old name can
point people to `maverick-stock-mcp`.

### Option A: the publish workflow

Pushing a new tag starts it: `git push origin vX.Y.Z`. Watch the run with
`gh run watch --repo wshobson/maverick-mcp`.

If a job fails after another one has published, rerun only the failed jobs with
`gh run rerun <run-id> --failed`. PyPI and the registry both refuse a version that
they already have.

### Option B: manual build and upload (no workflow needed)

Build from a clean checkout of the release tag, not `main`.

```bash
uv build
uv publish  # prompts for a PyPI token, or reads UV_PUBLISH_TOKEN
```

### After publish (either option)

Verify from a clean environment:

```bash
uvx maverick-stock-mcp@latest --help
uvx "maverick-stock-mcp[backtesting,research]" --help
```

## Step 2: official MCP Registry publish

**Depends on:** Steps 1 and 3. The registry verifies ownership twice: by the
`mcp-name` comment in the published package's README, and by the
`io.modelcontextprotocol.server.name` label on the published image. Both must
match the `server.json` `name` field.

**Credential needed:** `mcp-publisher` registry auth -- typically a GitHub
OAuth login tied to the `wshobson` account (the registry uses GitHub identity
to authorize `io.github.wshobson/*` server names). See the `mcp-publisher`
CLI's own `login` command for the current auth flow.

**Reversible?** Partly. A published version cannot be changed or published
again; `mcp-publisher status` can mark it `deprecated`, and the history remains
visible.

```bash
# Command syntax matches the registry's quickstart as of 2026-07-20; confirm
# against `mcp-publisher --help` on the installed CLI before running.
mcp-publisher login github
mcp-publisher publish
```

Run this from the repo root so `mcp-publisher` picks up `server.json`. The
`publish-mcp-registry` job in `.github/workflows/publish.yml` already runs
`mcp-publisher` (with `login github-oidc`) once `publish-pypi` and
`publish-ghcr` succeed in the same run -- pick one path, not both.

Verify the listing appears in the registry's search/detail page for
`io.github.wshobson/maverick-mcp`.

## Step 3: GHCR image push

**Credential needed:** a GitHub Personal Access Token (or `GITHUB_TOKEN` in
Actions) with `write:packages` scope, or `docker login ghcr.io` with the
owner's GitHub credentials.

**Reversible?** Partially. Individual image tags/digests can be deleted from
GHCR, but once pulled by others the image content is out in the world.

**Status:** the workflow's `publish-ghcr` job pushed
`ghcr.io/wshobson/maverick-mcp:1.1.0` and `:latest` on 2026-09-05, and the
later release tags ran the same job. From v1.2.1 the job builds
`linux/amd64` and `linux/arm64` under QEMU. The manual
commands below are for a later version; build from a checkout of that
version's tag.

```bash
docker login ghcr.io -u wshobson
docker build -t ghcr.io/wshobson/maverick-mcp:X.Y.Z -t ghcr.io/wshobson/maverick-mcp:latest .
docker push ghcr.io/wshobson/maverick-mcp:X.Y.Z
docker push ghcr.io/wshobson/maverick-mcp:latest
```

The Dockerfile carries the
`io.modelcontextprotocol.server.name=io.github.wshobson/maverick-mcp` LABEL
(Phase 9, Task 2). Verify the image runs:

```bash
docker run --rm ghcr.io/wshobson/maverick-mcp:X.Y.Z python -m maverick.server --help
```

That command fits images built from the current two-stage Dockerfile, which
puts the venv on `PATH`. The published `1.1.0` image predates it: its venv
is not on `PATH`, so use `uv run python -m maverick.server --help` there.

### The package entries in server.json

The PyPI entry has its own `version` field and runs `uvx maverick-stock-mcp`,
which uses STDIO by default. For the Docker entry, the image's default
command serves HTTP, so the entry's `packageArguments` start it with
`maverick-mcp --transport stdio`, and `runtimeArguments` mount the
`maverick-data` volume. The registry rejects an `oci` entry that has a
`version` field and any remote on `localhost`.

For a new release, bump the top-level `version`, the PyPI entry's `version`,
and the image's `identifier` tag,
re-validate (see below), and let Step 2 push the updated `server.json`.

## Step 4: third-party registry submissions

Each of these is a public action taken under the owner's identity/account.
Drafts of the submission content live under `docs/generated/registry/`
(Phase 9, Task 3) so this step is "paste and submit," not "write from
scratch."

| Registry | Mechanism | Account needed |
| --- | --- | --- |
| Docker MCP Catalog | Closed: the catalog repo is archived | none |
| Smithery | `smithery` CLI push | Smithery account linked to the repo |
| Glama | Claimed; builds each release from GitHub (see `docs/generated/registry/glama.md`) | Glama account |
| PulseMCP | Crawled; its submit page is paused and points to the official registry | none |
| mcp.so | Web submission form | mcp.so account (or none) |

**Docker MCP Catalog, closed (2026-12-21):** Docker archived its catalog
repository in December 2026, so
[docker/mcp-registry#4490](https://github.com/docker/mcp-registry/pull/4490)
cannot be merged. No replacement process had been announced.

**Status (2026-12-24):** the Glama listing at
<https://glama.ai/mcp/servers/wshobson/maverick-mcp> is claimed and builds.
PulseMCP lists the server from its own crawl at
<https://www.pulsemcp.com/servers/wshobson-maverick-financial-analysis>, with
a stale pre-v1.0 description. Nothing has been submitted to Smithery, PulseMCP,
or mcp.so.

The official GitHub-hosted MCP Registry (step 2) is curated differently from
these -- it is the canonical registry and is pushed via `mcp-publisher`, not
submitted as a PR/form. These are additional, independent listings.

**Reversible?** PRs can be closed/reverted; form submissions typically allow
delisting on request but there is no self-service undo for most of these.

## Step 5: attach the `.mcpb` bundle to the release

**Credential needed:** `gh` CLI authenticated as a user with push access to
`wshobson/maverick-mcp` (release-asset upload permission).

**Reversible?** Yes -- release assets can be deleted and re-uploaded.

**Status:** v1.3.0 is the first release whose bundle works, because it is the
first version on PyPI.

```bash
make bundle   # builds dist/maverick-mcp.mcpb (thin bundle: launches the
              # PyPI package via uvx; requires uv + the PyPI publish first)
npx @anthropic-ai/mcpb validate dist/manifest.json  # official validator
gh release upload vX.Y.Z dist/maverick-mcp.mcpb
```

The bundle vendors no code -- its manifest launches
`uvx --from maverick-stock-mcp==<version> maverick-mcp --transport stdio`,
so it only works after Step 1 (PyPI) and on machines with uv installed.
Run the validator before uploading; the mcpb CLI is the authority on
manifest correctness. Verify the asset shows up on the release page and
that Claude Desktop can install it as a one-click bundle.

## Validating `server.json` after any edit

```bash
python3 -c "import json; json.load(open('server.json'))"
```

For the registry's own rules, run its validator, which publishes nothing:

```bash
mcp-publisher validate server.json
```

The schema alone is not enough: it accepted a `localhost` remote that the
registry rejects. To check only the schema, fetch the URL in `$schema`:

```bash
uv run --with jsonschema python3 - <<'EOF'
import json, urllib.request, jsonschema

data = json.load(open("server.json"))
schema = json.loads(urllib.request.urlopen(data["$schema"]).read())
jsonschema.validate(data, schema)
print("server.json is valid")
EOF
```
