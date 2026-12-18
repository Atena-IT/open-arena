# Releasing

The `open-arena` package is published by one workflow,
`.github/workflows/release.yml`, with Trusted Publishing: PyPI and TestPyPI
trust that workflow in this repository, so no token is stored anywhere. It
runs the telemetry guard (`tests/test_telemetry.py`: no usage event without
its opt-out and the README's notice), builds the sdist and the wheel, checks
them, installs the built wheel and runs it on Linux and macOS with Python 3.12, 3.13 and 3.14 (six jobs; if one fails,
nothing is published), publishes them, and then installs
the exact version it published on a fresh runner, runs `openarena --help`, and
checks the workspace `openarena init` writes.

Since 1.0.0 a release goes to PyPI: the repository variable `PUBLISH_PYPI`
is `true` ([Turning on PyPI](#turning-on-pypi)). Manual runs and pre-releases
still go to TestPyPI.

| You do | Version | Goes to |
|---|---|---|
| Actions → Release → Run workflow | pyproject's, plus `.devN` | TestPyPI |
| Publish a GitHub pre-release `vX.Y.ZrcN` | `X.Y.ZrcN` | TestPyPI |
| Publish a GitHub release `vX.Y.Z` | `X.Y.Z` | PyPI |

## Try a build

Before the first upload to TestPyPI, configure a pending publisher for
`open-arena` with owner `Atena-IT`, repository `open-arena`, workflow
`release.yml`, and environment `testpypi`.

On GitHub, **Actions → Release → Run workflow**, on `main`. The run builds
pyproject's version with `.devN` added, N being the run's number (`0.2.0.dev7`),
so every run is a new version, and publishes it to
[TestPyPI](https://test.pypi.org/project/open-arena/). The `verify` job then
downloads that wheel from TestPyPI and installs it with its dependencies from
PyPI. Its summary shows the version and the command it installed with.

Nothing here touches PyPI: try as often as you like.

## Release

1. Set the version in `pyproject.toml` (`uv version 0.3.0`), and in
   [`CHANGELOG.md`](https://github.com/Atena-IT/open-arena/blob/main/CHANGELOG.md)
   write what changed since the last version, from the pull requests merged
   since then, under `0.3.0` with the day you publish it. Merge both into
   `main` right before you publish.
2. On GitHub, draft a release with a new tag `v0.3.0` on `main`, the version
   with a `v` in front. Leave **Set as a pre-release** unticked.
3. Publish it. The workflow builds the tag, refuses it if the tag does not
   match pyproject's version, publishes it, and `verify` installs
   `open-arena==0.3.0` from where it went.

If a **Test the package** job fails, nothing was published, though the release and
its tag now exist on GitHub: re-run the failed jobs if it was a flake, otherwise
delete the release and its tag, merge the fix, and publish the same version again.

A pre-release goes the same way, and always to TestPyPI: the version in
pyproject is `0.3.0rc1`, the tag `v0.3.0rc1`, and **Set as a pre-release** is
ticked.

!!! warning "A version is published once"
    Neither PyPI nor TestPyPI ever takes the same version twice, even after
    it is deleted. A release that failed after a publish, or that shipped a
    mistake, is fixed with a new version (`0.3.1`), not by publishing the tag
    again. A release that went to TestPyPI while PyPI was off (every version
    before 1.0.0) can still go to PyPI later under the same version: the two
    indexes are separate.

## Turning on PyPI

Done for 1.0.0, on 10 December 2026; the steps stay here for a fork that
publishes its own package. Once they are done, a release that is not a
pre-release goes to [PyPI](https://pypi.org/project/open-arena/) instead of
TestPyPI, and `verify` runs `pip install open-arena==X.Y.Z`.

1. On PyPI, a pending publisher for project `open-arena`: owner `Atena-IT`,
   repository `open-arena`, workflow `release.yml`, environment `pypi`.
2. In the repository's Settings → Environments, an environment `pypi` that
   only tags `v*` may deploy to, with no secrets.
3. In Settings → Secrets and variables → Actions → Variables, a repository
   variable `PUBLISH_PYPI` set to `true`.
