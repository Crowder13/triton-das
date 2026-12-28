# HCU Scripts

This directory contains utility scripts customized for daily development on HCUs.

# Scripts Usage

If you want to use scripts locally, you should source the launch scripts firstly:

```bash
source launch.sh
```
1. If you want to run google test, use this command:
```bash
run_google_test
```
2. If you want to run lit, use this command:
```bash
run_lit 0
```
or
```bash
run_lit 1
```
3. If you want to run pytest, use this command:
```bash
run_pytest
```
4. If you want to build wheel, run the build script from the repo root (requires python + DTK + torch + AICC):
```bash
bash scripts/hcu/build_hcu_wheel.sh
```
The wheel is manylinux-repaired by default; pass `--no-manylinux` to skip it. See `bash scripts/hcu/build_hcu_wheel.sh --help` for all options.

When the file server does not have a prebuilt LLVM package, the script builds LLVM from the internal GitLab repository. Set `GITLAB_TOKEN` to the shared token to authenticate that clone/fetch; the script passes it to Git only as a transient per-command HTTP Basic header and does not store it in the git remote URL. CI only exposes this token to trusted steps, not to PR-controlled build code.

# Regression

If you want to update llvm package, please modify llvm_hash in cmake/llvm-info.json to a new git commit hash.
