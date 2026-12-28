# HCU CI

HCU CI 已从 GitLab (`.gitlab-ci.yml`) 迁移到 GitHub Actions，结构与
`HYGON-AI/lightop` 保持一致。

## 工作流

- `quality-gate.yml`：PR 增量质量门禁，适用于目标分支 `release/**` 和
  `staging`。
- `pr-test-hcu.yml`：PR 测试，适用于目标分支 `release/**` 和 `staging`。维护者给
  PR 打上 `ready hcu` 标签后触发：`build` 在 `hygon-build` 池编译 manylinux
  wheel（缺少预编译 LLVM 时，先由不执行 PR 代码的可信步骤用 `GITLAB_TOKEN`
  预取源码，token 不传入 PR 的 wheel 构建步骤），`test` 在 `hygon-bw1100-1card`
  池安装该 wheel 并运行 HCU 回归和 `test_fast_jit`，`report` 把 JUnit XML 发布到 PR。
- `release-pypi-hcu.yml`：push 到 `release/**` 或 `staging` 时，按矩阵编译 wheel
  并执行 `CIUpload REPAIR` / `CIUpload NIGHTLY`。

上游 Triton 官方 CI（`ci.yml`、`wheels.yml`、`documentation.yml`、
`llvm-build.yml`、`create_release.yml`）已关闭自动触发，仅保留手动
`workflow_dispatch`。

## 配置

以下仓库/组织变量和密钥需要配置：

| 名称 | 类型 | 用途 |
| --- | --- | --- |
| `PYPI_URL` | variable | 内网 PyPI / devpi 地址，用于推导各 DTK 版本的 pip 源 |
| `HARBOR_SITE` | variable | 镜像仓库地址前缀 |
| `RESOURCE_SERVER_URL` | variable | AICC 安装脚本下载地址 |
| `PYPI_PASSWORD` | secret | `CIUpload NIGHTLY` 上传密码 |
| `GITLAB_TOKEN` | secret | 内网 GitLab 共享令牌，仅在发布编译步骤或 PR 测试的可信预取步骤使用，不传递给 PR 代码 |

旧 GitLab CI 专用的 `HCU_LLVM_TRITON_GIT_URL`、`FILE_SERVER_IP`、
`FILE_SERVER_USER`、`FILE_SERVER_PWD`、`devpi_nightly_password`
不再需要。

`pr-test-hcu.yml` 使用 `pull_request_target` 以便 fork PR 也能触发并读取仓库变量。
公开仓库首次启用时，管理员需在 Settings → Actions → rules 中放行该事件，
否则运行会 `startup_failure`、不产生任何 job。

构建默认由 `python/build_helpers.py` 根据 `cmake/llvm-info.json` 从内网文件服务
下载预编译 LLVM；若该预编译包不存在，需要先在文件服务器补齐，或显式传入
`--llvm-repo` 回退到源码编译。

## 触发测试

```bash
gh pr edit <PR 号> --repo HYGON-AI/triton-das --add-label "ready hcu"
```

未打该标签的推送不会触发 HCU PR 测试。

PR 推送新提交触发 `synchronize` 时，工作流会自动移除 `ready hcu` 标签；
维护者复审最新 commit 后需要重新打标签，才会再次运行构建与测试。

PR 测试使用的 DTK 镜像由目标分支的 `.github/ci/pr-test-hcu.env` 中的
`DTK_IMAGE` 配置；构建和测试参数维护在同分支的
`.github/ci/pr-test-hcu.sh` 中。默认分支的 `pr-test-hcu.yml` 会读取目标分支的
镜像配置，并在检出 PR head、合入目标分支后直接调用脚本的 `build` / `test`
子命令。
