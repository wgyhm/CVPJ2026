# GitHub 身份与协作

代码仓库：`https://github.com/wgyhm/CVPJ2026.git`。仓库作者为 `wgyhm`，各协作者使用自己的账号与认证。新平台目标保持 Linux + NVIDIA GPU。

## 配置提交作者

在 [GitHub 邮箱设置](https://github.com/settings/emails) 查看已验证邮箱或完整的 noreply 邮箱。网页的邮箱设置不会自动配置本地 Git；从仓库根目录运行以下命令，将占位文字替换成自己的实际信息：

```bash
bash scripts/git.sh config --local user.name wgyhm
bash scripts/git.sh config --local user.email '填写 GitHub 已验证邮箱或完整 noreply 邮箱'
bash scripts/git.sh config --local --get user.name
bash scripts/git.sh config --local --get user.email
```

这里的姓名和邮箱决定提交作者；推送账号由认证决定。邮箱需要属于相应 GitHub 账号才能正确关联贡献。[GitHub 官方说明](https://docs.github.com/en/account-and-profile/how-tos/email-preferences/setting-your-commit-email-address)

## 配置本项目的认证

在 [GitHub fine-grained token 设置](https://github.com/settings/personal-access-tokens/new) 创建令牌。Resource owner 为 `wgyhm`，只选择 `CVPJ2026`，Repository permissions 授予 `Contents: Read and write`，设置有效期。若以后通过 API 创建 PR，再增加 `Pull requests: Read and write`。创建或修改 Actions workflow 时还需对应 Workflows 权限。

在自己终端执行，按隐藏输入提示粘贴令牌：

```bash
python3 -B scripts/github_auth.py login
```

令牌保存于已忽略的 `.config/github/token`，目录权限 700、文件权限 600；不打印令牌，不将其放入命令参数或远端 URL。该文件为本地明文凭据，只在当前用户可读的项目目录使用，完成迁移后可以删除或在 GitHub 撤销。已有进程内 `GH_TOKEN` / `GITHUB_TOKEN` 也可使用，环境变量优先于本地文件。

```bash
python3 -B scripts/github_auth.py status
```

状态命令验证认证账号确为 `wgyhm`，并查询目标仓库的可见性、默认分支和账号写权限。404 表示仓库不存在或当前认证不可见；不要据此推断仓库是公开还是私有。

`scripts/git.sh` 始终从当前仓库运行 Git，禁用共享凭据助手和全局 Git 配置，使用项目的认证入口。`user.name` / `user.email` 只写当前 `.git/config`，不影响其他项目。此入口不需要 GitHub CLI。

## 分支与同步

首次发布先检查远端历史；已有提交时先取得并整合，不强推覆盖。首次上传由项目执行者在文件检查与验证完成后进行。

完成首次发布后，日常协作示例：

```bash
bash scripts/git.sh switch main
bash scripts/git.sh pull --ff-only origin main
bash scripts/git.sh switch -c feature/describe-change
# 编辑、运行与改动相称的验证，然后逐个暂存文件。
bash scripts/git.sh add scripts/需要修改的文件.py
bash scripts/git.sh commit -m 'Describe the concrete change'
bash scripts/git.sh push -u origin feature/describe-change
```

通过 GitHub PR 审查与合并。对会影响数据划分、评分口径、模型版本的修改，应在 PR 说明影响和证据，更新相关文档。不要将原始数据、模型 checkpoint、运行环境、缓存、令牌或其他人的认证文件放入提交。

GitHub 保存源码与运行协议；每台机器自行重建数据与环境。各协作者应使用自己的凭据；此仓库内的所有者认证脚本只接受 `wgyhm`，其他协作者可使用自己平台已配置的标准 Git 认证，不共享所有者令牌。
