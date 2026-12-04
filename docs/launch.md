# 启动项目 Codex

本页描述原服务器已授权的 Codex 入口。模型训练与评测的可迁移运行方式见 [Linux + NVIDIA 说明](setup.md)；新平台无需准备兄弟目录中的共享启动器，也不自动继承本服务器的项目外例外。

在项目目录执行：

```bash
./start.sh
```

也可以从任意目录通过绝对路径启动：

```bash
/mnt/workspace/gezuhao/zhengyuqian/CVPJ/start.sh
```

脚本先切换到 CVPJ，再调用现有的 `../codex/start.sh`。复用该入口的 Codex 安装、登录配置和代理生命周期管理，不复制或修改原启动脚本。

参数原样传递，例如：

```bash
./start.sh resume --last
./start.sh --model gpt-6.2-sol
```

默认工作目录为 CVPJ，项目工作遵守 `AGENTS.md`。该入口不提供独立的文件系统隔离；不要传入改变项目范围的 `--cd`、`--add-dir` 或 `--worktree` 参数。Codex 自身的登录、会话等运行状态和代理管理仍由原入口维护，可能位于项目外。
