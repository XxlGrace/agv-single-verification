# GitHub 仓库创建与推送记录

**已完成**：用户提供 GitHub 账号 `XxlGrace`（453032541@qq.com）并指示创建 public 仓库；已创建并推送：

- 仓库：<https://github.com/XxlGrace/agv-single-verification>（public）
- 分支：`main`
- 远端 `refs/heads/main` 与本地推送时 HEAD `83f71406991fcdb83a44cd9c1aa4f1ceeb218355` 一致（之后文档更新提交会继续推送）

原始阻塞说明（留档）：

```text
服务器仓库路径：/home/lab2439/Work/xxl/agv-single-verification
分支：main
```

阻塞原因：服务器未安装 `gh` CLI，也没有 GitHub OAuth/token；服务器默认 SSH key 认证到的 GitHub 账号为 `2047789253`（与原上游 `DRS-DQN` 仓库所有者相同，归属不明确），因此未擅自建仓或推送。

## 授权后执行（用户本人 GitHub 账号）

在服务器上（或把仓库同步到你已登录 GitHub 的本机）：

```bash
# 1) 安装/登录 gh（如已安装可跳过）；按提示用浏览器或 device code 登录本人账号
#    参考：https://github.com/cli/cli#installation
gh auth status
gh api user --jq .login          # 确认是用户本人账号，而不是 2047789253

# 2) 进入本地仓库，核对状态与远端不存在
cd ~/Work/xxl/agv-single-verification
git status --short --branch
git log --oneline | head -10
gh repo view agv-single-verification 2>/dev/null || true

# 3) 由用户个人账号创建私有仓库并推送（仅在确认 owner 与 PRIVATE 后）
OWNER="$(gh api user --jq .login)"
gh repo create "$OWNER/agv-single-verification" --private --source=. --remote=origin
gh repo view --json nameWithOwner,visibility,url
git push -u origin main
git rev-parse HEAD
git ls-remote origin refs/heads/main

# 4) 若需要让 ChatGPT/其他协作者查看，请只为该私有仓库授权 GitHub 连接，保持私有
```

若希望先在本机审查再推送，可在服务器打包仓库：

```bash
tar czf /tmp/agv-single-verification.tar.gz -C ~/Work/xxl agv-single-verification
```

（服务器 `$RUNS=/home/lab2439/Work/xxl/agv-runs` 下的大文件：权重 `*.pt`、原始 JSON、日志、完整轨迹 `*.jsonl.gz` 与 media 不在 Git 仓库中，按权限保留在服务器。）

## 脱敏检查

- `.gitignore` 已排除 `.env*`、`*.pt`/`*.pth`/`*.ckpt`、`*.mp4`、`*.jsonl.gz`、`*.log` 与运行时目录。
- 提交前可执行：`git grep -nE "/home/lab2439|token|password|secret" -- . ':!UPSTREAM_LICENSE'` 核对无私有路径/凭据；`results/exp06/runs_index.json` 已用 `$RUNS`/`$UPSTREAM` 逻辑路径替代服务器绝对路径。
