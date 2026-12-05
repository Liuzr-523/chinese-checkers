# 121格中国跳棋 · 网页端手机测试与本地主机部署说明

本方案采用 **GitHub Pages 静态前端 + 本机 Mac 本地 AI 服务器 + 免费 HTTPS 隧道**：

- **网页前端**：位于仓库 `docs/` 目录（[index.html](./index.html)、[style.css](./style.css)、[app.js](./app.js)），手机浏览器直接打开即可使用，支持竖屏大棋盘、触控选子落子、多跳动画、「我先手（在下）/ 我后手（在下）」视角切换、可选展开的实时 AI 胜率分析抽屉（默认收起「安静下棋」便于专家盲测）。
- **AI 后端**：运行在你本地电脑上的 [web121_server.py](../web121_server.py)，复用严格的 `strict121` 规则、现役冠军 `v3`（与开局库）、`C-PVS 121格`、`Python参考搜索` 以及独立实验 WDL/残局证明分析器，**不修改现役冠军模型、不启动训练**。
- **专家棋谱自动存档**：每一盘网页测试对局（含走法路径、每步耗时、终局原因与专家手动保存的复盘备注）都会自动写入本机 `logs/expert_web_games/`（已在 `.gitignore` 中忽略，不会上传到公开仓库）。

---

## 一、一次性开启 GitHub Pages（仅需设置一次）

1. 打开你的 GitHub 仓库：`https://github.com/Liuzr-523/chinese-checkers`
2. 进入 **Settings → Pages**
3. 在 **Build and deployment → Source** 选择 **Deploy from a branch**
4. **Branch** 选择 **`main`**，文件夹选择 **`/docs`**，点击 **Save**
5. 等待 1~2 分钟，GitHub 会生成永久网址：
   `https://liuzr-523.github.io/chinese-checkers/`

---

## 二、每次让专家测试时启动本地主机（2 条命令）

### 第 1 步：启动本地 AI 服务器

在终端执行（建议顺带加一个简单口令 `--token`，防止公网陌生人占用你电脑算力）：

```bash
cd /Users/liuzirui/Desktop/py/chinese-checkers
/Users/liuzirui/miniconda3/envs/checkers/bin/python web121_server.py --preload --token expert121
```

> 若对方和你连在**同一个 Wi-Fi**，手机直接打开终端打印的 `http://<你的局域网IP>:8765/` 即可，不需要第 2 步隧道。

### 第 2 步：开启一条免费 HTTPS 公网隧道（新开一个终端窗口）

因为 GitHub Pages 是 HTTPS 网页，手机浏览器要求后端地址也必须是 HTTPS。以下两种方式均**免费、免绑卡**：

- **方式 A（零安装，直接用 macOS 自带 `ssh`）**：
  ```bash
  ssh -R 80:127.0.0.1:8765 nokey@localhost.run
  ```
  终端会输出类似 `https://xxxxxx.lhr.life` 的 HTTPS 地址。

- **方式 B（更稳定，推荐长测试使用 Cloudflare Quick Tunnel）**：
  下载安装 `cloudflared` 后执行（若本机开启了代理软件虚拟网卡，建议加上 `--protocol http2 --edge-bind-address <你的Wi-Fi局域网IP>` 绕开代理拦截，持久不掉线且无拦截页）：
  ```bash
  cloudflared tunnel --protocol http2 --edge-bind-address $(ipconfig getifaddr en0) --url http://127.0.0.1:8765
  ```
  终端会输出类似 `https://xxxx-xxxx.trycloudflare.com` 的 HTTPS 地址。

### 第 3 步：把链接发给专家手机

拿到上面的 `https://...` 隧道地址后，有两种发法（二选一）：

1. **GitHub Pages 链接（推荐，带你的仓库固定域名）**：
   ```text
   https://liuzr-523.github.io/chinese-checkers/?api=https://你的隧道地址&token=expert121
   ```
   专家在手机 Safari / Chrome / 微信中点开即可自动连上你本地电脑的 AI 开始下棋（默认「我先手（在下） vs 现役神经网络 v3」，可在右上角「对局设置」随时切后手或换 `C-PVS` 对手）。

2. **直接发隧道地址（更短，本地服务器自带同一份前端网页）**：
   ```text
   https://你的隧道地址/?token=expert121
   ```

---

## 三、分出胜负自动归档与胜率预测曲线（无需手动提交）

1. **普通对局流水**实时保存于本机：`logs/expert_web_games/`
2. **分出胜负（或真实终局和棋）自动归档**：一旦对局达到真实终局（不含 240 手限步截断），服务端会立即自动完成 `strict121` 完整重放校验、去除悔棋脏步、**按开局设置自动标注**（是否玩家赢了 AI / 赢了现役 `v3`、先后手、是否开局库、思考档位、无悔棋/盲测标记），并同步计算**全盘胜率预测曲线**（独立实验 WDL 模型胜率曲线 + 现役 `v3` 价值头曲线 + 人类走法在 `v3` 策略头中的排名/先验概率 + 关键转折点与 `v3` 价值盲区误差），直接存入本地文件夹 `logs/expert_submissions/`（支持环境变量 `CC121_SUBMISSIONS_DIR` 覆盖）：
   - `logs/expert_submissions/human_beat_v3/`：**最高优先级目录**，自动收录人类真实击败现役神经网络 `v3` 的专家棋谱；
   - `logs/expert_submissions/human_beat_other_ai/`：自动收录人类真实击败其他 AI（`c_pvs` / `python`）的对局；
   - `logs/expert_submissions/all/`：全部已归档对局（每局含 `initial_settings`、`labels`、`winrate_curve`、`training_highlights`、`paths`、`step_records`）；
   - `logs/expert_submissions/submissions.jsonl`：摘要索引账本；
   - `logs/expert_submissions/config.json`：`strict121` 规则声明（直接兼容 `history121_exclusions.py` 全轨迹轨道审计）。
3. **网页端查看胜率曲线与一键导出**：点击页面右下角「**棋谱归档**」（或终局横幅「**查看胜率曲线**」），可直接查看本局及历史归档对局的中文胜率预测曲线、人类意外好手与误差统计，并一键导出 `human_beat_v3_121.jsonl` / `human_beat_ai_121.jsonl` / `expert_submissions_121.jsonl`。

## 四、注意事项

- 请保持本地电脑不休眠（可在系统设置中开启“接通电源时防止自动休眠”，或终端运行 `caffeinate -di`）。
- 若手机关闭页面或收起「AI 分析」抽屉，服务端会在 25 秒内自动暂停后台 WDL 搜索，不会持续空转占用 CPU。
- 测试结束后，在两个终端窗口按 `Ctrl + C` 即可关闭隧道与本地服务器。
