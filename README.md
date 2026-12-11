# MiniGo Lab · 围棋自我对弈实验室

本机运行的 **19×19 围棋强化学习实验**。在浏览器里看多路棋局同时落子，亲手与 AI 对弈，或回放 SGF，比一比训练前后的棋力。它是一个教学项目，不是要替代 KataGo 的成品棋力引擎。首次运行从初始化模型开始，不需要下载预训练权重。

![四路自我对弈浏览器演示](docs/demo.gif)

## 快速开始（Apple Silicon Mac）

已验证 Python 3.13、PyTorch 2.15.0 和 Apple Silicon 的 macOS。需要 Python 3.13；安装依赖需要联网，之后核心玩法和训练可完全离线。没有验证 Windows 或 Linux。

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
./start.sh
```

启动后选「实时训练」，先用 4 路，点击「开始自动训练」。点击停止后，让已开局的棋谱存完，再关终端。浏览器未自动打开时，使用终端显示的本机地址。没有 uv 可以改用 `python3.13 -m venv .venv` 和 `.venv/bin/python -m pip install -r requirements.txt`。

- `./start.sh --device cpu` 强制用 CPU；默认检测 MPS。
- `./start.sh --data-dir ./.minigo-experiments/run1` 用一套独立的数据开始实验。
- 可选 CPU 加速：装有 macOS Command Line Tools 时运行 `./scripts/build-native.sh`。编译后用 C 扫描打吃、批量判断候选着法并准备神经网络输入；不编译也会自动退回 Python，棋规和存档格式不变。设置 `MINIGO_NATIVE_RULES=0` 后启动可对照 Python 路径。
- 模型、自动存谱和训练统计默认在本地 `.minigo-data/`。仓库忽略这些文件，不会默认提交。示例 [SGF 棋谱](examples/demo-19x19.sgf) 是从新初始化模型另跑生成的，不含真实用户棋谱。

## v0.2 更新

- 实时训练可勾选「轻量直播」，棋盘约每秒刷新一次；标签页隐藏时，只查训练进度，不拉棋盘。切换只影响显示，不暂停训练，也不改变棋谱或模型。
- 状态接口新增评分阶段计时（凑批、编码、模型及同步、解包和回传）。网页各路均速只统计有结果的训练棋局，计时仍包含并行晋级和写盘的开销；无浏览器的短测不是日常速度保证。
- 原生加速保持候选顺序、超级劫与输入编码一致；Gumbel、批量搜索等实验仍非默认。

## 看什么

| 功能 | 作用 |
|---|---|
| 多路自我对弈 | 每一路独立补位，实时棋盘和存档分开，不靠等待整批完成 |
| CPU／MPS 分工 | CPU 判棋，小批网络评分走 CPU，同一模型的大批评分交给 MPS |
| 棋力体检 | 固定开局、相同搜索预算，交换黑白对测；训练局数不等于棋力 |
| 可选 KataGo | 在本机复盘、陪练或生成教学候选；不会自动替换现役模型 |

**一个实测例子：** 开发机上的同一小模型、包含结果返回，8 个棋盘一批约为 CPU **0.91 ms**／MPS **2.08 ms**；64 个一批约为 CPU **8.53 ms**／MPS **3.34 ms**。这是一次微测，不是整套训练的倍率，也不是所有 Mac 的结果。Gumbel 搜索和评分缓存等实验默认关闭；它们不保证提速或涨棋力。

## 可选 KataGo

核心模式不需要 KataGo。要用复盘／教学，先从 [KataGo 官方项目](https://github.com/lightvector/KataGo) 安装本机引擎，再在项目下创建被忽略的 `KataGo/`，把 [官方网络](https://katagotraining.org/networks/) 下载为 `KataGo/network.txt.gz`，并复制 `configs/katago.analysis.cfg` 为 `KataGo/analysis.cfg`。也可用 `MINIGO_KATAGO_DIR` 指向本地资源目录。这两类第三方产物均不随仓库发布；分别遵守 [引擎许可](https://github.com/lightvector/KataGo/blob/master/LICENSE) 和 [网络许可](https://katagotraining.org/network_license/)。

## 开发与限制

查看 [项目结构](ARCHITECTURE.md)。运行 `.venv/bin/python -B -m unittest discover -s tests -v` 做基础回归。服务只绑定本机回环地址，不是公网服务器；不要直接暴露给互联网。采用固定 0.5 贴目与项目简化计分，不代表正式赛事规则；未在手数上限内结束的棋局标为无结果。

算法参考：[AlphaGo Zero](https://www.nature.com/articles/nature24270)、[KataGo 自我对弈](https://arxiv.org/abs/1902.10565)、[Gumbel AlphaZero](https://openreview.net/forum?id=bERaNdoegnO)。本项目不属于或隶属于这些项目。

项目源码许可见 [LICENSE](LICENSE)。PyTorch、KataGo 和相关权重均遵守各自许可。
