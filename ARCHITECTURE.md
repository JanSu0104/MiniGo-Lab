# 项目结构

```text
app/minigo_web.py         命令行入口
app/minigo_lab/
├── core/                 棋规、对局、棋谱、收官与可选原生查气
├── search/               MCTS、人机搜索与训练搜索老师
├── training/             PyTorch 模型、CPU/MPS 评分、并行自我对弈与存档
├── evaluation/           棋力体检、KataGo、独立候选与错题库
├── web/                  本机 HTTP 接口、后台任务和 HTML/CSS/JS
└── paths.py              集中的路径配置
configs/                  可选 KataGo 配置示例
scripts/                  可选 CPU 原生模块构建
tests/                    棋规、路径和网页入口回归
docs/                     演示
examples/                 从新初始化模型生成的公开示例 SGF
```

CPU 工作进程负责棋规；网络评分集中到单个后端，小批直接 CPU 评，大批使用 MPS。训练停止后等待当前棋局收尾。模型和棋谱写在本机数据目录；测试时用 `--data-dir` 给出独立、空的目录。
