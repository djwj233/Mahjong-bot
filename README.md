# 麻将波特

应付课程的产物，使用纯粹的 vibe coding 完成。因此，除本份 README 以外，本项目的每一个字节都是 GPT 的手笔，不保证有任何实际意义。代码以 The Unlicense 协议开源，各位可以随意使用。

接下来是 GPT 生成的新版 README，以供参考：

## GPT 如是说

本仓库包含 Botzone 国标麻将传统方案赛道的 `rich_v2_teacher` 提交包。

当前版本是监督行为克隆策略模型，使用 `rich_v2` 特征、单个残差卷积网络和合法动作硬掩码；提交运行时不启用在线规则规划器、不做模型集成，也不使用强化学习 checkpoint。

## 文件结构

- `botzone/`：Botzone 兼容运行时代码。
- `model/rich_v2_teacher.pt`：最终提交用策略模型权重。
- `model/rich_v2_best.pkl`：随源包保留的兼容 checkpoint。
- `release/botzone_rich_v2_teacher.zip`：重新生成的 Botzone 代码上传包。
- `training/`：预处理、数据增强、数据集和监督训练脚本。
- `evaluation/`：本地混桌和 Botzone 协议评测脚本归档。部分脚本依赖原实验工作区中的旧 baseline checkpoint 和辅助模块；正式 Botzone runtime 不依赖该目录。
- `external_env/`：用于协议冒烟测试的本地 Botzone 风格麻将环境。
- `docs/ALGORITHM_REPORT.md`：算法、训练和评测总结。
- `reports/`：实验记录、阶段训练摘要、冒烟日志和评测 JSON。
- `SHA256SUMS`：release zip 和 checkpoint 的哈希。

单独的 PDF 研究报告没有放入仓库，以避免公开目录中出现提交者身份信息。

## 环境

运行时代码面向 Python 3.6+、PyTorch 1.4+、NumPy 和 MahjongGB。Botzone 运行路径兼容 CPU，并会把 PyTorch/OpenMP 线程数限制为 1。

安装示例：

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

如果包索引中没有 `MahjongGB`，需要按课程环境使用的 PKU AILab MahjongGB/PyMahjongGB 源安装。

## Botzone 使用方式

上传代码包：

```text
release/botzone_rich_v2_teacher.zip
```

推荐把模型权重放到：

```text
/data/rich_v2_teacher/rich_v2_teacher.pt
```

运行时代码也会查找若干兼容路径，包括 `rich_v2_best.pkl`、`/data/rich_v2/...` 以及本地 `../model/...`。

本地解包运行：

```bash
cd botzone
python3 __main__.py
```

本地 zip 入口冒烟：

```bash
cd release
python3 botzone_rich_v2_teacher.zip
```

## 模型

- 输入特征：`rich_v2`，形状为 `80x4x9`。
- 网络结构：`RichV2Policy(width=256, blocks=8, dropout=0.08)`。
- 输出空间：235 维动作 logits。
- 决策方式：模型 logits 加合法动作硬掩码后取 argmax。
- 规则规划器：关闭。
- 模型集成：关闭。

入口程序采用懒加载：初始化阶段不立刻加载模型，首次真实决策时才读取 checkpoint。如果权重加载或推理失败，会回退到一个合法动作，避免启动阶段空输出导致 RE。

## 评测摘要

`reports/` 中保留的代表性检查如下：

| 设置 | 局数 | 随机种子 | 奖励差 | 终局数 | 非法动作 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rich V2 vs V5 no-planner | 200 | 20260624 | +0.9000 | 194/200 | 0 |
| Rich V2 vs V6-planner | 200 | 20260625 | +3.7467 | 197/200 | 0 |
| External random protocol smoke | 1 | 20260680 | +204.0000 | 1/1 | 0 invalid games |

训练于 2026-06-22 完成。普通 `rich_v2` 最终验证准确率记录为 `0.8988602006779753`，验证非法动作数为 `0`。
