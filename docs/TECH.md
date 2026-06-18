# V5 技术简述

V5 是一个面向 Botzone 国标麻将环境的稳定提交版本，核心目标是：协议兼容、动作合法、体积较小、效果稳定。

## 核心思路

- 使用 `rich_v1` 特征，而不是旧版 `6x4x9` 手牌特征。
- 使用轻量 ResNet 风格 CNN 做 235 维动作分类。
- 所有决策都经过合法动作 mask，非法动作不会被选中。
- 不使用在线 ensemble，也不在 V5 中启用 planner，降低推理复杂度和提交风险。
- Botzone 入口保持 V3 的 stdin/stdout 协议和 keep-running 标记。

## Rich Feature

V5 的输入是 `24x4x9`，包含比 V3 更丰富的信息：

- 手牌计数
- 副露信息
- 自己和对手的牌河
- 可见牌计数
- 剩余牌估计
- 当前牌
- 最近动作类型
- 相对座位和墙牌剩余信息

这些信息让模型不只看自己的手牌，也能利用场面信息做防守和效率判断。

## 模型结构

模型为 `RichV1Policy(width=128, blocks=4, dropout=0.08)`：

- `Conv2d + BatchNorm + ReLU` stem
- 4 个 residual block
- flatten 后接两层 MLP
- 输出 235 维动作 logits

该模型约 15MB，比更大的 V4/V6 更适合 Botzone 的 CPU 和内存限制。

## 决策方式

推理流程：

```text
rich feature -> policy logits -> hard legal mask -> argmax -> Botzone action string
```

其中 hard mask 是最高优先级。即使模型给非法动作高分，最终也不会输出非法动作。

## Botzone 兼容性

V5 提交包保持 4 文件结构：

- `agent.py`
- `feature.py`
- `model.py`
- `__main__.py`

兼容性处理：

- 保留 `>>>BOTZONE_REQUEST_KEEP_RUNNING<<<`
- 动作大小写对齐原 V3
- 模型懒加载，INIT 阶段不立即加载 checkpoint
- 支持多个权重路径，推荐 `/data/v5/v5_best.pkl`
- 权重缺失或推理异常时，会 fallback 到合法动作，避免首轮空 stdout RE
