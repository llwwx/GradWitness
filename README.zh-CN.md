<h1 align="center">GradWitness</h1>

<p align="center"><strong>跟踪一次优化器更新，核对有梯度的参数是否真的变化。</strong></p>

<div align="center">

[English](README.md) · **简体中文** · [CI](https://github.com/llwwx/GradWitness/actions/workflows/ci.yml) · [许可](LICENSE)

</div>

<p align="center"><img src="assets/banner.zh-CN.svg" alt="五个参数的梯度都非零，其中两个没有加入 SGD，数值也未更新。" width="960"></p>

**一分钟验证冻结策略** · 训练头更新时，BatchNorm 统计量是否保持不变？在仓库根目录用 Python 3.10+ 检查已存报告，无需安装 PyTorch。以下是输出末三行。

```bash
python gradwitness.py --inspect examples/clean.json --expect-update "2.*" --expect-static "1.running_*" --pretty --color never
```

```text
Step expectations [FAILED]  checked=4  violations=2
  1.running_mean: expected unchanged, observed changed
  1.running_var: expected unchanged, observed changed
```

预期退出 `1`。常规参数检查通过，但这一步中两项运行统计量都发生了变化。

<p align="center"><img src="assets/badges.zh-CN.svg" width="614" alt="GradWitness 0.1.1 · Python · torch ≥2.5 · Ruff"></p>

[为什么需要 GradWitness？](#为什么需要-gradwitness) · [快速上手](#快速上手) · [解读结果](#解读结果) · [输入、输出与退出码](#输入输出与退出码) · [发布前验证](#发布前验证)

## 为什么需要 GradWitness？

在 PyTorch 训练中，即使损失下降、`loss.backward()` 写入了 `.grad` 且整个过程没有报错，关键参数仍可能原地不动。

- **新模块漏进优化器**：在构造完 `optimizer = AdamW(...)` 之后才挂载新的分类头、Adapter 或投影层。反向传播时这些层拥有非零梯度，但优化器里根本没有它们，权重始终停留在随机初始化（触发 `missing_optimizer` + `gradient_without_update`）。
- **静默跳过更新或零学习率陷阱**：Warmup 调度写错导致 `lr = 0.0`、混合精度 `GradScaler` 溢出跳过更新，或低精度下溢导致有梯度却无实际参数变化（`gradient_without_update`）。
- **计算图意外断连**：条件分支未激活或误加 `.detach()` 导致可训练参数拿不到梯度（`missing_gradient`）。
- **冻结层被意外篡改或参数重复注册**：冻结骨干网络被手写 Hook 原地修改（`frozen_parameter_changed`），或正则分组规则重叠导致同一参数被添加进多个 `param_groups`（`duplicate_optimizer_membership`）。

**GradWitness** 作为无侵入的“单步目击者”，直接挂载在你原有的**真实单步训练**上，一次性核验优化器成员关系、step 前梯度范数、参数是否实际变化及提升精度后的变化量、权重共享（Tied Weights）别名合并以及 `BatchNorm` 统计缓存变化——**无需额外执行一次前向或反向传播**。

<p align="center">
  <img src="assets/concept.zh-CN.svg" width="960" alt="两个头部参数按预期更新，但运行均值与方差违反冻结约束。">
</p>

## 快速上手

先用内置报告体验，无需安装 PyTorch，只需 Python 3.10+：

```bash
git clone https://github.com/llwwx/GradWitness.git
cd GradWitness
python gradwitness.py --inspect examples/missing-layer.json --pretty --only-flagged --strict --color never
```

真实输出摘要：

```text
GradWitness Audit [FLAGGED] — 4 flag(s) across 2/5 parameter(s).
Parameters: 5 unique  │  Foreign opt entries: 0  │  BN buffers: 3/3 changed
Active flags: gradient_without_update=2, missing_optimizer=2
```

`2.weight` 和 `2.bias` 有非零梯度却不属于优化器，也没有更新。严格模式预期退出码 `1`，说明诊断门禁成功拦截故障。

<p align="center">
  <img src="assets/demo.zh-CN.svg" width="960" alt="三段输出区分优化器遗漏、常规检查通过和冻结策略失败。">
</p>

图中使用安装后的命令。仅从源码查看报告时，可将 `gradwitness` 换为 `python gradwitness.py`。

## 解读结果

两项参数各触发两个标志，合计四个。按参数名统计可避免重复计算。下面用内置 CPU 示例验证。

```python
from gradwitness import demo

report = demo(bug=True)
bad = [p["names"][0] for p in report["parameters"] if p["flags"]]
assert bad == ["2.weight", "2.bias"]
assert report["flag_counts"]["missing_optimizer"] == len(bad)
```

在仓库根目录可用下面的命令作为 CI 检查，无需安装 PyTorch。

```bash
python gradwitness.py --inspect examples/clean.json --strict
```

## 输入、输出与退出码

| 项目 | 约束 |
| --- | --- |
| `--inspect` | UTF-8 报告文件，`-` 表示标准输入。仅读取报告时无需安装 PyTorch。 |
| `unique_parameters` | 等于按别名合并后的参数记录数。 |
| `flag_counts` | 每一项计数都要与含该标志的行数相符。 |

`0` 检查成功 · `1` 未满足更新预期，或严格模式下发现标志或模型外的参数 · `2` 报告或参数错误。

示例报告中的部分字段

```json
{"unique_parameters": 5, "flag_counts": {"gradient_without_update": 2, "missing_optimizer": 2}}
```

### 检查预定的冻结策略

两种输入都支持重复传入 `--expect-update GLOB` 和 `--expect-static GLOB`。请给模式加引号，避免被终端提前展开。区分大小写的 Shell 通配符匹配完整的参数别名及 BatchNorm 缓冲区名称。共享权重只计一次。模式无匹配或同一张量的规则冲突时退出 `2`。无法判定变化（例如出现非有限值）时，两种预期都会失败。

```python
import json
from pathlib import Path
from gradwitness import check_expectations

step = json.loads(Path("examples/clean.json").read_text(encoding="utf-8"))
checks = check_expectations(step, update=["2.*"], static=["1.running_*"])
assert checks["checked"] == 4 and len(checks["violations"]) == 2
```

启用预期检查后，JSON 在外层保留原始 `report`，并以 `expectations` 给出检查数 `checked` 和违反项 `violations`。违反任一预期退出 `1`。再加 `--strict` 可同时检查常规标志和模型外的参数。检查依据是张量的实际变化，包含前向传播期间的缓存更新，与 `requires_grad` 的取值无关。

## 运行真实优化步

安装适合自己设备的 PyTorch 2.5 及以上版本（CPU 或 CUDA/ROCm），然后在仓库目录安装本项目，无额外运行时第三方依赖：

```bash
python -m pip install .
gradwitness --demo clean --pretty --strict
gradwitness --demo missing-layer --pretty --strict
```

第一个演示退出 `0`；第二个有意遗漏输出层，退出 `1`。默认输出供 CI 和脚本使用的 JSON。用 `--pretty --only-flagged` 可在表格中只列出异常参数。

## 接入示例

### 1. 极简上下文管理器（`track_step`）

在 `forward()` **之前**构造 `StepAudit`（以便观测前向传播期间 `BatchNorm` 滑动统计量的更新），再用 `with audit.track_step():` 包裹 `optimizer.step()` 即可：

```python
from gradwitness import StepAudit

optimizer.zero_grad()
audit = StepAudit(model, optimizer)  # 1. 在 forward() 前构造，以捕获 BN 统计量变化

loss = loss_fn(model(x), y)
loss.backward()

with audit.track_step():  # 2. 自动在 step 前后完成快照与对比
    optimizer.step()

print(audit.format_report(color=True))  # 打印诊断表，或读取 `audit.last_report` 字典
```

### 2. 混合精度（AMP）与梯度裁剪

若使用 `torch.amp.GradScaler` 或梯度裁剪，请在 `scaler.unscale_(optimizer)` 和 `clip_grad_norm_()` **之后**调用 `audit.before_step()`，从而观测真正送入优化器的梯度：

```python
from gradwitness import StepAudit

optimizer.zero_grad(set_to_none=True)
audit = StepAudit(model, optimizer)

with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = loss_fn(model(x), y)

scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

audit.before_step()  # 捕获反缩放及裁剪后的真实梯度
scaler.step(optimizer)
scaler.update()
report = audit.after_step()  # 在下一次 zero_grad() 前读取结果
```

### 3. 梯度累积（Gradient Accumulation）

将 `StepAudit(model, optimizer)` 放在最后一个微批次（micro-batch）的 `forward()` 之前（若希望统计整个累积窗口内的 `BatchNorm` 变化，也可放在累积窗口起点），随后仅在真正执行 `optimizer.step()` 的那一步前后调用 `before_step()` 与 `after_step()`。

### 4. 在 `pytest` 中做单步冒烟测试

重构模型头、LoRA 适配器或参数分组后，用自己的 `model`、`optimizer`、`batch` 和 `loss_fn` 测试夹具运行下例。它检查诊断标志和模型外的优化器条目。梯度为零的参数不变时可以不触发任何标志。若要求特定参数必须更新，请用 `check_expectations`。

```python
from gradwitness import StepAudit


def test_first_step_updates_cleanly(model, optimizer, batch, loss_fn):
    optimizer.zero_grad()
    audit = StepAudit(model, optimizer)
    loss_fn(model(batch.x), batch.y).backward()
    with audit.track_step():
        optimizer.step()
    report = audit.last_report
    assert report is not None
    assert report["flag_counts"] == {}, audit.format_report(only_flagged=True)
    assert report["foreign_optimizer_entries"] == 0
```

## 诊断标志说明

GradWitness 按参数对象身份 `id(p)` 合并共享权重，将全部别名路径记入 `names`（如 `["encoder.embed.weight", "decoder.lm_head.weight"]`），并对每个唯一参数检测以下 7 类异常标志：

| 诊断标志 / 字段 | 触发条件 | 常见真实原因 |
| :--- | :--- | :--- |
| `missing_optimizer` | `requires_grad=True` 且 `optimizer_memberships == 0` | 在构造 `optimizer` 后才新增子模块，或构建 `param_groups` 时意外漏筛。 |
| `duplicate_optimizer_membership` | `optimizer_memberships > 1` | 参数分组过滤规则重叠，导致同一张量被重复放进多个参数组。 |
| `missing_gradient` | `requires_grad=True` 且 `p.grad is None` | 条件分支未走到该层、误调 `.detach()`，或模块输出未接入最终 `loss`。 |
| `nonfinite` | `p.grad` 或更新前后参数中出现 `NaN` / `Inf` | 梯度爆炸、除零、数值不稳定算子，或在 `scaler.unscale_()` 之前过早采样。 |
| `gradient_without_update` | `requires_grad=True`、梯度有限且非零，更新前后数值有限且完全相同（`torch.equal(before, after)`） | 参数漏进优化器、`lr == 0.0`、`GradScaler` 溢出跳过当前步，或低精度数值下溢。 |
| `frozen_parameter_changed` | `requires_grad=False` 但张量数值发生了变化 | 自定义原地操作、手写权重衰减或 EMA 逻辑误改了冻结层参数。 |
| `unmanaged_parameter_changed` | `optimizer_memberships == 0` 且张量数值发生了变化 | 被第二个优化器更新，或在 `with torch.no_grad():` 中被外部脚本手动修改。 |
| `foreign_optimizer_entries` | 顶层整数字段（`> 0` 时 `--strict` 返回退出码 `1`） | 优化器中残留了不属于当前 `model` 的孤立张量（例如替换子模块后未重建优化器）。 |

> **关于 BatchNorm 统计缓存**：即使冻结了模型参数，`running_mean`、`running_var` 和 `num_batches_tracked` 在训练态 `forward()` 中发生更新也属于正常机制。GradWitness 在 `batchnorm_buffers` 中记录 `finite`、`changed` 和 `max_abs_delta`，供人工核对。缓存变化本身不会触发诊断标志。

## CLI 与输出格式

安装后运行 `gradwitness --help` 可查看以下命令摘要。在源码目录也可以运行 `python gradwitness.py --help`。

```text
usage: gradwitness [-h] (--demo {clean,missing-layer} | --inspect JSON_FILE)
                   [-f {json,table}] [-p] [--only-flagged]
                   [--color {auto,always,never}] [--strict] [-V]
                   [--expect-update GLOB] [--expect-static GLOB]
```

- **JSON 模式（默认 `--format json`）**：输出严格符合标准的 JSON（`allow_nan=False`）。报告使用 `schema_version: 1`，启用预期检查后位于 `report` 内。完整样例见 [`examples/clean.json`](examples/clean.json) 与 [`examples/missing-layer.json`](examples/missing-layer.json)。
- **表格模式（`--pretty` / `-f table`）**：输出对齐的终端诊断表（自动遵循 `NO_COLOR` 环境变量，并在非 UTF-8 编码管道下自动降级为纯 ASCII 边框）；大模型调试时可配合 `--only-flagged` 仅展示异常参数行。
- **退出码**：违反更新预期时退出 `1`。启用 `--strict` 后，出现非空 `flag_counts` 或 `foreign_optimizer_entries > 0` 也退出 `1`。

`--inspect` 在返回成功前验证报告结构、版本和告警汇总，非法报告返回退出码 `2`。极小或极大的有限梯度在范数计算下溢/上溢时改用缩放计算；若有限张量之间的绝对差值超出 float64 表示范围，`max_abs_delta` 为 `null`，而 `finite` 与 `changed` 仍保留真实观测值。

## 适用范围与边界

- **单优化器、单步、常规 Eager 模型**：面向常规 PyTorch Eager 模式模型（`torch.nn.Module` 与 `torch.optim.Optimizer`）。观测期间参数对象身份、形状与 `dtype` 需保持不变；支持稠密梯度与稀疏梯度（`sparse_coo` 会先合并重复索引再计算范数）。
- **调试期 CPU 快照开销**：GradWitness 会将 step 前参数克隆至 CPU（`detach().cpu().clone()`）并以 `float64` / `complex128` 计算最大绝对差值，除临时差值缓冲区外，额外内存约为 1 倍模型参数量，适合用于首步自检、冒烟测试或定位疑难 Bug，不建议在生产训练的每一步常驻开启。
- **客观观测而非绝对 Bug 判决**：出现标志代表观测到了特定张量状态，未必一定是代码缺陷——例如条件路由（`MoE`）、刻意设置的 `lr = 0` 预热冻结、`GradScaler` 溢出跳过、低于 `dtype` 精度的更新被舍入、梯度累积窗口，都可能触发相应标志，需结合训练意图判读。
- **明确不覆盖的场景**：不对 `DDP`/`FSDP`、`DTensor`、分片/Meta/量化张量、`torch.compile` 编译优化器或梯度检查点内部状态做认证，不会修改模型，也不保证训练收敛质量。

## 参与开发

```bash
python -m pip install ".[dev]"
python -m unittest discover -s tests -v
ruff check gradwitness.py tests/test_gradwitness.py
```

请在 [Issues](https://github.com/llwwx/GradWitness/issues) 提供最小 PyTorch 模型、优化器构造方式、版本和无敏感数据的报告。详见[贡献指南](CONTRIBUTING.md)。

## 发布前验证

在独立环境中，从干净的仓库根目录运行。完整平台组合见 [CI 配置](.github/workflows/ci.yml)。

```bash
python -m pip install ".[dev]" build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
python -m build
python tools/check_release.py dist
```

## 开源许可

本项目采用 [Zero-Clause BSD (`0BSD`)](LICENSE) 许可证发布——等同于公有领域的极简宽松授权，可自由使用、修改与分发，甚至无需保留署名。
