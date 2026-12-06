# ComfyUI-H3-SelfLift-DualStage

MiniMax H3 双阶段渐进分辨率采样器，带显存治理。低分辨率跑前 N 步，把干净的端点一致性提升到目标分辨率，重新加噪后在高分辨率跑完剩余步数——用低采的显存预算换高采的细节。

> 基于 selflift-Avatar 的 Artifact-Aware Consistency Lift 思路重构为自包含节点包，不依赖原插件。

## 节点

| 节点 | 说明 |
|---|---|
| **H3 SelfLift 双阶段采样器（显存治理+高采加密）** | 主节点，MiniMax H3 音视频 latent，双阶段 + 显存治理 + 高采分块 |
| **H3 SelfLift 双阶段 空间锚定 (TEST)** | 增加 `spatial_anchor` / `tiling_overlap`，用于分块接缝对齐实验 |
| **H3 SelfLift 双阶段 图像采样器** | 兼容普通 rectified-flow 图像模型，无音轨 |
| **H3 SelfLift 双阶段 H3 TST** | TST（Test-Time Scaling）辅助节点 |

## 核心能力

### 双阶段采样

```
低分辨率 (lowres_scale)          目标分辨率
   ├─ 前 transition_step 步   →   一致性提升 → 重新加噪 → 剩余步数
```

- `lowres_scale` 控制低采空间缩放比
- `transition_step` 决定在第几步切换到高分辨率
- `rho` / `w_min` / `w_max` 控制提升时的插值权重曲线
- `highres_extra_steps` 可在高采追加步数，`highres_sigma_spacing` 选择追加步的 sigma 分布

### 显存治理（12GB 卡跑 20GB 权重）

三个时机自动执行：

| 时机 | 动作 |
|---|---|
| 采样前 | 软重启 aimdo 原生层，回收 VBAR 页、cast buffer、hostbuf |
| 低采→高采切换 | 无条件彻底清理，保证高采拿到连续显存块 |
| 采样结束 | 再次软重启，为下一条任务留干净的进程状态 |

关键实现（`hard_reset`）：

1. `cleanup_prefetch_queues` / `cleanup_malloc_graph` / `reset_cast_buffers`
2. 逐 patcher：`partially_unload` → `unregister_inactive_pins` → `partially_unload_ram` → 关闭 VBAR → 清除陈旧 `_v` 引用
3. `cleanup_file_reader()` —— ComfyUI 自身从不调用，这是「只有重启才行」的那块原生内存
4. 强制释放所有 `HostBuffer` 句柄，并把 `TOTAL_PINNED_MEMORY` 归零

`aimdo_headroom_gb` 让 aimdo 主动换出 VBAR 页而不是把显存吃满（默认只留 256 MB）。

`SELFLIFT_PINNED_CAP_GB`（默认 6 GiB）限制 pinned 内存总量。ComfyUI 的 `ensure_pin_budget()` 用 `virtual_memory_available()` 判断预算，pagefile 大的机器上等于没有约束；真正生效的是 `MAX_PINNED_MEMORY`，本节点会在加载时压低它。

### 高采分块

`highres_tiling_mode`：

- `spatial` —— 空间分块，按 `tiling_tiles` / `tiling_axis` 切分
- `global_stream` —— 全序列注意力 + 分块 MLP，权重流式换入
- `global` / `global_ram` —— 全序列路径，权重缓存策略不同

`highres_token_chunk` 控制 MLP 分块大小，`highres_weight_cache_gb` 控制权重缓存预算。

### 前端进度面板

<p align="center">
  <img src="docs/node-ui.png" width="500" alt="H3 SelfLift DualStage node UI with live progress panel">
</p>

节点上直接显示：

- 一采 / 二采的**总步数**与**分辨率**（进入采样立刻显示，不等第一步跑完）
- 实时 VRAM 占用与阶段耗时
- 结束后显示本次峰值并置灰

图中状态：低采 992×576 已完成 1/1，高采 1440×800 进行中，显存 1.4 / 11.9 GiB，阶段耗时 02:59。

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Rinclewoo/ComfyUI-H3-SelfLift-DualStage.git
```

重启 ComfyUI，刷新浏览器（Ctrl+F5）。

依赖：`psutil`（其余均为 ComfyUI 内置）

```bash
pip install -r requirements.txt
```

## 主要参数

| 参数 | 说明 |
|---|---|
| `low_res_model` | 低采使用的模型 |
| `high_res_model` | 高采使用的模型，留空则复用低采 |
| `transition_step` | 第几步从低采切到高采 |
| `lowres_scale` | 低采空间缩放比 |
| `rho` / `w_min` / `w_max` | 一致性提升的权重曲线 |
| `upscaler_model` | 端点提升用的放大模型 |
| `highres_tiling` | 高采分块开关 |
| `highres_extra_steps` | 高采追加步数 |
| `highres_sigma_spacing` | 追加步的 sigma 分布（`cosine` / `linear`） |
| `hard_reset` | 软重启开关，默认开 |
| `aimdo_headroom_gb` | aimdo 预留显存，默认 1.5 GiB |

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `SELFLIFT_PINNED_CAP_GB` | `6` | pinned 内存上限（GiB），`0` 表示使用 ComfyUI 原值 |

## 已知限制

- 针对 MiniMax H3 的嵌套音视频 latent 设计，其他模型需走图像采样器
- `hard_reset` 会卸载全部模型，下一轮需重新加载；在 12GB 卡 + 20GB 权重场景下这是必要的代价
- 分块模式在注意力被其他插件 override 时会退回全序列路径（日志会提示）

## License

MIT
