"""SelfLift progressive-resolution sampler nodes.

Run the first sampling steps on a spatially downscaled latent, lift the clean
endpoint to the target resolution with the training-free Artifact-Aware
Consistency Lift (arXiv:2609.02036), re-noise it at the transition sigma, and
finish the schedule at full resolution.

Two front-ends share the same engine:
- SelfLiftAvatarH3Sampler: MiniMax H3 audio-video (nested AV latents; the audio stream
  has no spatial dimensions and continues through the reused Euler boundary step).
  This is an experimental extension beyond the paper's image-model evaluation.
- H3SelfLiftDualStageImageSampler: compatible rectified-flow image models.
"""

import copy
import gc
import logging
import math
import os
import time

import torch

import comfy.k_diffusion.sampling
import comfy.model_management
import comfy.model_patcher
import comfy.model_prefetch
import comfy.model_sampling
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.utils
import latent_preview
from server import PromptServer

try:
    import comfy_aimdo.control as _aimdo_control
    import comfy_aimdo.host_buffer as _aimdo_hostbuf
    import comfy_aimdo.model_vbar as _aimdo_vbar
    _AIMDO_OK = True
except Exception:  # pragma: no cover - aimdo 缺失时全部降级
    _aimdo_control = _aimdo_hostbuf = _aimdo_vbar = None
    _AIMDO_OK = False

from . import selflift
from . import avatar_masks
from .avatar_sampling import native_mask_model
from . import h3_upscaler
from . import h3_tiling
from . import spatial_anchor as spatial_anchor_utils
from .tiling_ui import format_failure, format_plan
from . import h3_tst
from .diagnostics import log_memory

_HIGHRES_TILING_MODES = ("spatial", "global_stream", "global", "global_ram")
_GLOBAL_TILING_MODES = frozenset(("global_stream", "global", "global_ram"))

# ── pinned 内存上限覆盖（默认 6 GiB）──
# 这是唯一真正生效的止血阀。ComfyUI 有两道 pin 预算检查：
#   ensure_pin_budget()      → 用 virtual_memory_available() 判断，pagefile 有 200 GB
#                              的机器上永远返回「够用」，等于没有约束；
#   ensure_pin_registerable() → 用 TOTAL_PINNED_MEMORY + size - MAX_PINNED_MEMORY，
#                              超了才驱逐旧 pin。所以 MAX_PINNED_MEMORY 才是真上限。
# 本机 31.3 GiB 物理内存、pin 实测涨到 11.4 GiB 时进程 Private 到 35.77 GiB，
# 压到 6 GiB 后 commit 约 12 GiB + 基线 10 GiB，留 9 GiB 给系统。
# 设 0 则用 ComfyUI 原值（ram*0.40 = 12.5 GiB）。
_PINNED_CAP_GB = float(os.environ.get("SELFLIFT_PINNED_CAP_GB", "6") or 0)
if _PINNED_CAP_GB > 0:
    _cap_bytes = int(_PINNED_CAP_GB * 1024 ** 3)
    _prev_cap = getattr(comfy.model_management, "MAX_PINNED_MEMORY", -1)
    if _prev_cap < 0 or _prev_cap > _cap_bytes:
        comfy.model_management.MAX_PINNED_MEMORY = _cap_bytes
        logging.info("[H3SelfLiftDualStage] pinned 上限 %.1f -> %.1f GiB",
                     (_prev_cap / (1024 ** 3)) if _prev_cap > 0 else -1.0,
                     _PINNED_CAP_GB)


# ─────────────────────────────────────────────────────────────────────────────
# H3 SelfLift DualStage VRAM helpers
# 三个时机统一走 _dualstage_hard_reset()：采样前 / 低采→高采切换 / 采样结束。
# 不再有「显存低于阈值才清理」的开关——12GB 卡跑 20GB 权重，每一次都必须清干净。
# ─────────────────────────────────────────────────────────────────────────────

def _dualstage_release_hostbuf(patcher, label):
    """对单个 ModelPatcher 释放 DynamicVRAM 的 VBAR 页 + hostbuf pin。

    用 ComfyUI 官方 ModelPatcherDynamic.partially_unload*()，它会正确维护
    module._pins / stack 元数据；不调用 unload_all_models()，不碰 VAE/TE，
    不从 current_loaded_models 移除 patcher（下次加载会重新 pin）。
    """
    if patcher is None:
        return
    try:
        is_dyn = bool(getattr(patcher, "is_dynamic", lambda: False)())
        if not is_dyn:
            logging.debug("[H3SelfLiftDualStage] %s 非 dynamic patcher，跳过", label)
            return
        dev = patcher.load_device
        gpu_freed = 0
        ram_freed = 0
        try:
            gpu_freed = float(patcher.partially_unload(dev, 1e30) or 0)
        except Exception as exc:
            logging.warning("[H3SelfLiftDualStage] %s partially_unload 失败: %s", label, exc)
        try:
            ram_freed = float(patcher.partially_unload_ram(1e30) or 0)
        except Exception as exc:
            logging.warning("[H3SelfLiftDualStage] %s partially_unload_ram 失败: %s", label, exc)
        logging.info("[H3SelfLiftDualStage] %s hostbuf 释放: GPU %.1f MiB / RAM %.1f MiB",
                     label, gpu_freed / (1024 ** 2), ram_freed / (1024 ** 2))
    except Exception as exc:
        logging.warning("[H3SelfLiftDualStage] %s 释放流程异常: %s", label, exc)
    # hostbuf 释放只回收 host 侧（实测 GPU 常为 0-1 MiB），这里补一次显存归还，
    # 让下一次 pin/换入拿到连续空闲块。
    try:
        comfy.model_management.soft_empty_cache(force=True)
    except TypeError:
        try:
            comfy.model_management.soft_empty_cache()
        except Exception:
            pass
    except Exception:
        pass


def _dualstage_purge_vbar_state(model):
    """删掉所有指向已关闭 VBAR 的 module 级缓存。

    ModelPatcherDynamic.load() 只在 `not hasattr(m, "_v")` 时才从 VBAR 重新分配
    （model_patcher.py:2086）。所以关掉 VBAR 后必须删掉 _v，否则下一轮 forward
    会拿已释放的指针去 vbar_fault()，C 层直接 access violation
    （2026-12-05 21:05 实测：transition 关 VBAR → 高采 0.36s 后崩）。
    """
    purged = 0
    for module in model.modules():
        group = getattr(module, "_combined_linear", None)
        if group is not None:
            group._v = None
            group._v_weight = None
        for attr in ("_v", "_prefetch", "_v_block"):
            if hasattr(module, attr):
                try:
                    delattr(module, attr)
                    purged += 1
                except Exception:
                    pass
        for attr in ("_v_signature", "_v_weight", "_v_bias"):
            if hasattr(module, attr):
                try:
                    setattr(module, attr, None)
                except Exception:
                    pass
    return purged


def _dualstage_close_vbar(patcher, label):
    """彻底释放 GPU 侧 VBAR 虚拟地址空间（partially_unload 只放未 pin 页，远远不够）。

    实测：20GB 模型跑完一轮后，pre_highres 调 unload_all_models + empty_cache
    只把 free 从 1.57 拉到 2.11 GiB——因为 VBAR 里几乎全是 pinned 页。
    第二轮运行的 hostbuf_read_file_slice 拿不到连续块就 cudaErrorMemoryAllocation。
    关掉 VBAR 后下次 load() 会走 _vbar_get(create=True) 重建一块连续空间，
    但必须同时清掉 module 上的陈旧 _v，否则重建不会发生（见 _dualstage_purge_vbar_state）。
    """
    if patcher is None:
        return
    try:
        model = patcher.model
        dev = patcher.load_device
        if dev == torch.device("cpu"):
            return
        if getattr(model, "comfy_writable", False):
            # writable 模型的 pageout 回调要靠 m._v 写回权重，关掉会丢数据
            logging.info("[H3SelfLiftDualStage] %s model is writable, skip VBAR close", label)
            return
        closed = False
        purged = 0
        with comfy.model_management.cuda_device_context(dev):
            comfy.model_management.synchronize()
            try:
                comfy.model_prefetch.cleanup_prefetch_queues()
            except Exception as exc:
                logging.warning("[H3SelfLiftDualStage] %s cleanup_prefetch_queues: %s", label, exc)
            vbar = getattr(model, "dynamic_vbars", {}).pop(dev, None)
            if vbar is not None:
                vbar.close()
                closed = True
            purged = _dualstage_purge_vbar_state(model)
            for module in model.modules():
                for pin in getattr(module, "_pins", {}).values():
                    pin["dirty"] = False
        comfy.model_management.unload_model_and_clones(patcher, unload_additional_models=False)
        logging.info("[H3SelfLiftDualStage] %s VBAR closed=%s, purged %d stale refs, VRAM returned",
                     label, closed, purged)
    except Exception as exc:
        logging.warning("[H3SelfLiftDualStage] %s close VBAR failed: %s", label, exc)
    try:
        comfy.model_management.soft_empty_cache(force=True)
    except Exception:
        pass


def _dualstage_reset_pins(patcher):
    """把 dynamic_pins 里的 6 个 HostBuffer 换回 0 尺寸的新实例。

    ModelPatcherDynamic.load() 只在 hostbufs_initialized=False 时重建 HostBuffer，
    而且旧 HostBuffer 只要还被 module._pins[subset]["pin"] 的 storage 引用着
    （pin.untyped_storage()._comfy_hostbuf = hostbuf），__del__ 就不会触发，
    aimdo.dll 里那块 max_grow_size = pinned_hostbuf_size(model_size) 的地址空间
    预留就一直挂着。重启进程能回收，单靠 unload_all_models 收不掉。
    """
    model = getattr(patcher, "model", None)
    pins = getattr(model, "dynamic_pins", None)
    if not pins:
        return 0
    dropped = 0
    for dev, pin_state in list(pins.items()):
        if not isinstance(pin_state, dict):
            continue
        for subset in ("weights", "patches", "weights-loaded", "patches-loaded",
                       "weights-fast", "patches-fast"):
            entry = pin_state.get(subset)
            if not isinstance(entry, tuple) or not entry:
                continue
            try:
                hostbuf = entry[0]
                if getattr(hostbuf, "size", 0) > 0:
                    dropped += 1
                if _AIMDO_OK:
                    pin_state[subset] = (_aimdo_hostbuf.HostBuffer(0, 0, 0), [], [-1], [0], [0], {})
                else:
                    pin_state[subset] = (hostbuf, [], [-1], [0], [0], {})
            except Exception:
                pass
        try:
            pin_state["hostbufs_initialized"] = False
            pin_state["active"] = False
        except Exception:
            pass
    return dropped


def _dualstage_mem_report(label):
    """打印进程与系统内存快照，用来确认 pinned 是否在轮次间累积。

    2026-12-05 实测：31.3 GiB 物理内存的机器上，低采阶段 pin 的 hostbuf
    第一轮 9.5 GiB、第二轮 12.8 GiB（已顶到 MAX_PINNED_MEMORY = ram*0.40），
    第三轮把物理内存挤爆。WDDM 在系统内存耗尽时无法给 GPU 分配 backing store，
    cudaMalloc 就返回 cudaErrorMemoryAllocation —— 即使 nvidia-smi 显示显存空闲。
    """
    try:
        import psutil
        proc = psutil.Process()
        info = proc.memory_info()
        rss = info.rss / (1024 ** 3)
        private = float(getattr(info, "private", info.rss)) / (1024 ** 3)
        vm = psutil.virtual_memory()
        logging.info("[H3SelfLiftDualStage] %s 内存: 进程 RSS=%.2f Private=%.2f GiB | "
                     "系统 avail=%.2f/%.2f GiB",
                     label, rss, private, vm.available / (1024 ** 3), vm.total / (1024 ** 3))
    except Exception:
        pass


def _dualstage_free_hostbufs(label):
    """强制释放所有存活 HostBuffer 的原生内存。

    2026-12-05 22:41 实测：36 个实例的 size 全是 0，但进程 Private 从 12.30
    涨到 35.77 GiB（超过 31.3 GiB 物理内存）→ 第二轮 sync 直接 OOM。
    说明 hostbuf_truncate 只把 size 归零，mmap 的物理页并没 decommit；
    而 HostBuffer.__del__ 因为 pin storage 上的 _comfy_hostbuf 反向引用永不执行。
    所以必须**无条件** hostbuf_free，不能拿 size 当判据。
    """
    if not _AIMDO_OK:
        return 0, 0
    # host_buffer.lib 是 import 时从 control.lib 拷的；若 host_buffer 先于
    # control.init() 被 import，这个副本是 None。control.lib 是 global，init 后会更新。
    lib = getattr(_aimdo_hostbuf, "lib", None) or getattr(_aimdo_control, "lib", None)
    if lib is None:
        logging.warning("[H3SelfLiftDualStage] %s aimdo lib 未就绪，跳过 hostbuf 释放", label)
        return 0, 0

    def _priv_gib():
        try:
            import psutil
            info = psutil.Process().memory_info()
            return float(getattr(info, "private", info.rss)) / (1024 ** 3)
        except Exception:
            return -1.0

    before = _priv_gib()
    after = before
    count = 0
    freed = 0
    total = 0
    try:
        objs = gc.get_objects()
        # 只查实例字典，避免触发 ModelConfig 之类对象的 __getattr__ 代理告警
        for obj in objs:
            d = getattr(obj, "__dict__", None)
            if not isinstance(d, dict):
                continue
            pins = d.get("dynamic_pins")
            if not isinstance(pins, dict):
                continue
            for pin_state in pins.values():
                if isinstance(pin_state, dict):
                    pin_state["hostbufs_initialized"] = False
                    pin_state["active"] = False
        for obj in objs:
            if not isinstance(obj, _aimdo_hostbuf.HostBuffer):
                continue
            count += 1
            total += int(getattr(obj, "size", 0) or 0)
            ptr = getattr(obj, "_ptr", None)
            if ptr:
                # 等价于 HostBuffer.__del__ 的动作，但由我们主动触发
                try:
                    lib.hostbuf_free(ptr)
                    freed += 1
                except Exception:
                    pass
                obj._ptr = None
            obj.size = 0
        after = _priv_gib()
        if freed:
            # 所有 pin 都被我们 free 了，全局计数必须同步归零；否则
            # ensure_pin_registerable() 会拿虚高的 TOTAL 去驱逐，白白丢性能。
            comfy.model_management.TOTAL_PINNED_MEMORY = 0
        if count:
            logging.info("[H3SelfLiftDualStage] %s hostbuf 强制释放: %d 个实例 / %d 个句柄 / "
                         "size 合计 %.1f MiB | 进程 Private %.2f -> %.2f GiB",
                         label, count, freed, total / (1024 ** 2), before, after)
    except Exception as exc:
        logging.warning("[H3SelfLiftDualStage] %s hostbuf 强制释放失败: %s", label, exc)
    return count, total


def _dualstage_hard_reset(device, label):
    """不重启进程，把 aimdo 原生层恢复到刚启动时的状态。

    排查结论（2026-12-05）：ComfyUI 的 execution.py 在每个节点 finally 里已经调了
    cleanup_prefetch_queues / reset_cast_buffers / vbars_reset_watermark_limits，
    所以这些不是泄漏点。真正只有重启才收得掉的是下面三块：

      1. aimdo.dll 的 file-reader 暂存环 —— comfy_aimdo.host_buffer.cleanup_file_reader()
         在整个 ComfyUI 代码里从未被调用过（已 grep 全仓确认）。它持有 device 侧
         暂存区，第二轮 hostbuf_read_file_slice 拿不到 64MB 连续块就是这个。
      2. dynamic_pins 里的 6 个 HostBuffer —— 只 truncate 不销毁，地址空间预留常驻。
      3. model.dynamic_vbars 的 ModelVBAR —— 必须 close()，且要清掉 module 上的陈旧 _v。

    返回 (free_before_gb, free_after_gb)。
    """
    free_before = free_after = None
    try:
        free_before = torch.cuda.mem_get_info(device)[0] / (1024 ** 3)
    except Exception:
        pass
    _dualstage_mem_report(label + "@before")

    def step(name, fn):
        try:
            fn()
            return True
        except Exception as exc:
            logging.warning("[H3SelfLiftDualStage] %s hard_reset.%s 失败: %s", label, name, exc)
            return False

    with comfy.model_management.cuda_device_context(device):
        step("sync", comfy.model_management.synchronize)
        step("prefetch", comfy.model_prefetch.cleanup_prefetch_queues)
        step("malloc_graph", comfy.model_prefetch.cleanup_malloc_graph)
        step("cast_buffers", comfy.model_management.reset_cast_buffers)

        patchers = []
        for loaded in list(getattr(comfy.model_management, "current_loaded_models", [])):
            m = getattr(loaded, "model", None)
            if m is not None:
                patchers.append(m)
        for patcher in patchers:
            try:
                if not patcher.is_dynamic():
                    continue
            except Exception:
                continue
            step("partially_unload", lambda p=patcher: p.partially_unload(p.load_device, 1e30))
            step("unregister_pins", lambda p=patcher: p.unregister_inactive_pins(1e30))
            step("unload_ram", lambda p=patcher: p.partially_unload_ram(1e30))
            # close_vbar 统一负责：关 VBAR、清 module 上的陈旧 _v、重置 pin dirty、
            # 把 patcher 从 current_loaded_models 摘掉。writable 模型会跳过以保写回。
            step("close_vbar", lambda p=patcher: _dualstage_close_vbar(p, label + "@reset"))
            try:
                _dualstage_reset_pins(patcher)
            except Exception as exc:
                logging.warning("[H3SelfLiftDualStage] %s reset_pins: %s", label, exc)

        step("unload_all", comfy.model_management.unload_all_models)
        step("watermarks", lambda: _aimdo_vbar.vbars_reset_watermark_limits() if _AIMDO_OK else None)
        # 只有重启才收得掉的那块：aimdo.dll 内部 file-reader 暂存环
        if _AIMDO_OK:
            step("file_reader", _aimdo_hostbuf.cleanup_file_reader)

    step("gc", lambda: (gc.collect(), gc.collect()))
    step("empty_cache", lambda: comfy.model_management.soft_empty_cache(force=True))
    # pinned 物理页泄漏是「第三轮必崩」的真凶：必须在 gc 之后、模型重建之前
    # 把 HostBuffer 的原生内存真正还回去，否则每轮累积 3 GiB 直到物理内存耗尽。
    step("sync2", comfy.model_management.synchronize)
    step("free_hostbufs", lambda: _dualstage_free_hostbufs(label))
    step("gc2", gc.collect)
    _dualstage_mem_report(label + "@after")

    try:
        free_after = torch.cuda.mem_get_info(device)[0] / (1024 ** 3)
    except Exception:
        pass

    if free_before is not None and free_after is not None:
        logging.info("[H3SelfLiftDualStage] %s hard_reset 完成: free %.2f -> %.2f GiB (回收 %.2f GiB)",
                     label, free_before, free_after, free_after - free_before)
    return free_before, free_after


def _dualstage_set_headroom(gb, label):
    """抬高 aimdo 的 simple_vram_headroom，让 VBAR 提前换出而不是把显存吃满。

    comfy_aimdo.control.set_simple_vram_headroom 的语义：抬高的值在下一次 VBAR fault
    或 hooked device allocation 生效，并且只通过换出 VBAR 页来兑现。原默认值只有
    256MB，20GB 权重流式换进 12GB 卡时，aimdo 会把显存吃到几乎没有余量，
    随后任意一次 64MB device 分配就是 cudaErrorMemoryAllocation。
    """
    if not _AIMDO_OK or gb is None:
        return
    try:
        before = _aimdo_control.get_simple_vram_headroom() / (1024 ** 3)
    except Exception:
        before = None
    try:
        _aimdo_control.set_simple_vram_headroom(int(float(gb) * (1024 ** 3)))
        after = _aimdo_control.get_simple_vram_headroom() / (1024 ** 3)
        logging.info("[H3SelfLiftDualStage] %s aimdo headroom %.2f -> %.2f GiB",
                     label, before if before is not None else -1.0, after)
    except Exception as exc:
        logging.warning("[H3SelfLiftDualStage] %s 设置 headroom 失败: %s", label, exc)


def _dualstage_progress_sender(unique_id, device):
    """构造 (stage, step, total, **extra) -> None 的进度推送器；不可用时返回 None。

    每步顺带采一次显存快照（mem_get_info 无同步开销），前端画成进度条。
    extra 可带 res（分辨率）、elapsed（阶段已用秒数）等附加字段。
    """
    server = getattr(PromptServer, "instance", None)
    if unique_id is None or server is None or server.client_id is None:
        return None

    def send(stage, step, total, **extra):
        payload = {"node_id": str(unique_id), "stage": str(stage),
                   "step": int(step), "total": int(total)}
        # 显存只在采样进行中上报：运行结束后再量没有意义（进程已崩或已被卸载），
        # 会让面板停在 11.9/11.9 满格红色，误导判断。
        if stage in ("low", "lift", "high"):
            try:
                free_b, total_b = torch.cuda.mem_get_info(torch.device(device))
                payload["used_gib"] = round((total_b - free_b) / (1024 ** 3), 2)
                payload["total_gib"] = round(total_b / (1024 ** 3), 2)
            except Exception:
                pass
        for key, value in extra.items():
            if value is not None:
                payload[key] = value
        server.send_sync("selflift-avatar-progress", payload, server.client_id)

    return send


def _dualstage_refine_high_sigmas(sigmas, transition_step, extra_steps, spacing="cosine"):
    """只在高采段 sigmas[transition_step:] 插值加密 extra_steps 步。

    低采段 sigmas[:transition_step] 完全不动 → transition_step 索引稳定；
    total_steps = len(sigmas)-1 由调用方自动重算，callback 校验自动适配。
    不依赖任何绝对 sigma 阈值（避开 pi-Flow 大量级下 227 的 start_at_sigma 失效）。
    """
    if extra_steps <= 0 or sigmas.numel() < 3 or transition_step >= sigmas.numel() - 1:
        return sigmas
    head = sigmas[:transition_step]
    tail = sigmas[transition_step:]
    a = float(tail[0].item())
    b = float(tail[-1].item())
    new_len = int(tail.numel()) + int(extra_steps)
    t = torch.linspace(0.0, 1.0, steps=new_len, device=sigmas.device, dtype=sigmas.dtype)
    if spacing == "cosine":
        factor = (1.0 - torch.cos(t * math.pi)) / 2.0
    elif spacing == "exponential":
        alpha = 3.0
        factor = (torch.exp(t * alpha) - 1.0) / (math.exp(alpha) - 1.0)
    else:
        factor = t
    new_tail = a + (b - a) * factor
    if b == 0.0:
        new_tail[-1] = 0.0  # 保留唯一收敛点
    refined = torch.cat([head, new_tail])
    logging.info("[H3SelfLiftDualStage] 高采加密 +%d 步: tail %d→%d, sigma %.4f→%.4f, spacing=%s",
                 extra_steps, tail.numel(), new_len, a, b, spacing)
    return refined


def _global_tiled_model(model, chunk_size, mode, weight_cache_gb):
    """Build the full-sequence H3 memory-saving wrapper.

    Imported lazily so the existing spatial path still loads on installations
    without the optional comfy_kitchen/native-sparse dependencies.
    """
    try:
        from . import h3_global_tiling
    except Exception as exc:
        raise RuntimeError(
            "selflift-Avatar: global high-resolution mode is unavailable; "
            "check ComfyUI/native sparse dependencies"
        ) from exc
    return h3_global_tiling.tiled_model(
        model, chunk_size,
        use_ram=mode == "global_ram",
        use_stream=mode == "global_stream",
        weight_cache_gb=weight_cache_gb,
    )


class _StageTimer:
    def __init__(self, stage, device, resolution=None, pixel_scale=1):
        self.stage = stage
        self.resolution = resolution
        self.pixel_scale = pixel_scale
        self.device = torch.device(device)
        self.synchronize = os.environ.get("SELFLIFT_AVATAR_TIMING_SYNC", "0") == "1" and self.device.type == "cuda"
        self.started = self.previous = self._now()
        timing_mode = "CUDA-synchronized wall time" if self.synchronize else "wall time; no forced CUDA sync"
        suffix = ""
        if resolution is not None:
            pixels = tuple(int(value * self.pixel_scale) for value in resolution)
            suffix = f" latent={resolution} pixels={pixels}"
        logging.info("[selflift-Avatar timing] %s start (%s)%s", stage, timing_mode, suffix)

    def _now(self):
        if self.synchronize:
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def mark(self, label):
        current = self._now()
        logging.info("[selflift-Avatar timing] %s %s: %.3fs", self.stage, label, current - self.previous)
        self.previous = current

    def finish(self):
        current = self._now()
        logging.info("[selflift-Avatar timing] %s total: %.3fs; after last mark: %.3fs",
                     self.stage, current - self.started, current - self.previous)


def _upscaler_input():
    models = ["none"] + h3_upscaler.list_upscaler_models()
    h3_models = [name for name in models[1:] if "h3" in name.lower()]
    default = h3_models[0] if h3_models else "none"
    return (models, {"default": default,
                     "tooltip": "External H3 latent upscaler (models/latent_upscale_models). The first detected H3 model is selected by default; 'none' uses nearest-neighbor lifting."})


def _streams(samples):
    if samples.is_nested:
        return list(samples.unbind()), True
    return [samples], False


def _pack(streams, nested):
    if nested:
        return comfy.nested_tensor.NestedTensor(streams)
    return streams[0]


def _validate_sampling(model_sampling, sampler):
    if not isinstance(model_sampling, comfy.model_sampling.CONST):
        raise ValueError("SelfLift requires a rectified-flow model")
    if not isinstance(sampler, comfy.samplers.KSAMPLER) or sampler.sampler_function is not comfy.k_diffusion.sampling.sample_euler:
        raise ValueError("SelfLift requires the standard Euler sampler")
    if sampler.extra_options.get("s_churn", 0.0) != 0.0:
        raise ValueError("SelfLift requires Euler with s_churn=0")


def _validate_schedule(sigmas, transition_step):
    if sigmas.ndim != 1 or not sigmas.is_floating_point():
        raise ValueError("selflift-Avatar: sigmas must be a one-dimensional floating-point tensor")
    if not torch.isfinite(sigmas).all() or (sigmas < 0).any():
        raise ValueError("selflift-Avatar: sigmas must be finite and nonnegative")
    if sigmas.numel() < 2:
        return
    if not isinstance(transition_step, int) or not 1 <= transition_step <= sigmas.numel() - 2:
        raise ValueError(f"selflift-Avatar: transition_step {transition_step} out of range for {sigmas.numel() - 1} steps")
    if (sigmas[1:] > sigmas[:-1]).any():
        raise ValueError("selflift-Avatar: sigmas must be non-increasing")
    if (sigmas[:-1] <= 0).any():
        raise ValueError("selflift-Avatar: only the final sigma may be zero")
    if sigmas[transition_step] >= 1:
        raise ValueError("selflift-Avatar: the high-resolution starting sigma must be less than 1")


def _validate_latent_input(latent_image):
    streams, _ = _streams(latent_image["samples"])
    if not streams or streams[0].ndim not in (4, 5):
        raise ValueError("selflift-Avatar: expected an image or video latent")
    for stream in streams:
        if stream.ndim == 0 or any(size == 0 for size in stream.shape) or stream.shape[0] != streams[0].shape[0]:
            raise ValueError("selflift-Avatar: latent streams must be nonempty with matching batches")
    return avatar_masks.normalize_masks(latent_image.get("noise_mask"), streams)


def _euler_step(state, denoised, sigma, sigma_next):
    step = ((sigma_next - sigma) / sigma).to(device=state.device, dtype=state.dtype)
    return state + (state - denoised.to(state)) * step


def _resize_keyframes(cond, h, w):
    """Keyframe cond latents share the generation grid; resize them to the low-res one."""
    out = []
    for tensor, d in cond:
        kfs = d.get("minimax_keyframes")
        if kfs is None:
            out.append((tensor, d))
            continue
        d = d.copy()
        resized = []
        for kf in kfs:
            kf = dict(kf)
            lat = kf.get("latent")
            if lat is not None and (lat.shape[-2] != h or lat.shape[-1] != w):
                if lat.ndim == 5:
                    # spatial-only resize per frame; never interpolates across time
                    batch, channels, frames = lat.shape[:3]
                    resized_latent = torch.nn.functional.interpolate(
                        lat.float().permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, lat.shape[-2], lat.shape[-1]),
                        size=(h, w), mode="bilinear", align_corners=False
                    )
                    resized_latent = resized_latent.reshape(batch, frames, channels, h, w).permute(0, 2, 1, 3, 4)
                else:
                    resized_latent = torch.nn.functional.interpolate(
                        lat.float(), size=(h, w), mode="bilinear", align_corners=False
                    )
                # per-channel, per-frame mean match: fixes bilinear's color drift without
                # restoring variance the low-res grid cannot represent
                source_mean = lat.float().mean(dim=(-2, -1), keepdim=True)
                resized_mean = resized_latent.mean(dim=(-2, -1), keepdim=True)
                kf["latent"] = (resized_latent + (source_mean - resized_mean)).to(lat)
            resized.append(kf)
        d["minimax_keyframes"] = resized
        out.append((tensor, d))
    return out


def _debug_dump(vae, latents):
    """Decode transition intermediates to PNGs when SELFLIFT_AVATAR_DEBUG=1."""
    if os.environ.get("SELFLIFT_AVATAR_DEBUG", "0") != "1":
        return
    out_dir = os.path.join(os.path.dirname(__file__), "debug")
    os.makedirs(out_dir, exist_ok=True)
    logging.warning("selflift-Avatar: debug decoding enabled; intermediate video decodes can substantially increase time and memory")
    from PIL import Image
    for name, lat in latents.items():
        if lat is None:
            continue
        img = vae.decode(lat)
        if img.ndim == 5:
            img = img.reshape(-1, img.shape[-3], img.shape[-2], img.shape[-1])
        frame = (img[0].float().cpu().numpy().clip(0.0, 1.0) * 255).round().astype("uint8")
        Image.fromarray(frame).save(os.path.join(out_dir, name + ".png"))


def progressive_sample(low_res_model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
                       transition_step, lowres_scale, rho, w_min, w_max, latent_upsample, latent_lifter=None,
                       highres_tiling=False, high_res_model=None, tiling_mode="auto", tiling_tiles=2,
                       tiling_axis="auto", on_tiling_plan=None,
                       highres_tiling_mode="spatial", highres_token_chunk=4096,
                       highres_weight_cache_gb=4.0, spatial_anchor_mode="off",
                       tiling_overlap=None, diagnostics_out=None,
                       highres_extra_steps=0, highres_sigma_spacing="cosine",
                       on_progress=None):
    # H3SelfLiftDualStage: 高采加密必须在校验前做（低采段不变，transition_step 索引稳定）
    if highres_extra_steps > 0:
        sigmas = _dualstage_refine_high_sigmas(sigmas, transition_step, highres_extra_steps,
                                            highres_sigma_spacing)
    _validate_schedule(sigmas, transition_step)
    if sigmas.numel() < 2:
        return latent_image
    if not 0.25 <= lowres_scale <= 1.0:
        raise ValueError("selflift-Avatar: lowres_scale must be between 0.25 and 1")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("selflift-Avatar: rho must be between 0 and 1")
    if not 0.0 <= w_min <= w_max <= 1.0:
        raise ValueError("selflift-Avatar: weights must satisfy 0 <= w_min <= w_max <= 1")
    noise_masks = _validate_latent_input(latent_image)
    global_tiling = (highres_tiling and isinstance(highres_tiling_mode, str)
                     and highres_tiling_mode in _GLOBAL_TILING_MODES)
    if spatial_anchor_mode not in ("off", "lowres_global"):
        raise ValueError(
            "selflift-Avatar: spatial_anchor_mode must be 'off' or 'lowres_global'"
        )
    use_lowres_anchor = (highres_tiling and highres_tiling_mode == "spatial"
                         and spatial_anchor_mode == "lowres_global")
    content_state = h3_tiling.SpatialContentState() if use_lowres_anchor else None
    if spatial_anchor_mode != "off" and not use_lowres_anchor:
        logging.warning(
            "selflift-Avatar: spatial_anchor_mode is only applied in spatial tiling; "
            "ignoring it for highres_tiling_mode=%s", highres_tiling_mode
        )
    if highres_tiling:
        if highres_tiling_mode not in _HIGHRES_TILING_MODES:
            raise ValueError(
                f"selflift-Avatar: unknown highres_tiling_mode {highres_tiling_mode!r}; "
                f"expected one of {_HIGHRES_TILING_MODES}"
            )
        if highres_tiling_mode == "spatial":
            h3_tiling.validate_options(tiling_mode, tiling_tiles, tiling_axis)
            avatar_masks.validate_tiling_masks(noise_masks)
            if noise_masks is not None:
                logging.info("[selflift-Avatar tiling] video=generate, audio=fully preserved; full audio conditioning on every spatial tile")
        else:
            if not isinstance(highres_token_chunk, int) or not 128 <= highres_token_chunk <= 16384:
                raise ValueError("selflift-Avatar: highres_token_chunk must be an integer from 128 to 16384")
            if not 0.0 <= float(highres_weight_cache_gb) <= 64.0:
                raise ValueError("selflift-Avatar: highres_weight_cache_gb must be between 0 and 64")
            # Global modes keep the packed sequence intact, so arbitrary video/audio
            # masks remain valid: no spatial crop or tile-local mask transform is needed.
            logging.info("[selflift-Avatar global] mode=%s token_chunk=%d weight_cache=%.2f GiB; "
                         "full-sequence video/audio masks enabled",
                         highres_tiling_mode, highres_token_chunk, highres_weight_cache_gb)

    model = low_res_model
    model_sampling = model.get_model_object("model_sampling")
    _validate_sampling(model_sampling, sampler)

    streams, nested = _streams(comfy.sample.fix_empty_latent_channels(
        model, latent_image["samples"], latent_image.get("downscale_ratio_spacial", None),
        latent_image.get("downscale_ratio_temporal", None)))
    hires_base = high_res_model if high_res_model is not None else model
    _validate_sampling(hires_base.get_model_object("model_sampling"), sampler)
    if highres_tiling and highres_tiling_mode == "spatial":
        high_model = h3_tiling.tiled_model(hires_base, [tuple(stream.shape) for stream in streams],
                                           mode=tiling_mode, tiles=tiling_tiles, axis=tiling_axis,
                                           on_plan=on_tiling_plan, overlap=tiling_overlap,
                                           content_state=content_state)
    elif global_tiling:
        high_model = _global_tiled_model(
            hires_base, highres_token_chunk, highres_tiling_mode, highres_weight_cache_gb
        )
        if on_tiling_plan is not None:
            plan = {
                "kind": "global",
                "mode": highres_tiling_mode,
                "token_chunk": int(highres_token_chunk),
                "weight_cache_gb": float(highres_weight_cache_gb),
                "full_sequence": True,
            }
            fallback = getattr(high_model, "_selflift_global_fallback", None)
            if fallback:
                plan["fallback"] = str(fallback)
            on_tiling_plan(plan)
    else:
        high_model = hires_base
    video = streams[0].ndim == 5
    if video:
        b, c, t, H, W = streams[0].shape
    else:
        b, c, H, W = streams[0].shape
        t = None
    h = max(2, round(H * lowres_scale / 2) * 2)
    w = max(2, round(W * lowres_scale / 2) * 2)
    low_shape = (b, c, t, h, w) if video else (b, c, h, w)
    logging.info("[selflift-Avatar plan] low_latent=%s target_latent=%s spatial_lift=(%.4f, %.4f) "
                 "low_nfe=%d high_nfe=%d sigma_prediction=%.8g sigma_resume=%.8g "
                 "rho=%.4f weights=(%.4f, %.4f) direct_lift=%s pixel_anchor=%s cfg=%.4f mask=%s hires_model=%s",
                 low_shape, tuple(streams[0].shape), H / h, W / w,
                 transition_step, sigmas.numel() - 1 - transition_step,
                 sigmas[transition_step - 1].item(), sigmas[transition_step].item(),
                 rho, w_min, w_max,
                 "skipped" if rho == 1.0 and w_min == 1.0 else "external" if latent_lifter is not None else latent_upsample,
                 rho > 0.0 and w_max > 0.0, cfg,
                 "none" if noise_masks is None else str([tuple(m.shape) for m in noise_masks]),
                 "custom" if hires_base is not model else "same")

    device = comfy.model_management.intermediate_device()
    source_video = streams[0].to(device)
    audio_streams = [s.to(device) for s in streams[1:]]

    if video:
        low_video = torch.nn.functional.interpolate(
            source_video.float(), size=(t, h, w), mode="trilinear", align_corners=False
        ).to(dtype=source_video.dtype)
    else:
        low_video = torch.nn.functional.interpolate(
            source_video.float(), size=(h, w), mode="bilinear", align_corners=False
        ).to(dtype=source_video.dtype)
    m_full = m_low = None
    low_masks = None
    if noise_masks is not None:
        m_full = noise_masks[0]
        m_low = avatar_masks.resize_spatial(m_full, (h, w))
        low_masks = [m_low] + noise_masks[1:]
    video_anchor = source_video
    low_latent = _pack([low_video] + audio_streams, nested)
    low_model = native_mask_model(model, [low_video] + audio_streams, low_masks, nested)
    high_model = native_mask_model(high_model, [video_anchor] + audio_streams, noise_masks, nested)
    del source_video, low_video
    del streams
    noise_low = comfy.sample.prepare_noise(low_latent, seed, latent_image.get("batch_index", None))

    total_steps = sigmas.shape[-1] - 1
    callback = latent_preview.prepare_callback(model, total_steps)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    if video:  # keyframe cond latents share the generation grid on MiniMax H3
        positive_low = _resize_keyframes(positive, h, w)
        negative_low = _resize_keyframes(negative, h, w)
    else:
        positive_low, negative_low = positive, negative

    transition = {}
    low_evaluations = 0

    stage_started = {}

    def _progress(stage, step, total, **extra):
        """UI 进度推送；任何异常都不能影响采样。"""
        if on_progress is None:
            return
        try:
            now = time.perf_counter()
            if stage not in stage_started:
                stage_started[stage] = now
            extra.setdefault("elapsed", round(now - stage_started[stage], 1))
            on_progress(stage, step, total, **extra)
        except Exception:
            pass

    def callback_low(step, x0, x, total):
        nonlocal low_evaluations
        step = low_evaluations
        low_evaluations += 1
        if low_evaluations > transition_step:
            raise RuntimeError("selflift-Avatar: too many low-resolution callbacks for the Euler schedule")
        if step == transition_step - 1:
            transition["state"] = x
            transition["x0"] = x0
        # Preview decoders expect the target grid.  Decode a temporary lifted
        # preview while keeping the sampler state at its true low resolution.
        preview_x0 = x0
        if video:
            preview_streams, preview_nested = _streams(x0)
            preview_video = torch.nn.functional.interpolate(
                preview_streams[0].float(), size=(t, H, W), mode="trilinear", align_corners=False
            ).to(preview_streams[0].dtype)
            preview_x0 = _pack([preview_video] + preview_streams[1:], preview_nested)
            del preview_video, preview_streams
        elif x0.ndim == 4:
            preview_x0 = torch.nn.functional.interpolate(
                x0.float(), size=(H, W), mode="bilinear", align_corners=False
            ).to(x0.dtype)
        result = callback(step, preview_x0, preview_x0, total_steps)
        del preview_x0
        low_timer.mark(f"step {step + 1}/{transition_step}" + (" (includes setup)" if step == 0 else ""))
        _progress("low", step + 1, transition_step, res=low_res)
        return result

    # The final low-resolution model evaluation is the Eq. 3 prediction. Its Euler
    # update is discarded and rebuilt after the resolution transition, preserving NFE.
    resolution_scale = (getattr(model.get_model_object("latent_format"), "spacial_downscale_ratio", 1)
                        if video else getattr(model.get_model_object("latent_format"), "spacial_downscale_ratio", 1))
    low_res = "{}x{}".format(int(h * resolution_scale), int(w * resolution_scale))
    high_res = "{}x{}".format(int(H * resolution_scale), int(W * resolution_scale))
    high_total = max(0, total_steps - transition_step)
    low_timer = _StageTimer("low_resolution", low_model.load_device, (h, w), resolution_scale)
    log_memory("low_resolution start", low_model.load_device)
    # 采样开始前就把两段的步数和分辨率推给前端：一采一步可能跑 4 分钟，
    # 等第一步回调才显示的话面板会一直空着（用户反馈"进度展示不及时"）。
    _progress("init", 0, 0, low_total=transition_step, high_total=high_total,
              low_res=low_res, high_res=high_res)
    _progress("low", 0, transition_step, res=low_res)
    comfy.samplers.sample(low_model, noise_low, positive_low, negative_low, cfg, low_model.load_device,
                          sampler, sigmas[:transition_step + 1], low_model.model_options,
                          latent_image=low_latent, callback=callback_low,
                          disable_pbar=disable_pbar, seed=seed)
    if low_evaluations != transition_step:
        raise RuntimeError(f"selflift-Avatar: expected {transition_step} low-resolution callbacks, received {low_evaluations}; check sampler wrappers")
    low_timer.finish()
    log_memory("low_resolution end", model.load_device)
    transition_timer = _StageTimer("transition", model.load_device, (H, W), resolution_scale)
    _progress("lift", 0, 1, res=f"{low_res} -> {high_res}")
    low_streams, nested = _streams(transition.pop("state"))
    x0_streams, _ = _streams(transition.pop("x0"))
    sigma_k = sigmas[transition_step - 1]
    sigma_next = sigmas[transition_step]
    auxiliary_next = [_euler_step(state.to(device), denoised.to(device), sigma_k, sigma_next)
                      for state, denoised in zip(low_streams[1:], x0_streams[1:])]
    latent_format = model.get_model_object("latent_format")
    z0_low_vae = latent_format.process_out(x0_streams[0].float()).to(device)
    # Keep the aligned low-resolution endpoint as an optional global H3
    # reference. This is only consumed by the experimental spatial-anchor
    # node, so the original spatial path remains unchanged.
    lowres_anchor = z0_low_vae.detach().clone() if use_lowres_anchor else None
    if content_state is not None and lowres_anchor is not None:
        content_state.set_from_video(lowres_anchor)
        logging.info(
            "[selflift-Avatar content-aware split] scored low-resolution context "
            "%s; cuts will avoid high-gradient rows/columns",
            tuple(lowres_anchor.shape),
        )
    del low_latent, noise_low, low_streams, x0_streams, positive_low, negative_low
    transition_timer.mark("prepare_endpoint")
    log_memory("transition endpoint_ready", model.load_device)

    # Artifact-Aware Consistency Lift (Eqs. 4-9); skip branches the weights discard
    need_pix = rho > 0.0 and w_max > 0.0
    need_lat = not (rho >= 1.0 and w_min >= 1.0 and w_max >= 1.0)
    z_lat_vae, z_pix_vae = selflift.paired_lifts(
        z0_low_vae, vae, (H, W), latent_upsample, latent_lifter,
        need_lat=need_lat, need_pix=need_pix)
    transition_timer.mark("paired_lifts")
    log_memory("transition lifts_ready", model.load_device)
    z_lat = latent_format.process_in(z_lat_vae) if z_lat_vae is not None else None
    z_pix = latent_format.process_in(z_pix_vae) if z_pix_vae is not None else None
    z0_high = selflift.artifact_aware_consistency_lift(z_lat, z_pix, rho, w_min, w_max, mask=m_full)
    if m_full is not None:
        # restore the keep-region with the true original instead of any lifted estimate
        m_cast = m_full.to(device=z0_high.device, dtype=z0_high.dtype)
        clean_anchor = latent_format.process_in(video_anchor.to(z0_high))
        z0_high = z0_high * m_cast + clean_anchor * (1.0 - m_cast)
    if os.environ.get("SELFLIFT_AVATAR_DEBUG", "0") == "1":
        _debug_dump(vae, {
            "z0_low": z0_low_vae,
            "z_lat": z_lat_vae,
            "z_pix": z_pix_vae,
            "z0_high": latent_format.process_out(z0_high),
        })
    z0_high = z0_high.to(device)
    del z0_low_vae, z_lat_vae, z_pix_vae, z_lat, z_pix
    transition_timer.mark("correction_and_debug")
    log_memory("transition correction_ready", model.load_device)

    # Re-noise the corrected video/image endpoint at the sigma of the reused model
    # evaluation, then complete that Euler interval without another denoiser call.
    video_noise = comfy.sample.prepare_noise(z0_high, (seed + 1) % (1 << 64),
                                             latent_image.get("batch_index", None)).to(z0_high)
    video_state = model_sampling.noise_scaling(sigma_k, video_noise, z0_high)
    next_streams = [_euler_step(video_state, z0_high, sigma_k, sigma_next)] + auxiliary_next
    del z0_high, video_noise, video_state, auxiliary_next
    resume_streams = [model_sampling.inverse_noise_scaling(sigma_next, s) for s in next_streams]
    resume_latent = model.model.process_latent_out(_pack(resume_streams, nested))
    resume_noise = _pack([torch.zeros_like(s) for s in resume_streams], nested)
    del next_streams, resume_streams
    transition_timer.mark("renoise")
    transition_timer.finish()
    _progress("lift", 1, 1, res=f"{low_res} -> {high_res}")
    log_memory("transition end / high_resolution start", model.load_device)
    # 双阶段时机②: 低采已完成，进入高采前做一次软重启。
    # partially_unload + unload_all_models 只把 free 从 1.57 拉到 2.14 GiB——9.7 GiB 全被
    # VBAR pinned 页钉住，高采第一片 64MB H2D 就 cudaErrorMemoryAllocation。
    # 这里无条件执行（不再看阈值）：高采要 8-9 GiB 激活 + 权重换入窗口，
    # 此时 VAE 已用完（z0_high 算完），任何残留都会让第二段崩。
    _dualstage_hard_reset(model.load_device, "pre_highres")

    high_evaluations = 0

    def callback_high(step, x0, x, total):
        nonlocal high_evaluations
        step = high_evaluations
        high_evaluations += 1
        if high_evaluations > total_steps - transition_step:
            raise RuntimeError("selflift-Avatar: too many high-resolution callbacks for the Euler schedule")
        result = callback(step + transition_step, x0, x, total_steps)
        high_timer.mark(f"step {step + 1}/{total_steps - transition_step}" + (" (includes setup)" if step == 0 else ""))
        _progress("high", step + 1, total_steps - transition_step, res=high_res)
        return result

    high_timer = _StageTimer("high_resolution", high_model.load_device, (H, W), resolution_scale)
    positive_high = positive
    if lowres_anchor is not None:
        positive_high = spatial_anchor_utils.append_global_video_reference(positive, lowres_anchor)
        logging.info(
            "[selflift-Avatar spatial anchor] appended aligned low-resolution video "
            "latent %s as an uncropped global reference for every spatial tile",
            tuple(lowres_anchor.shape),
        )
    if highres_tiling:
        if highres_tiling_mode == "spatial":
            logging.info("[selflift-Avatar plan] high-resolution tiling enabled; mode=%s axis=%s", tiling_mode, tiling_axis)
        else:
            logging.info("[selflift-Avatar plan] high-resolution global context enabled; mode=%s token_chunk=%d "
                         "weight_cache=%.2f GiB; masks remain full-sequence",
                         highres_tiling_mode, highres_token_chunk, highres_weight_cache_gb)
    _progress("high", 0, high_total, res=high_res)
    out = comfy.samplers.sample(high_model, resume_noise, positive_high, negative, cfg, high_model.load_device,
                                sampler, sigmas[transition_step:], high_model.model_options,
                                latent_image=resume_latent, callback=callback_high,
                                disable_pbar=disable_pbar, seed=seed)
    del resume_latent, resume_noise, lowres_anchor, positive_high
    if high_evaluations != total_steps - transition_step:
        raise RuntimeError(f"selflift-Avatar: expected {total_steps - transition_step} high-resolution callbacks, received {high_evaluations}; check sampler wrappers")

    result = latent_image.copy()
    if noise_masks is not None:
        # Only exact keep-regions are restored here; do not blend soft masks twice.
        out_streams, _ = _streams(out)
        out = _pack(avatar_masks.restore_kept(
            out_streams, [video_anchor] + audio_streams, noise_masks), nested)
    result["samples"] = out.to(device=comfy.model_management.intermediate_device(),
                                dtype=comfy.model_management.intermediate_dtype())
    high_timer.finish()
    log_memory("high_resolution end", model.load_device)
    # 双阶段时机③ 的完整清理放在节点 finally 的 post_run hard_reset 里，
    # 这里只做一次轻量释放，避免高采结束时 pinned 页继续钉住显存。
    _dualstage_release_hostbuf(high_model, "high_res@done")
    _dualstage_release_hostbuf(model, "low_res@done")
    if diagnostics_out is not None and content_state is not None:
        diagnostics_out.update({
            "axis": "H" if content_state.axis == 3 else "W",
            "length": content_state.length,
            "image_shape": content_state.image_shape,
            "regions": content_state.regions,
            "seams": list(content_state.seam_metrics),
        })
    return result


class H3SelfLiftDualStageSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "low_res_model": ("MODEL", {"tooltip": "Low-resolution model used for the first transition_step evaluations. Also used for the high-resolution stage when high_res_model is disconnected."}),
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "vae": ("VAE", {"tooltip": "Video VAE used for the pixel re-encode anchor at the resolution transition."}),
            "latent_image": ("LATENT", {"tooltip": "Target-resolution H3 AV latent defining size and duration. Experimental: accepts existing latents, Tensor masks and H3 NestedTensor video/audio masks. 0 keeps content; 1 generates. Spatial tiling requires video=1 everywhere and audio=0 everywhere; global modes keep full-sequence masks unchanged."}),
            "sampler": ("SAMPLER", {"tooltip": "Standard Euler only; SelfLift reuses its transition-step prediction to keep the original NFE count."}),
            "sigmas": ("SIGMAS",),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "transition_step": ("INT", {"default": 6, "min": 1, "max": 10000, "tooltip": "Number of low-resolution denoiser evaluations. The paper uses 6 of 8 NFEs for its 8-step image model; H3 requires independent validation."}),
            "lowres_scale": ("FLOAT", {"default": 0.5, "min": 0.25, "max": 1.0, "step": 0.05, "tooltip": "Spatial scale of the low-resolution prefix (paper: 0.5)."}),
            "rho": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Fraction of highest-risk spatiotemporal locations corrected toward the pixel-VAE anchor. The H3 default 0 uses only the external latent upscaler and skips the VAE round trip. For SelfLift-zero with upscaler_model=none, start near 0.6."}),
            "w_min": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Correction-strength floor. H3's widespread nearest-lift error can require 1.0; 0.5 is the paper's image-model setting."}),
            "w_max": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Correction-strength ceiling. Keep at 1.0 for the H3 SelfLift-zero diagnostic."}),
            "upscaler_model": _upscaler_input(),
        }, "optional": {
            "high_res_model": ("MODEL", {"tooltip": "高分辨率阶段模型 / High-resolution model. Used after the resolution lift. If disconnected, uses low_res_model. Both stages must use compatible architecture, latent format, sampling parameterization, VAE and conditioning."}),
            "highres_tiling": ("BOOLEAN", {"default": False, "label_on": "高分辨率省显存：开启", "label_off": "高分辨率省显存：关闭", "tooltip": "Experimental high-resolution memory saving. Choose Spatial for crop tiles, or Global stream/Global for full-sequence chunking that preserves cross-tile attention context. Spatial supports only video=1 everywhere / audio=0 everywhere; global modes keep arbitrary full-sequence masks."}),
            "tiling_mode": (["auto", "manual"], {"default": "auto", "tooltip": "Spatial mode only. auto 自动: choose 1–8 tiles using memory estimates. manual 手动: use tiling_tiles, no automatic increase."}),
            "tiling_tiles": ([2, 4, 6, 8], {"default": 2, "tooltip": "Spatial mode only. Manual tiles: 2, 4, 6, 8. Ignored in auto mode. Small dimensions can reduce the effective count."}),
            "tiling_axis": (["auto", "width", "height"], {"default": "auto", "tooltip": "Spatial mode only. auto = longer patch-grid side; width = left/right strips; height = top/bottom strips; audio/time are not split."}),
            "highres_tiling_mode": (["spatial", "global_stream", "global", "global_ram"], {"default": "spatial", "tooltip": "Memory-saving strategy. spatial: crop tiles with an automatic full-frame low-resolution anchor, content-aware cuts and seam diagnostics. global_stream: full-sequence context, GPU head groups, requires native SLA/sol-attn (VSA not adapted). global: full-sequence dense-compatible path; higher VRAM. global_ram: full-sequence host-RAM staging; slower. Global modes preserve the complete video/audio mask on the packed sequence."}),
            "highres_extra_steps": ("INT", {"default": 0, "min": 0, "max": 15, "step": 1,
                                            "tooltip": "双阶段: 仅在高采段 sigmas[transition_step:] 用 cosine 插值额外加密的步数。0=不加密。低采段与 transition_step 不变。"}),
            "highres_sigma_spacing": (["cosine", "linear", "exponential"], {"default": "cosine",
                                                                            "tooltip": "双阶段: 高采加密的插值曲线；cosine 趋近 0 时更密。"}),
            "highres_token_chunk": ("INT", {"default": 4096, "min": 128, "max": 16384, "step": 128, "tooltip": "Global modes only. Tokens per projection/feed-forward batch. Smaller batches usually save intermediate VRAM but add overhead. This is not a spatial tile or attention window."}),
            "highres_weight_cache_gb": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 64.0, "step": 0.5, "tooltip": "Global stream only. Resident DynamicVRAM weight-cache budget in GiB. Not total VRAM or system RAM. 0 keeps the automatic policy; it does not disable caching."}),
            # ── 双阶段显存交接（软重启 + aimdo 余量）──
            # 新增参数一律追加在 optional 末尾：旧工作流的 widgets_values 是按位置存的数组
            "hard_reset": ("BOOLEAN", {"default": True, "label_on": "on", "label_off": "off",
                                       "tooltip": "Soft restart of the aimdo native layer without restarting ComfyUI. Releases the three things only a process restart used to reclaim: the aimdo.dll file-reader staging ring (cleanup_file_reader is never called anywhere in ComfyUI), the 6 HostBuffers in model.dynamic_pins, and the ModelVBARs. Runs before sampling, at the low-to-high switch, and after the run finishes."}),
            "aimdo_headroom_gb": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 8.0, "step": 0.25,
                                            "tooltip": "VRAM (GiB) aimdo must keep free by evicting VBAR pages. Default is only 256 MB, so aimdo fills the card and the next 64 MB device allocation fails with cudaErrorMemoryAllocation. 1.5 GiB is a good value on a 12 GB card. 0 leaves aimdo at its own default."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "H3/SelfLift-DualStage"

    def sample(self, low_res_model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
               transition_step, lowres_scale, rho, w_min, w_max, upscaler_model, high_res_model=None, highres_tiling=False,
               tiling_mode="auto", tiling_tiles=2, tiling_axis="auto",
               highres_tiling_mode="spatial", highres_token_chunk=4096,
               highres_weight_cache_gb=4.0, unique_id=None,
               highres_extra_steps=0, highres_sigma_spacing="cosine",
               hard_reset=True, aimdo_headroom_gb=1.5, **kwargs):
        # 双阶段时机①: 采样前软重启 aimdo 原生层
        if hard_reset:
            _dualstage_hard_reset(low_res_model.load_device, "pre_sample")
            _dualstage_set_headroom(aimdo_headroom_gb, "pre_sample")
        if rho == 0.0 and upscaler_model == "none":
            raise ValueError(
                "SelfLift H3: rho=0 with upscaler_model=none disables both SelfLift-zero correction "
                "and external latent upscaling; choose rho>0 or select an external H3 upscaler."
            )
        lifter = None
        if upscaler_model != "none":
            if rho > 0.0 and w_max > 0.0:
                logging.warning("SelfLift H3: rho > 0 with an external upscaler is a hybrid experiment; select upscaler_model=none to test the paper's SelfLift-zero direct route")
            lifter = lambda z, hw: h3_upscaler.learned_latent_lift(z, hw, upscaler_model)
        if not highres_tiling:
            summary = "OFF: high-res memory saving disabled"
        elif highres_tiling_mode == "spatial":
            summary = "Preparing: spatial + full-frame low-res anchor | {} | axis={} | tiles={}\nActual plan appears at high-resolution preparation".format(
                tiling_mode, tiling_axis, tiling_tiles if tiling_mode == "manual" else "auto")
        else:
            cache = (f" | weight_cache={float(highres_weight_cache_gb):.1f} GiB"
                     if highres_tiling_mode == "global_stream" else "")
            summary = "Preparing: {} | token_chunk={}{}\nFull-sequence masks: enabled".format(
                highres_tiling_mode, highres_token_chunk, cache)
        last_plan = None

        def send_status(text):
            server = getattr(PromptServer, "instance", None)
            if unique_id is not None and server is not None and server.client_id is not None:
                server.send_sync("selflift-avatar-tiling", {"node_id": str(unique_id), "text": text, "plan": last_plan}, server.client_id)

        def report(plan):
            nonlocal summary, last_plan
            last_plan = plan
            summary = format_plan(plan)
            send_status("RUNNING\n" + summary)

        send_status(summary)
        diagnostics = {}
        spatial_anchor_mode = ("lowres_global" if highres_tiling and highres_tiling_mode == "spatial"
                               else "off")
        spatial_overlap = 6 if spatial_anchor_mode == "lowres_global" else None
        progress = _dualstage_progress_sender(unique_id, low_res_model.load_device)
        try:
            output = progressive_sample(low_res_model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
                                        transition_step, lowres_scale, rho, w_min, w_max, "nearest",
                                        latent_lifter=lifter, highres_tiling=highres_tiling, high_res_model=high_res_model,
                                        tiling_mode=tiling_mode, tiling_tiles=tiling_tiles, tiling_axis=tiling_axis,
                                        on_tiling_plan=report, highres_tiling_mode=highres_tiling_mode,
                                        highres_token_chunk=highres_token_chunk,
                                        highres_weight_cache_gb=highres_weight_cache_gb,
                                        spatial_anchor_mode=spatial_anchor_mode,
                                        tiling_overlap=spatial_overlap,
                                        diagnostics_out=diagnostics,
                                        highres_extra_steps=highres_extra_steps,
                                        highres_sigma_spacing=highres_sigma_spacing,
                                        on_progress=progress)
        except Exception as exc:
            if progress is not None:
                progress("failed", 0, 1)
            send_status(format_failure(exc))
            raise
        finally:
            # 双阶段时机③: 采样结束彻底关掉 VBAR。
            # partially_unload 只放未 pin 页（实测 GPU 只回 1 MiB），VBAR 里 pinned 页
            # 会一直占着，第二轮进采样时拿不到连续块 → read_file_slice OOM。
            if hard_reset:
                _dualstage_hard_reset(low_res_model.load_device, "post_run")
        if highres_tiling and last_plan is None:
            summary = "NOT RUN: no high-res tiling plan this run (empty sampling schedule)"
        seams = diagnostics.get("seams") or []
        if seams:
            values = [float(item.get("relative_diff", 0.0)) for item in seams]
            summary += (f"\nSeam diag: {len(seams)} boundaries | "
                        f"mean={sum(values) / len(values):.4f} | max={max(values):.4f}")
        summary = "DONE\n" + summary
        if progress is not None:
            progress("done", 1, 1)
        ui = {"selflift_tiling": [summary], "selflift_tiling_plan": [last_plan]}
        if diagnostics:
            ui["selflift_seam_diag"] = [diagnostics]
        return {"ui": ui, "result": (output,)}


class H3SelfLiftDualStageSpatialAnchoredSampler(H3SelfLiftDualStageSampler):
    """Experimental spatial-only sampler with a full-frame low-resolution anchor.

    This node is deliberately separate from ``SelfLiftAvatarH3Sampler`` so the
    original spatial/global behavior can be kept as an A/B control. It adds the
    aligned low-resolution SelfLift endpoint as an uncropped H3 video reference
    on the high-resolution stage, and exposes a wider explicit stripe overlap.
    """

    @classmethod
    def INPUT_TYPES(cls):
        schema = copy.deepcopy(H3SelfLiftDualStageSampler.INPUT_TYPES())
        optional = schema["optional"]
        optional["highres_tiling"] = ("BOOLEAN", {
            "default": True,
            "label_on": "空间分块：开启",
            "label_off": "空间分块：关闭",
            "tooltip": "TEST node: spatial tiling only. Disable for a direct full-frame control run.",
        })
        optional["tiling_mode"] = (["manual", "auto"], {
            "default": "manual",
            "tooltip": "manual is recommended for A/B tests: 2 or 3 strips first; increase only if OOM.",
        })
        optional["tiling_tiles"] = ([2, 3, 4, 6, 8], {
            "default": 2,
            "tooltip": "Fewer strips preserve more context. 3 can keep a centered subject in one middle strip.",
        })
        optional["tiling_overlap"] = ("INT", {
            "default": 6, "min": 1, "max": 16, "step": 1,
            "tooltip": "Explicit overlap in H3 patch units. Larger values give each strip more neighbour context but use more VRAM.",
        })
        optional["spatial_anchor"] = (["lowres_global", "off"], {
            "default": "lowres_global",
            "tooltip": "lowres_global appends the aligned full-frame low-resolution endpoint as an uncropped H3 video reference. off is the control path.",
        })
        optional["highres_tiling_mode"] = (["spatial"], {
            "default": "spatial",
            "tooltip": "This test node intentionally supports spatial tiling only. Use the original sampler for global modes.",
        })
        optional.pop("highres_token_chunk", None)
        optional.pop("highres_weight_cache_gb", None)
        return schema

    def sample(self, low_res_model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
               transition_step, lowres_scale, rho, w_min, w_max, upscaler_model, high_res_model=None,
               highres_tiling=True, tiling_mode="manual", tiling_tiles=2, tiling_axis="auto",
               spatial_anchor="lowres_global", tiling_overlap=6, highres_tiling_mode="spatial",
               unique_id=None,
               highres_extra_steps=0, highres_sigma_spacing="cosine",
               hard_reset=True, aimdo_headroom_gb=1.5, **kwargs):
        if hard_reset:
            _dualstage_hard_reset(low_res_model.load_device, "pre_sample")
            _dualstage_set_headroom(aimdo_headroom_gb, "pre_sample")
        if rho == 0.0 and upscaler_model == "none":
            raise ValueError(
                "SelfLift H3: rho=0 with upscaler_model=none disables both SelfLift-zero correction "
                "and external latent upscaling; choose rho>0 or select an external H3 upscaler."
            )
        if spatial_anchor not in ("lowres_global", "off"):
            raise ValueError("SelfLift H3 spatial anchor must be 'lowres_global' or 'off'")

        lifter = None
        if upscaler_model != "none":
            if rho > 0.0 and w_max > 0.0:
                logging.warning(
                    "SelfLift H3: rho > 0 with an external upscaler is a hybrid experiment; "
                    "select upscaler_model=none to test the paper's SelfLift-zero direct route"
                )
            lifter = lambda z, hw: h3_upscaler.learned_latent_lift(z, hw, upscaler_model)

        if not highres_tiling:
            summary = "OFF: spatial tiling disabled (full-frame control)"
        elif spatial_anchor == "lowres_global":
            summary = ("Preparing: spatial + full-frame low-res anchor | "
                       "{} | axis={} | tiles={} | overlap={}\n"
                       "Actual plan appears at high-resolution preparation").format(
                           tiling_mode, tiling_axis,
                           tiling_tiles if tiling_mode == "manual" else "auto",
                           tiling_overlap)
        else:
            summary = ("Preparing: spatial control (anchor off) | "
                       "{} | axis={} | tiles={} | overlap={}").format(
                           tiling_mode, tiling_axis,
                           tiling_tiles if tiling_mode == "manual" else "auto",
                           tiling_overlap)

        last_plan = None

        def send_status(text):
            server = getattr(PromptServer, "instance", None)
            if unique_id is not None and server is not None and server.client_id is not None:
                server.send_sync(
                    "selflift-avatar-tiling",
                    {"node_id": str(unique_id), "text": text, "plan": last_plan},
                    server.client_id,
                )

        def report(plan):
            nonlocal summary, last_plan
            last_plan = plan
            summary = format_plan(plan)
            send_status("RUNNING\n" + summary)

        send_status(summary)
        diagnostics = {}
        progress = _dualstage_progress_sender(unique_id, low_res_model.load_device)
        try:
            output = progressive_sample(
                low_res_model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
                transition_step, lowres_scale, rho, w_min, w_max, "nearest",
                latent_lifter=lifter, highres_tiling=highres_tiling, high_res_model=high_res_model,
                tiling_mode=tiling_mode, tiling_tiles=tiling_tiles, tiling_axis=tiling_axis,
                on_tiling_plan=report, highres_tiling_mode="spatial",
                spatial_anchor_mode=spatial_anchor, tiling_overlap=tiling_overlap,
                diagnostics_out=diagnostics,
                on_progress=progress,
            )
        except Exception as exc:
            if progress is not None:
                progress("failed", 0, 1)
            send_status(format_failure(exc))
            raise
        finally:
            if hard_reset:
                _dualstage_hard_reset(low_res_model.load_device, "post_run")
        if highres_tiling and last_plan is None:
            summary = "NOT RUN: no high-res tiling plan this run (empty sampling schedule)"
        seams = diagnostics.get("seams") or []
        if seams:
            values = [float(item.get("relative_diff", 0.0)) for item in seams]
            summary += (f"\nSeam diag: {len(seams)} boundaries | "
                        f"mean={sum(values) / len(values):.4f} | max={max(values):.4f}")
        summary = "DONE\n" + summary
        if progress is not None:
            progress("done", 1, 1)
        ui = {"selflift_tiling": [summary], "selflift_tiling_plan": [last_plan]}
        if diagnostics:
            ui["selflift_seam_diag"] = [diagnostics]
        return {"ui": ui, "result": (output,)}


class H3SelfLiftDualStageImageSampler:
    """SelfLift-zero for compatible rectified-flow image backbones."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "low_res_model": ("MODEL", {"tooltip": "Low-resolution model used for the first transition_step evaluations. Also used for the high-resolution stage when high_res_model is disconnected."}),
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "vae": ("VAE", {"tooltip": "VAE used for the pixel re-encode anchor at the resolution transition."}),
            "latent_image": ("LATENT", {"tooltip": "Target-resolution image latent. Experimental: accepts existing content and BHW/BCHW Tensor masks. 0 keeps content; 1 generates."}),
            "sampler": ("SAMPLER", {"tooltip": "Standard Euler only; SelfLift reuses its transition-step prediction to keep the original NFE count."}),
            "sigmas": ("SIGMAS",),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "transition_step": ("INT", {"default": 6, "min": 1, "max": 10000, "tooltip": "Number of low-resolution denoiser evaluations. Paper: 3 of 4 for FLUX.2-Klein, 6 of 8 for Z-Image-Turbo."}),
            "lowres_scale": ("FLOAT", {"default": 0.5, "min": 0.25, "max": 1.0, "step": 0.05, "tooltip": "Spatial scale of the low-resolution prefix (paper: 0.5)."}),
            "rho": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Fraction of locations corrected toward the pixel-VAE anchor. Paper: 0.4 for FLUX.2-Klein, 0.3 for Z-Image-Turbo."}),
            "w_min": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
            "w_max": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "latent_upsample": (["nearest", "bilinear"], {"default": "nearest", "tooltip": "Interpolation for the direct latent lift (paper: nearest)."}),
        }, "optional": {
            "high_res_model": ("MODEL", {"tooltip": "高分辨率阶段模型 / High-resolution model. Used after the resolution lift. If disconnected, uses low_res_model. Both stages must use compatible architecture, latent format, sampling parameterization, VAE and conditioning."}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "H3/SelfLift-DualStage"

    def sample(self, low_res_model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
               transition_step, lowres_scale, rho, w_min, w_max, latent_upsample, high_res_model=None):
        return (progressive_sample(low_res_model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
                                   transition_step, lowres_scale, rho, w_min, w_max, latent_upsample,
                                   high_res_model=high_res_model),)


class H3SelfLiftDualStageTST:
    """Training-free Temporal State Transport correction (arXiv:2609.08505) for MiniMax H3."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "tau": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05,
                              "tooltip": "Homeostatic correction strength; 0.2 is the paper setting. 0 disables correction while keeping the diagnostic active."}),
            "log_diagnostics": ("BOOLEAN", {"default": True, "label_on": "诊断日志：开启", "label_off": "诊断日志：关闭",
                                            "tooltip": "Log per-forward Spectral Tension and correction statistics to the console. Note: TST is skipped with a warning when highres_tiling is enabled on the SelfLift sampler."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "H3/SelfLift-DualStage"

    def patch(self, model, tau, log_diagnostics):
        return (h3_tst.patch_model(model, tau, log_diagnostics),)


NODE_CLASS_MAPPINGS = {
    "H3SelfLiftDualStageSampler": H3SelfLiftDualStageSampler,
    "H3SelfLiftDualStageSpatialAnchoredSampler": H3SelfLiftDualStageSpatialAnchoredSampler,
    "H3SelfLiftDualStageImageSampler": H3SelfLiftDualStageImageSampler,
    "H3SelfLiftDualStageTST": H3SelfLiftDualStageTST,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3SelfLiftDualStageSampler": "H3 SelfLift 双阶段采样器（显存治理+高采加密）",
    "H3SelfLiftDualStageSpatialAnchoredSampler": "H3 SelfLift 双阶段 空间锚定 (TEST)",
    "H3SelfLiftDualStageImageSampler": "H3 SelfLift 双阶段 图像采样器",
    "H3SelfLiftDualStageTST": "H3 SelfLift 双阶段 H3 TST",
}
