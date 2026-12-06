import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_NAMES = new Set([
    "H3SelfLiftDualStageSampler", "H3SelfLiftDualStageSpatialAnchoredSampler",
]);
const CONTROL_NAMES = new Set([
    "highres_tiling", "highres_tiling_mode", "tiling_mode", "tiling_tiles", "tiling_axis",
    "tiling_overlap", "spatial_anchor", "highres_token_chunk", "highres_weight_cache_gb",
    "highres_extra_steps", "highres_sigma_spacing",
    "hard_reset", "aimdo_headroom_gb",
]);
const SPATIAL_CONTROLS = new Set([
    "tiling_mode", "tiling_tiles", "tiling_axis", "tiling_overlap", "spatial_anchor",
]);
const GLOBAL_CONTROLS = new Set(["highres_token_chunk", "highres_weight_cache_gb"]);
// 软重启参数独立于分块设置，始终显示
const RESET_CONTROLS = new Set(["hard_reset", "aimdo_headroom_gb"]);

// ── 进度条面板 ────────────────────────────────────────────────────────────
const PROGRESS_HEIGHT = 112;
const ROW_HEIGHT = 22;
const BAR_HEIGHT = 10;
const FONT = '12px "Segoe UI", system-ui, -apple-system, sans-serif';
const FONT_BOLD = '600 12px "Segoe UI", system-ui, -apple-system, sans-serif';
const COLORS = {
    low: "#4a9eff",
    high: "#a78bfa",
    ok: "#38c172",
    warn: "#f0ad4e",
    bad: "#e74c3c",
    track: "rgba(128,128,128,0.28)",
    dim: "rgba(165,165,165,0.95)",
};

function progressState(node) {
    if (!node.selfliftProgress) {
        node.selfliftProgress = {
            low: { step: 0, total: 0 },
            high: { step: 0, total: 0 },
            lift: { step: 0, total: 0 },
            lowRes: "",
            highRes: "",
            vram: { used: 0, total: 0 },
            vramPeak: 0,
            elapsedBase: 0,
            elapsedAt: 0,
            stage: "idle",
            detail: "",
        };
    }
    return node.selfliftProgress;
}

function resetProgress(node) {
    node.selfliftProgress = null;
    node.selfliftTilingPlan = null;
    drawProgress(node);
}

function stageLabel(stage) {
    switch (stage) {
        case "low": return "Low-res sampling";
        case "lift": return "Lift + consistency correction";
        case "high": return "High-res sampling";
        case "running": return "Running";
        case "done": return "Done";
        case "failed": return "Failed";
        default: return "Idle";
    }
}

function isLive(stage) {
    return stage === "low" || stage === "lift" || stage === "high" || stage === "running";
}

function vramColor(ratio) {
    if (ratio >= 0.90) return COLORS.bad;
    if (ratio >= 0.75) return COLORS.warn;
    return COLORS.ok;
}

function fitText(ctx, text, maxWidth) {
    if (ctx.measureText(text).width <= maxWidth) return text;
    let out = text;
    while (out.length > 1 && ctx.measureText(out + "...").width > maxWidth) out = out.slice(0, -1);
    return out + "...";
}

function formatElapsed(seconds) {
    const s = Math.max(0, Math.floor(Number(seconds) || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

// 单步可能跑 4-5 分钟，后端只在步边界推事件；本地按秒补帧，面板才看得出在跑
function ensureTicker(node) {
    if (node.selfliftTicker) return;
    node.selfliftTicker = setInterval(() => {
        const st = node.selfliftProgress;
        if (!st || !isLive(st.stage)) {
            clearInterval(node.selfliftTicker);
            node.selfliftTicker = null;
            return;
        }
        drawProgress(node);
    }, 1000);
}

function currentElapsed(st) {
    if (!isLive(st.stage) || !st.elapsedAt) return st.elapsedBase || 0;
    return (st.elapsedBase || 0) + (Date.now() - st.elapsedAt) / 1000;
}

function drawProgress(node) {
    const canvas = node.selfliftProgressCanvas;
    if (!canvas) return;
    const st = progressState(node);
    const dpr = window.devicePixelRatio || 1;
    const cssW = Math.max(220, canvas.clientWidth || node.size?.[0] || 370);
    const cssH = PROGRESS_HEIGHT;
    const pw = Math.round(cssW * dpr);
    const ph = Math.round(cssH * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw;
        canvas.height = ph;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    const textColor = getComputedStyle(canvas).color || "#e6e6e6";

    const live = isLive(st.stage);
    const vramTotal = st.vram.total;
    // 结束后再量显存没有意义：运行中显示实时值，结束后显示本次峰值
    const vramUsed = live ? st.vram.used : (st.vramPeak || st.vram.used);
    const vramRatio = vramTotal > 0 ? vramUsed / vramTotal : 0;

    const rows = [
        {
            label: "Low-res", res: st.lowRes, color: COLORS.low,
            step: st.low.step, total: st.low.total,
            text: st.low.total > 0 ? `${st.low.step}/${st.low.total}` : "-",
        },
        {
            label: "High-res", res: st.highRes, color: COLORS.high,
            step: st.high.step, total: st.high.total,
            text: st.high.total > 0 ? `${st.high.step}/${st.high.total}` : "-",
        },
        {
            label: "VRAM", res: "",
            color: vramTotal > 0 ? (live ? vramColor(vramRatio) : COLORS.dim) : COLORS.dim,
            step: vramUsed, total: vramTotal,
            text: vramTotal > 0
                ? `${live ? "" : "peak "}${vramUsed.toFixed(1)}/${vramTotal.toFixed(1)} GiB`
                : "-",
        },
    ];

    const gap = 8;
    const valueW = 104;
    const top = 8;

    // 标签列宽度按实际内容算：加上分辨率后 "High-res 1440x800" 比固定宽度宽
    ctx.font = FONT;
    let labelW = 0;
    for (const row of rows) {
        const text = row.res ? `${row.label} ${row.res}` : row.label;
        labelW = Math.max(labelW, ctx.measureText(text).width);
    }
    labelW = Math.ceil(labelW) + 6;
    const barX = labelW + gap;
    const barW = Math.max(40, cssW - barX - valueW - gap);

    ctx.textBaseline = "middle";
    rows.forEach((row, i) => {
        const y = top + i * ROW_HEIGHT;
        const mid = y + BAR_HEIGHT / 2 + 2;

        ctx.font = FONT;
        ctx.textAlign = "left";
        ctx.fillStyle = textColor;
        ctx.fillText(row.label, 2, mid);
        if (row.res) {
            const nameW = ctx.measureText(row.label).width;
            ctx.fillStyle = COLORS.dim;
            ctx.fillText(row.res, 2 + nameW + 5, mid);
        }

        const barY = y + 2;
        ctx.fillStyle = COLORS.track;
        ctx.fillRect(barX, barY, barW, BAR_HEIGHT);
        const ratio = row.total > 0 ? Math.max(0, Math.min(1, row.step / row.total)) : 0;
        if (ratio > 0) {
            ctx.fillStyle = row.color;
            ctx.fillRect(barX, barY, Math.max(2, ratio * barW), BAR_HEIGHT);
        }

        ctx.textAlign = "right";
        ctx.fillStyle = textColor;
        ctx.fillText(row.text, cssW - 2, mid);
    });

    const failed = st.stage === "failed";
    const statusTop = top + rows.length * ROW_HEIGHT + 6;
    ctx.textAlign = "left";
    ctx.font = FONT_BOLD;
    ctx.fillStyle = failed ? COLORS.bad : textColor;
    ctx.fillText(stageLabel(st.stage), 2, statusTop + 6);
    // 阶段已用时间：单步可能跑 4-5 分钟，没有它面板看起来像卡死
    const elapsed = currentElapsed(st);
    if (elapsed > 0 && st.stage !== "idle") {
        ctx.font = FONT;
        ctx.fillStyle = failed ? COLORS.bad : COLORS.dim;
        ctx.textAlign = "right";
        ctx.fillText(formatElapsed(elapsed), cssW - 2, statusTop + 6);
        ctx.textAlign = "left";
    }
    if (st.detail) {
        ctx.font = FONT;
        ctx.fillStyle = failed ? COLORS.bad : COLORS.dim;
        ctx.fillText(fitText(ctx, st.detail, cssW - 6), 2, statusTop + 22);
    }
}

// ── 旧工作流迁移 ──────────────────────────────────────────────────────────
// 旧格式把 widgets_values 按位置存成数组，参数增删/换位会让后面的值整体错位。
// 这里按「历史顺序表」把值还原到同名 widget 上，再重排数组交给 configure。
const ORDER_20 = [  // 加 min_free_* 之前、含 reserved_vram_gb 的版本
    "seed", "control_after_generate", "cfg", "transition_step", "lowres_scale",
    "rho", "w_min", "w_max", "upscaler_model", "highres_tiling", "tiling_mode",
    "tiling_tiles", "tiling_axis", "highres_tiling_mode", "highres_token_chunk",
    "highres_weight_cache_gb", "free_hostbuf", "reserved_vram_gb",
    "highres_extra_steps", "highres_sigma_spacing",
];
const ORDER_22 = [  // 中途版本：min_free_* 已在末尾，reserved_vram_gb 仍在
    "seed", "control_after_generate", "cfg", "transition_step", "lowres_scale",
    "rho", "w_min", "w_max", "upscaler_model", "highres_tiling", "tiling_mode",
    "tiling_tiles", "tiling_axis", "highres_tiling_mode", "highres_token_chunk",
    "highres_weight_cache_gb", "free_hostbuf", "reserved_vram_gb",
    "highres_extra_steps", "highres_sigma_spacing", "min_free_gb", "min_free_highres_gb",
];
// 上一版：free_hostbuf / min_free_* 已被 hard_reset 取代，删掉这三个 widget
const ORDER_23 = [
    "seed", "control_after_generate", "cfg", "transition_step", "lowres_scale",
    "rho", "w_min", "w_max", "upscaler_model", "highres_tiling", "tiling_mode",
    "tiling_tiles", "tiling_axis", "highres_tiling_mode",
    "highres_extra_steps", "highres_sigma_spacing", "highres_token_chunk",
    "highres_weight_cache_gb", "free_hostbuf", "min_free_gb", "min_free_highres_gb",
    "hard_reset", "aimdo_headroom_gb",
];

// 当前 widget 顺序（删掉 free_hostbuf / min_free_* 之后）
const ORDER_CURRENT = [
    "seed", "control_after_generate", "cfg", "transition_step", "lowres_scale",
    "rho", "w_min", "w_max", "upscaler_model", "highres_tiling", "tiling_mode",
    "tiling_tiles", "tiling_axis", "highres_tiling_mode", "highres_extra_steps",
    "highres_sigma_spacing", "highres_token_chunk", "highres_weight_cache_gb",
    "hard_reset", "aimdo_headroom_gb",
];
const SIGMA_VALUES = ["cosine", "linear", "exponential"];

function migrateLegacyValues(node, info) {
    const values = info?.widgets_values;
    if (!Array.isArray(values)) return;
    const widgets = node.widgets || [];
    const byName = {};
    const sigmaAt = (i) => SIGMA_VALUES.includes(values[i]);

    // 判别只能靠内容锚点，不能靠长度：
    //   sigma_spacing 的合法值只有 cosine/linear/exponential。
    //   - 在 CURRENT / ORDER_23 里它位于 index 15
    //   - 在 ORDER_20 / ORDER_22 里它位于 index 19
    // 用户的 22 值工作流 index 15 是 "cosine"，属于 CURRENT 系列，
    // 只是尾部多了两个残留、index 16/17 被写坏。若按长度误判成 ORDER_22，
    // 就会把 "cosine" 塞进 FLOAT 的 weight_cache_gb → NaN。
    let source = null;
    if (sigmaAt(15)) {
        source = ORDER_CURRENT;      // 多于 20 的尾部残留直接忽略
    } else if (sigmaAt(19)) {
        source = values.length >= ORDER_22.length ? ORDER_22 : ORDER_20;
    } else {
        return; // 未知格式，不干预
    }
    source.forEach((name, i) => {
        if (i < values.length) byName[name] = values[i];
    });

    const has = (name) => Object.prototype.hasOwnProperty.call(byName, name);
    for (const w of widgets) {
        if (has(w.name) && byName[w.name] !== undefined) w.value = byName[w.name];
    }
    // 重排成新顺序，防止 configure 再按旧数组位置覆盖一遍
    info.widgets_values = widgets.map((w) => (has(w.name) ? byName[w.name] : w.value));
}
const MODE_LABELS = {
    spatial: "Spatial tiling (legacy)",
    global_stream: "Global stream (recommended)",
    global: "Global (compatible)",
    global_ram: "Global RAM (legacy)",
};
const originalVisibility = new WeakMap();

function seamColor(value) {
    if (value <= 0.10) return "#38c172";
    if (value <= 0.25) return "#f0ad4e";
    return "#e74c3c";
}

function clearSeamDiagram(node) {
    const canvas = node.selfliftSeamCanvas;
    const ctx = canvas?.getContext?.("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#1e1e1e";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#888";
    ctx.font = "12px monospace";
    ctx.fillText("Seam diagnostic: run the TEST node to populate.", 10, 36);
}

function drawSeamDiagram(node, diag) {
    const canvas = node.selfliftSeamCanvas;
    const ctx = canvas?.getContext?.("2d");
    if (!ctx) return;
    const seams = diag?.seams || [];
    if (!seams.length) {
        clearSeamDiagram(node);
        return;
    }
    const axis = diag.axis === "H" ? "H" : "W";
    const length = Number(diag.length) || Math.max(
        ...(diag.regions || []).flatMap((r) => [r[0], r[1]]), 1);
    const maxValue = Math.max(...seams.map((s) => Number(s.relative_diff) || 0));
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#1e1e1e";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.font = "11px monospace";
    ctx.fillStyle = "#bbb";
    ctx.fillText(`Seam diagnostic | axis=${axis} | max=${maxValue.toFixed(4)}`, 10, 14);

    const regions = diag.regions || [];
    if (axis === "W") {
        const x0 = 10, y0 = 24, width = canvas.width - 20, height = 18;
        for (let i = 0; i < regions.length; i++) {
            const [start, end] = regions[i];
            const x = x0 + (start / length) * width;
            const w = Math.max(1, ((end - start) / length) * width);
            ctx.fillStyle = i % 2 ? "#30353c" : "#28323d";
            ctx.fillRect(x, y0, w, height);
        }
        for (const seam of seams) {
            const x = x0 + ((Number(seam.cut) || 0) / length) * width;
            ctx.strokeStyle = seamColor(Number(seam.relative_diff) || 0);
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.moveTo(x, y0 - 4);
            ctx.lineTo(x, y0 + height + 4);
            ctx.stroke();
        }
        ctx.fillStyle = "#777";
        ctx.fillText("green < .10   yellow < .25   red >= .25", 10, 57);
    } else {
        const x0 = 12, y0 = 22, width = 18, height = canvas.height - 34;
        for (let i = 0; i < regions.length; i++) {
            const [start, end] = regions[i];
            const y = y0 + (start / length) * height;
            const h = Math.max(1, ((end - start) / length) * height);
            ctx.fillStyle = i % 2 ? "#30353c" : "#28323d";
            ctx.fillRect(x0, y, width, h);
        }
        for (const seam of seams) {
            const y = y0 + ((Number(seam.cut) || 0) / length) * height;
            ctx.strokeStyle = seamColor(Number(seam.relative_diff) || 0);
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.moveTo(x0 - 4, y);
            ctx.lineTo(x0 + width + 4, y);
            ctx.stroke();
        }
        ctx.fillStyle = "#777";
        ctx.fillText("green < .10   yellow < .25   red >= .25", 42, 38);
    }
}

function read(node, name, fallback) {
    return node.widgets?.find((w) => w.name === name)?.value ?? fallback;
}

function memoryEnabled(node) {
    return Boolean(read(node, "highres_tiling", false));
}

function memoryMode(node) {
    return read(node, "highres_tiling_mode", "spatial");
}

// 旧工作流按位置存 widgets_values；若历史上新增参数插在中间，后面 widget 会拿到
// 邻居的值（例如 INT 拿到 "cosine"）。这里只纠正明显非法的类型，不动合法数值。
function repairMisaligned(node) {
    const find = (name) => node.widgets?.find((w) => w.name === name);
    const extra = find("highres_extra_steps");
    if (extra && !Number.isFinite(extra.value)) extra.value = 0;
    const spacing = find("highres_sigma_spacing");
    if (spacing && !["cosine", "linear", "exponential"].includes(spacing.value)) spacing.value = "cosine";
    const headroom = find("aimdo_headroom_gb");
    if (headroom && !Number.isFinite(headroom.value)) headroom.value = 1.5;
    const hardReset = find("hard_reset");
    if (hardReset && typeof hardReset.value !== "boolean") hardReset.value = true;
    // 第二道防线：迁移若漏判，FLOAT 收到 "cosine" 会变成 NaN，INT 可能落到 0
    const chunk = find("highres_token_chunk");
    if (chunk && (!Number.isFinite(chunk.value) || chunk.value < 128
        || chunk.value > 16384)) chunk.value = 4096;
    const cache = find("highres_weight_cache_gb");
    if (cache && (!Number.isFinite(cache.value) || cache.value < 0
        || cache.value > 64)) cache.value = 4.0;
}

// 这些参数一变，上次的分块方案就失效；显存交接参数不影响方案，不必清面板
const PLAN_AFFECTING = new Set([
    "highres_tiling", "highres_tiling_mode", "tiling_mode", "tiling_tiles", "tiling_axis",
    "tiling_overlap", "spatial_anchor", "highres_token_chunk", "highres_weight_cache_gb",
]);

function setHidden(widget, hidden) {
    if (!originalVisibility.has(widget)) {
        originalVisibility.set(widget, { type: widget.type, computeSize: widget.computeSize });
    }
    const original = originalVisibility.get(widget);
    // 只改布局，绝不改 widget.type：前端会拿 type 与 schema 比对，改了就报「输入值类型错误」
    widget.hidden = hidden;
    widget.computeSize = hidden ? () => [0, -4] : original.computeSize;
    const el = widget.element ?? widget.inputEl;
    if (el?.style) el.style.display = hidden ? "none" : "";
}

function refreshVisibility(node) {
    const on = memoryEnabled(node);
    const m = memoryMode(node);
    const hardResetOn = Boolean(read(node, "hard_reset", true));
    const extraSteps = Number(read(node, "highres_extra_steps", 0)) || 0;
    // 开关本身常显；只有从属设置参与联动隐藏
    const ALWAYS_VISIBLE = new Set([
        "highres_tiling", "highres_extra_steps", "hard_reset",
    ]);
    for (const widget of node.widgets || []) {
        if (!CONTROL_NAMES.has(widget.name) || ALWAYS_VISIBLE.has(widget.name)) continue;
        // Converted widget inputs are owned by ComfyUI; do not alter their visibility.
        if (String(widget.type).startsWith("converted-widget")) continue;
        const linked = node.inputs?.some((slot) => slot.widget?.name === widget.name && slot.link != null);
        if (linked) {
            setHidden(widget, false);
            continue;
        }
        let hidden = false;
        if (RESET_CONTROLS.has(widget.name)) {
            // headroom 只在软重启开启时有意义；hard_reset 本身常显
            hidden = !hardResetOn;
        } else if (widget.name === "highres_sigma_spacing") {
            // sigma 插值曲线仅 highres_extra_steps > 0 时有意义
            hidden = extraSteps <= 0;
        } else if (!on) {
            // tiling 关闭 → 所有 tiling 从属设置隐藏（保留原有联动）
            hidden = true;
        } else if (m === "spatial") {
            hidden = GLOBAL_CONTROLS.has(widget.name);
        } else {
            hidden = SPATIAL_CONTROLS.has(widget.name)
                || (widget.name === "highres_weight_cache_gb" && m !== "global_stream");
        }
        setHidden(widget, hidden);
    }
    node.setDirtyCanvas?.(true, true);
}

// DOM widget 显隐：hidden + computeSize 参与布局，element 兜底
function setDomVisible(widget, visible, height = 0) {
    if (!widget) return;
    if (!originalVisibility.has(widget)) {
        originalVisibility.set(widget, { type: widget.type, computeSize: widget.computeSize });
    }
    widget.hidden = !visible;
    widget.computeSize = visible ? () => [0, height] : () => [0, -4];
    const el = widget.element ?? widget.inputEl;
    if (el?.style) {
        el.style.display = visible ? "" : "none";
        if (visible && height) el.style.height = `${height}px`;
    }
}

// 接缝图只在 spatial 模式且真有接缝数据时出现；global 模式永久隐藏
function refreshSeamPanel(node) {
    if (!node.selfliftSeamCanvas) return;
    const hasSeams = (node.selfliftSeamData?.seams || []).length > 0;
    const spatial = memoryEnabled(node) && memoryMode(node) === "spatial";
    setDomVisible(node.selfliftSeamWidget, spatial && hasSeams, 66);
}

function fitHeight(node) {
    const needed = node.computeSize()[1];
    if (node.size[1] < needed) node.size[1] = needed;
}

function display(node, text, plan) {
    if (!node.selfliftProgressCanvas) return;
    const st = progressState(node);
    if (text !== undefined) {
        const content = String(text);
        const lines = content.split("\n").map((l) => l.trim()).filter(Boolean);
        const head = lines[0] || "";
        const rest = lines.slice(1).join(" | ");
        node.selfliftTilingPlan = plan ?? null;
        // Explicit null resets a previous run; undefined supports older cached UI text.
        if (plan === undefined) {
            const match = content.match(/Effective:\s*(\d+)/);
            if (match) node.selfliftTilingPlan = { tiles: Number(match[1]) };
        }
        if (plan === null && node.selfliftSeamCanvas) node.selfliftSeamData = null;
        if (/^FAILED/i.test(head)) {
            // 只留异常本身，"see console" 之类的提示不必占一行
            st.stage = "failed";
            st.detail = head.replace(/^FAILED:?\s*/i, "");
        } else if (/^DONE/i.test(head)) {
            st.stage = "done";
            st.detail = rest;
        } else if (/^RUNNING/i.test(head)) {
            if (!isLive(st.stage)) st.stage = "running";
            st.detail = rest;
        } else if (/^NOT RUN/i.test(head)) {
            st.stage = "idle";
            st.detail = head;
        } else {
            st.detail = head;
        }
    }
    drawProgress(node);
    refreshSeamPanel(node);
    refreshVisibility(node);
    fitHeight(node);
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "H3SelfLiftDualStage.TilingPlan",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!NODE_NAMES.has(nodeData.name)) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            const seamDiagramNode = NODE_NAMES.has(nodeData.name);
            const progressCanvas = document.createElement("canvas");
            progressCanvas.height = PROGRESS_HEIGHT;
            progressCanvas.setAttribute("aria-label", "H3 SelfLift DualStage stage progress and VRAM usage");
            // 显式底色+文字色：透明画布在浅色主题下会看不清
            progressCanvas.style.cssText = `width:100%;height:${PROGRESS_HEIGHT}px;display:block;box-sizing:border-box;`
                + "background:var(--comfy-input-bg,#2a2a2a);color:var(--input-text,#e6e6e6);"
                + "border:1px solid var(--border-color,#555);border-radius:4px;";
            this.selfliftProgressCanvas = progressCanvas;
            this.selfliftProgressWidget = this.addDOMWidget(
                "selflift_progress", "selflift-progress", progressCanvas, { serialize: false });
            // 必须显式声明高度，否则 litegraph 不为画布留位置，状态行会画到节点边框外
            this.selfliftProgressWidget.computeSize = () => [0, PROGRESS_HEIGHT + 6];
            drawProgress(this);
            if (seamDiagramNode) {
                const canvas = document.createElement("canvas");
                canvas.width = 380;
                canvas.height = 66;
                canvas.style.cssText = "width:100%;height:66px;display:block;border:1px solid var(--border-color,#555);background:#1e1e1e;";
                this.selfliftSeamCanvas = canvas;
                this.selfliftSeamData = null;
                this.selfliftSeamWidget = this.addDOMWidget("selflift_seam_diag", "selflift-seam-diag", canvas, { serialize: false });
                clearSeamDiagram(this);
            }
            for (const widget of this.widgets || []) {
                if (widget.name === "highres_tiling_mode" && widget.options) {
                    widget.options.getOptionLabel = (value) => MODE_LABELS[value] ?? value;
                }
                if (!CONTROL_NAMES.has(widget.name)) continue;
                const callback = widget.callback;
                const node = this;
                widget.callback = function () {
                    const value = callback?.apply(this, arguments);
                    // 方案参数变了：清空上次结果并收起面板；只改显存参数则保留结果
                    if (PLAN_AFFECTING.has(widget.name)) {
                        resetProgress(node);
                        // highres_tiling / highres_tiling_mode 同时控制从属控件的折叠。
                        // resetProgress 只重画进度条，不刷新可见性 —— 漏掉这行时
                        // 开关能改值但下面的控件不跟着收起/展开。
                        refreshVisibility(node);
                        fitHeight(node);
                        node.setDirtyCanvas?.(true, true);
                    } else {
                        display(node);
                    }
                    return value;
                };
            }
            // 标签列要放下 "High-res 1440x800"，窄了进度条会被挤没
            this.size[0] = Math.max(this.size[0], 430);
            this.size[1] = Math.max(this.size[1], this.computeSize()[1] + 16);
            // 进度条按节点宽度绘制，缩放后重画
            const resized = this.onResize;
            this.onResize = function () {
                const value = resized?.apply(this, arguments);
                drawProgress(this);
                return value;
            };
            display(this);
            return result;
        };
        // configure 才是真正按位置填值的地方，必须在这里之前迁移
        const configure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            migrateLegacyValues(this, info);
            const result = configure?.apply(this, arguments);
            // configure 才是真正按位置填值的地方；值被覆盖后必须重算折叠状态，
            // 否则加载「highres_tiling=关闭」的旧工作流时从属控件会全部留在界面上。
            display(this);
            return result;
        };
        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = configured?.apply(this, arguments);
            repairMisaligned(this);
            display(this);
            return result;
        };
        const executed = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const result = executed?.apply(this, arguments);
            // 先落接缝数据，再刷新面板，避免接缝图被显隐判定漏掉
            if (message?.selflift_seam_diag?.[0]) {
                this.selfliftSeamData = message.selflift_seam_diag[0];
                drawSeamDiagram(this, this.selfliftSeamData);
            }
            if (message?.selflift_tiling) display(this, message.selflift_tiling.join("\n"), message.selflift_tiling_plan?.[0]);
            return result;
        };
    },
    setup() {
        api.addEventListener("selflift-avatar-tiling", (event) => {
            const id = String(event.detail?.node_id ?? "");
            // Root-graph events use ordinary IDs. Subgraph UI still receives onExecuted.
            const node = app.graph?.getNodeById(id) ?? (/^\d+$/.test(id) ? app.graph?.getNodeById(Number(id)) : null);
            if (node?.selfliftProgressCanvas) display(node, event.detail.text, event.detail.plan);
        });
        api.addEventListener("selflift-avatar-progress", (event) => {
            const detail = event.detail || {};
            const id = String(detail.node_id ?? "");
            const node = app.graph?.getNodeById(id) ?? (/^\d+$/.test(id) ? app.graph?.getNodeById(Number(id)) : null);
            if (!node?.selfliftProgressCanvas) return;
            const st = progressState(node);
            const step = Number(detail.step) || 0;
            const total = Number(detail.total) || 0;
            if (detail.stage === "init") {
                // 采样开始前就把两段的步数与分辨率填好，面板不用等第一步回调
                st.low.total = Number(detail.low_total) || 0;
                st.high.total = Number(detail.high_total) || 0;
                st.lowRes = String(detail.low_res || "");
                st.highRes = String(detail.high_res || "");
            } else if (detail.stage === "low") {
                st.low = { step, total };
                st.stage = "low";
                st.detail = "";
            } else if (detail.stage === "lift") {
                st.lift = { step, total };
                st.stage = step >= total ? "high" : "lift";
                st.detail = "";
            } else if (detail.stage === "high") {
                st.high = { step, total };
                st.stage = "high";
                st.detail = "";
            } else if (detail.stage === "done") {
                st.stage = "done";
                st.detail = "";
            } else if (detail.stage === "failed") {
                st.stage = "failed";
            }
            if (typeof detail.res === "string" && detail.res) {
                if (detail.stage === "low") st.lowRes = detail.res;
                else if (detail.stage === "high") st.highRes = detail.res;
            }
            if (typeof detail.elapsed === "number") {
                st.elapsedBase = detail.elapsed;
                st.elapsedAt = Date.now();
            }
            if (typeof detail.used_gib === "number") {
                st.vram = { used: detail.used_gib, total: Number(detail.total_gib) || 0 };
                st.vramPeak = Math.max(st.vramPeak || 0, detail.used_gib);
            }
            if (isLive(st.stage)) ensureTicker(node);
            drawProgress(node);
            node.setDirtyCanvas?.(true, true);
        });
    },
});
