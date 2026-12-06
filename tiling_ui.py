"""Human-readable tiling diagnostics.

Only report what the widgets do not already show: the effective plan at run
time and any deviation from the requested path. Configuration echoes
(token_chunk, weight cache, mask notes) are intentionally omitted.
"""


def format_plan(plan):
    if plan.get("kind") == "global":
        mode = plan.get("mode", "global")
        lines = [f"Mode: {mode} (full sequence, no spatial split)"]
        if mode == "global_ram":
            lines.append("Host staging: on, slower")
        if plan.get("fallback") == "attention_backend":
            lines.append("WARNING Fallback: no native sparse attention detected, using default dense attention")
        elif plan.get("fallback"):
            lines.append("WARNING Fallback: non-native attention override detected, head streaming disabled; "
                         "dense full-sequence attention + chunked MLP, highest VRAM peak")
        return "\n".join(lines)

    axis = "W" if plan["axis"] == 4 else "H"
    regions = plan["regions"]
    overlaps = [max(0, regions[i][1] - regions[i + 1][0]) for i in range(len(regions) - 1)]
    tiles = plan["tiles"]
    head = f"Tiles: {tiles}" + (" (whole frame, no split)" if tiles == 1 else "")
    lines = [
        f"{head} | mode={plan['mode']} | axis={axis} | Effective: {tiles}",
        "Regions: " + ", ".join(f"[{a},{b})" for a, b in regions)
        + " | Overlap: " + (str(overlaps) if overlaps else "0"),
        f"Largest tile: {plan['largest_tile']} | "
        f"est. available {plan['available_mib']:.0f} MiB / required {plan['minimum_mib']:.0f} MiB",
    ]
    if not plan["estimate_fits"]:
        lines.append("WARNING: estimated VRAM is insufficient, add tiles or lower resolution/duration")
    return "\n".join(lines)


def format_failure(exc):
    """Failure banner: the exception itself, not a repeat of the run config."""
    detail = f"{type(exc).__name__}: {exc}".replace("\n", " ").strip()
    if len(detail) > 300:
        detail = detail[:300] + "..."
    return f"FAILED: {detail}\nSee the console error report for the full traceback"
