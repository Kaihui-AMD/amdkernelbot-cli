"""Plain-text rendering of problems, submissions, results and leaderboards. Times are in
microseconds; the API reports nanoseconds (cases) and seconds (scores)."""

from __future__ import annotations

TERMINAL = ("succeeded", "failed", "error", "cancelled")
MAX_LINES = 20

STATUS_TEXT = {
    "queued": "waiting for a GPU",
    "dispatching": "starting on a runner",
    "running": "running",
    "succeeded": "evaluated",
    "failed": "failed",
    "error": "infrastructure error (does not count against you; please resubmit)",
    "cancelled": "cancelled",
}

SCORE_NAMES = {
    "geom": "geometric mean of the benchmark means",
    "mean": "arithmetic mean of the benchmark means",
    "last": "mean time of the last benchmark",
}


def score_name(ranking_by: str | None) -> str:
    return SCORE_NAMES.get(ranking_by or "", str(ranking_by))


def us(ns) -> str:
    return "-" if ns is None else f"{ns / 1000:.3f}"


def _clip(text: str, full: bool, indent: str = "      ") -> list[str]:
    lines = text.rstrip("\n").splitlines()
    if not full and len(lines) > MAX_LINES:
        lines = lines[:MAX_LINES // 2] + [f"[... {len(lines) - MAX_LINES} lines omitted; --full shows them ...]"] \
            + lines[-MAX_LINES // 2:]
    return [indent + line for line in lines]


def status_line(sub: dict) -> str:
    text = STATUS_TEXT.get(sub["status"], sub["status"])
    if sub["status"] == "queued" and sub.get("queue_position"):
        text += f" (position {sub['queue_position']})"
    if sub.get("status") == "queued" and sub.get("attempts"):
        text += f", retry after: {sub.get('reason')}"
    if sub.get("disqualified_at"):
        text += " (disqualified)"
    return f"submission {sub['id']} [{sub['mode']}] {text}"


def problem_report(p: dict) -> str:
    t, timing = p["timeouts"], p["timing"]
    lines = [f"{p['ref']}  deadline {p['deadline']}  GPU {p['gpu_type']} ({p['gpu_arch']})",
             f"image {p['image']}",
             f"score: {score_name(p['ranking_by'])}, in microseconds (lower is better)",
             f"submission: one Python file defining custom_kernel(data), at most {p['max_submission_bytes']} bytes"
             + (f"; must not contain: {', '.join(p['forbidden'])}" if p.get("forbidden") else ""),
             f"time limits: compile {t['compile']} s, test {t['test']} s, benchmark {t['benchmark']} s, "
             f"leaderboard {t['ranked']} s (each phase)",
             f"timing: up to {timing['leaderboard']['max_repeats']} timed calls or {timing['leaderboard']['max_time_s']} s "
             f"of kernel time per benchmark, {timing['flush_mib']} MiB cache flush before each call",
             "templates: " + ", ".join(f"{lang} ({f})" for lang, f in p["templates"].items()),
             "tests:"]
    lines += [f"  {spec}" for spec in p["tests"]]
    lines.append("benchmarks:")
    for b in p["benchmarks"]:
        ref = f"   reference {us(b['reference_mean_ns'])} us" if b.get("reference_mean_ns") else ""
        lines.append(f"  {b['spec']}{ref}")
    lines.append("\n" + p["description"].rstrip())
    return "\n".join(lines)


def _phase_lines(phase: dict, full: bool) -> list[str]:
    name = ("secret " if phase.get("secret") else "") + phase["name"]
    if phase.get("secret"):
        return [f"  {name:<20} {'passed' if phase.get('passed') else 'FAILED'}"]
    status = phase.get("status")
    state = "passed" if phase.get("passed") else ("FAILED" if status in (None, "ok") else f"FAILED ({status})")
    dur = f"  {phase['duration_s']:.0f} s" if phase.get("duration_s") else ""
    lines = [f"  {name:<20} {state}{dur}"]
    if phase.get("error"):
        lines += _clip(str(phase["error"]), full)
    for case in phase.get("cases", []):
        if "mean" in case:
            lines.append(f"    {case['spec']:<44} {us(case['mean']):>10} us  +- {us(case.get('err'))}"
                         f"  ({case.get('runs')} runs, best {us(case.get('best'))})")
        else:
            ok = case.get("status") == "pass"
            lines.append(f"    {case['spec']:<44} {'pass' if ok else 'FAIL'}")
            if not ok and case.get("error"):
                lines += _clip(str(case["error"]), full)
    for stream in ("stdout", "stderr"):
        if phase.get(stream):
            lines.append(f"    {stream} of the submission:")
            lines += _clip(phase[stream], full)
    return lines


def result_report(sub: dict, full: bool = False) -> str:
    res = sub.get("result")
    lines = [f"submission {sub['id']}  {sub['problem']}@{sub['version']}  mode={sub['mode']}  status={sub['status']}"
             f"  reason={sub.get('reason')}"]
    if sub.get("disqualified_at"):
        lines.append(f"  disqualified by the organizers: {sub.get('disqualified_reason')}"
                     " (not on the leaderboard)")
    if res is None:
        if sub.get("message"):
            lines.append(f"  message: {sub['message']}")
        return "\n".join(lines)
    for gate in res.get("gates", []):
        if gate.get("passed") is False:
            lines.append(f"  {gate['name']:<20} FAILED ({gate.get('reason')})")
            if gate["name"] == "compile" and gate.get("stderr"):
                lines += _clip(gate["stderr"], full)
        elif gate["name"] == "compile" and gate.get("passed"):
            dur = f"  {gate['duration_s']:.0f} s" if gate.get("duration_s") else ""
            lines.append(f"  {'compile':<20} passed{dur}")
    for phase in res.get("phases", []):
        lines += _phase_lines(phase, full)
    score = res.get("score")
    if score:
        ranked = "" if score.get("phase") == "leaderboard" else "; a benchmark run, not ranked"
        lines.append(f"  score {score['value'] * 1e6:.3f} us  ({score_name(score.get('ranking_by'))}, "
                     f"lower is better{ranked})")
    if res.get("message") and not res.get("passed"):
        lines.append("  message:")
        lines += _clip(str(res["message"]), full, indent="    ")
    env = res.get("environment", {})
    if env.get("gpu_name"):
        arch = f" ({env['gpu_arch']})" if env.get("gpu_arch") else ""
        lines.append(f"  ran on {env['gpu_name']}{arch}")
    return "\n".join(lines)


def leaderboard_report(board: dict) -> str:
    specs = [b["spec"] for b in board.get("benchmarks", [])]
    lines = [f"{board['problem']}@{board['version']}  score: {score_name(board.get('ranking_by'))}"
             " (us, lower is better)"]
    entries = board.get("entries", [])
    if not entries:
        lines.append("  (no ranked submissions yet)")
        return "\n".join(lines)
    lines.append("  " + f"{'#':>3} {'user':<20} {'score':>11} " + " ".join(f"{f'b{i + 1}':>11}" for i in range(len(specs))))
    for r in entries:
        means = {c["spec"]: c.get("mean") for c in r.get("cases", [])}
        cells = " ".join(f"{us(means.get(s)):>11}" for s in specs)
        lines.append(f"  {r['rank']:>3} {r['user']:<20} {r['score'] * 1e6:>11.3f} {cells}")
    lines += [f"  b{i + 1} = {s}" for i, s in enumerate(specs)]
    return "\n".join(lines)
