"""Self-contained HTML eval reports: one run on its own, or baseline vs candidate."""

from __future__ import annotations

from html import escape

from mgg.models import EvalRun

_HIGHER_IS_BETTER = {"accuracy", "field_f1", "exact_match", "token_f1", "schema_validity"}

_CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:2rem auto;max-width:1100px;
color:#1f2933;padding:0 1rem}
h1{font-size:1.4rem}h2{font-size:1.1rem;margin-top:2rem}
table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{border-bottom:1px solid #e4e7eb;padding:.4rem .6rem;text-align:left;vertical-align:top}
th{background:#f5f7fa}td.num{text-align:right;font-variant-numeric:tabular-nums}
.better{color:#0e7c3a;font-weight:600}.worse{color:#b42318;font-weight:600}
code{font-size:.8rem;word-break:break-all}.meta{color:#52606d;font-size:.85rem}
"""


def _fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.4f}" if abs(value) < 10 else f"{value:,.1f}"


def run_html(run: EvalRun) -> str:
    """Metrics and per-case results of a single run (used when there is no baseline)."""
    label = run.model_version.label
    rows = "".join(
        f"<tr><td>{escape(suite)}</td><td>{escape(name)}</td><td class='num'>{_fmt(v)}</td></tr>"
        for suite, values in sorted(run.metrics.items())
        for name, v in sorted(values.items())
    )
    cases = "".join(
        f"<tr><td>{escape(c.suite)}</td><td>{escape(c.case_id)}</td>"
        f"<td class='{'better' if c.correct else 'worse'}'>{'yes' if c.correct else 'no'}</td>"
        f"<td><code>{escape(str(c.expected))}</code></td><td><code>{escape(c.output)}</code></td></tr>"
        for c in run.cases
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Eval run {run.id}: {escape(label)}</title>
<style>{_CSS}</style></head><body>
<h1>Eval run {run.id}: {escape(label)}</h1>
<p class="meta">Run at {run.started_at:%Y-%m-%d %H:%M} UTC by {escape(run.triggered_by)}.
No production baseline to compare against.</p>
<h2>Metrics</h2>
<table><tr><th>Suite</th><th>Metric</th><th>Value</th></tr>{rows}</table>
<h2>Cases</h2>
<table><tr><th>Suite</th><th>Case</th><th>Correct</th><th>Expected</th><th>Output</th></tr>
{cases}</table>
</body></html>
"""


def compare_runs_html(baseline: EvalRun, candidate: EvalRun) -> str:
    b_label = baseline.model_version.label
    c_label = candidate.model_version.label
    rows: list[str] = []
    for suite in sorted(set(baseline.metrics) | set(candidate.metrics)):
        names = sorted(set(baseline.metrics.get(suite, {})) | set(candidate.metrics.get(suite, {})))
        for name in names:
            old = baseline.metrics.get(suite, {}).get(name)
            new = candidate.metrics.get(suite, {}).get(name)
            css = ""
            delta = None
            if old is not None and new is not None:
                delta = new - old
                if abs(delta) > 1e-9 and name != "n_cases":
                    improved = (delta > 0) == (name in _HIGHER_IS_BETTER)
                    css = "better" if improved else "worse"
            rows.append(
                f"<tr><td>{escape(suite)}</td><td>{escape(name)}</td>"
                f"<td class='num'>{_fmt(old)}</td><td class='num'>{_fmt(new)}</td>"
                f"<td class='num {css}'>{'' if delta is None else f'{delta:+.4f}'}</td></tr>"
            )

    old_cases = {(c.suite, c.case_id): c for c in baseline.cases}
    diffs: list[str] = []
    for case in candidate.cases:
        prev = old_cases.get((case.suite, case.case_id))
        if prev is None or prev.correct == case.correct:
            continue
        css = "better" if case.correct else "worse"
        diffs.append(
            f"<tr><td>{escape(case.suite)}</td><td>{escape(case.case_id)}</td>"
            f"<td><code>{escape(str(case.expected))}</code></td>"
            f"<td><code>{escape(prev.output)}</code></td>"
            f"<td class='{css}'><code>{escape(case.output)}</code></td></tr>"
        )
    diff_table = (
        "<table><tr><th>Suite</th><th>Case</th><th>Expected</th>"
        f"<th>{escape(b_label)}</th><th>{escape(c_label)}</th></tr>{''.join(diffs)}</table>"
        if diffs
        else "<p>No case changed correctness between the two runs.</p>"
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Eval comparison: {escape(b_label)} vs {escape(c_label)}</title>
<style>{_CSS}</style></head><body>
<h1>Eval comparison: {escape(b_label)} (run {baseline.id})
vs {escape(c_label)} (run {candidate.id})</h1>
<p class="meta">Baseline run at {baseline.started_at:%Y-%m-%d %H:%M} UTC
by {escape(baseline.triggered_by)} &middot; candidate run at
{candidate.started_at:%Y-%m-%d %H:%M} UTC by {escape(candidate.triggered_by)}</p>
<h2>Metrics</h2>
<table><tr><th>Suite</th><th>Metric</th><th>{escape(b_label)}</th><th>{escape(c_label)}</th>
<th>Delta</th></tr>{"".join(rows)}</table>
<h2>Cases that changed outcome</h2>
{diff_table}
</body></html>
"""
