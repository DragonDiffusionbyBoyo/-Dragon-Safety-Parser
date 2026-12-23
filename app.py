"""Dragon-Safety-Parser: point it at model folders, get a report."""
from __future__ import annotations

import csv
import tempfile
import time
from collections import Counter
from pathlib import Path

import gradio as gr

import scanner as sc

HEADERS = ["Status", "File", "Type", "Size (GB)", "Why"]
ICON = {sc.DANGER: "🔴 DANGER", sc.REVIEW: "🟠 REVIEW",
        sc.UNCHECKED: "⚪ UNCHECKED", sc.OK: "🟢 OK"}


def _rows(results, show_ok):
    ordered = sorted(results, key=lambda r: (-sc.RANK[r.status], r.path))
    return [[ICON[r.status], r.path, r.kind, round(r.size / 1e9, 3), "; ".join(r.reasons)]
            for r in ordered if show_ok or r.status != sc.OK]


def _summary(results, total, done, current=""):
    c = Counter(r.status for r in results)
    size = sum(r.size for r in results) / 1e9
    lines = [f"### {'Finished' if done else 'Scanning'}: {len(results)} of {total} files ({size:,.1f} GB)",
             " &nbsp; ".join(f"**{ICON[s]}: {c.get(s, 0)}**"
                             for s in (sc.DANGER, sc.REVIEW, sc.UNCHECKED, sc.OK))]
    if current:
        lines.append(f"`{current}`")
    if done:
        lines.append("OK means nothing was found by these checks. It is not a guarantee.")
    return "\n\n".join(lines)


def _report(results):
    out = tempfile.NamedTemporaryFile("w", delete=False, suffix=".csv",
                                      prefix="dragon_report_", newline="", encoding="utf-8-sig")
    with out:
        w = csv.writer(out)
        w.writerow(["status", "file", "type", "bytes", "reasons"])
        for r in sorted(results, key=lambda r: (-sc.RANK[r.status], r.path)):
            path = "'" + r.path if r.path.startswith(("=", "+", "-", "@")) else r.path
            w.writerow([r.status, path, r.kind, r.size, "; ".join(r.reasons)])
    return out.name


def scan(folder_text, show_ok, progress=gr.Progress()):
    folders = [f.strip().strip('"') for f in folder_text.splitlines() if f.strip()]
    if not folders:
        raise gr.Error("Add at least one folder.")
    progress(0, desc="Finding model files, scripts and configs")
    try:
        files = sc.find_models(folders)
    except ValueError as exc:
        raise gr.Error(str(exc))
    results, last = [], 0.0
    for i, path in enumerate(files):
        progress((i, len(files)), desc=path.name[:60], unit="files")
        results.append(sc.scan_file(path))
        if time.monotonic() - last > 1.0:
            last = time.monotonic()
            yield _summary(results, len(files), False, path.name), gr.skip(), gr.skip(), gr.skip()
    yield _summary(results, len(files), True), _rows(results, show_ok), results, _report(results)


def do_quarantine(results, folder, include_review, confirmed):
    if not results:
        return "Run a scan first.", results
    if not confirmed:
        return "Tick the confirmation box first.", results
    if not folder.strip():
        return "Give a quarantine folder.", results
    wanted = {sc.DANGER} | ({sc.REVIEW} if include_review else set())
    # Moving a repo's scripts or configs on a mere REVIEW would break it.
    chosen = [r for r in results if r.status in wanted and Path(r.path).exists()
              and not (r.status == sc.REVIEW and r.kind in ("script", "config"))]
    if not chosen:
        return "Nothing to quarantine.", results
    log = sc.quarantine(chosen, folder.strip().strip('"'))
    remaining = [r for r in results if Path(r.path).exists()]
    return "\n".join(log), remaining


def do_restore(folder):
    return "\n".join(sc.restore_all(folder.strip().strip('"')))


with gr.Blocks(title="Dragon-Safety-Parser", analytics_enabled=False) as demo:
    gr.Markdown("# 🐉 Dragon-Safety-Parser\nReads model files without loading them. "
                "Nothing is moved unless you press Quarantine.")
    state = gr.State([])
    folders = gr.Textbox(label="Folders to scan (one per line, subfolders included)",
                         lines=4, placeholder="D:\\ComfyUI\\models")
    show_ok = gr.Checkbox(label="List OK files in the table too", value=False)
    with gr.Row():
        go = gr.Button("Scan", variant="primary")
        stop = gr.Button("Stop")
    summary = gr.Markdown()
    table = gr.Dataframe(headers=HEADERS, interactive=False, wrap=True)
    report = gr.File(label="Full report (CSV)")
    with gr.Accordion("Quarantine", open=False):
        q_folder = gr.Textbox(label="Quarantine folder (same drive is fastest)",
                              value=str(Path.home() / sc.QUARANTINE_DIR))
        include_review = gr.Checkbox(label="Include REVIEW files as well as DANGER")
        confirm = gr.Checkbox(label="Yes, move and rename the flagged files")
        with gr.Row():
            q_btn = gr.Button("Quarantine", variant="stop")
            r_btn = gr.Button("Restore everything in that folder")
        q_log = gr.Textbox(label="Log", lines=6)

    event = go.click(scan, [folders, show_ok], [summary, table, state, report])
    stop.click(None, cancels=[event])
    q_btn.click(do_quarantine, [state, q_folder, include_review, confirm], [q_log, state])
    r_btn.click(do_restore, q_folder, q_log)

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", inbrowser=True)
