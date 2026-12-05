"""CelEngine V5 Structured Live Telemetry (`status.json` + `pipeline.jsonl` + `batch_status.json`).

Provides zero-overhead, crash-safe atomic JSON status files & append-only JSONL event logs so LLMs
or monitoring scripts can inspect exact live progress per show, episode, and pipeline stage via:
    python -I tools/celengine_cli.py status <out_or_batch_root> [--json]
"""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path
from typing import Any, Callable


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, separators=(",", ":")) + "\n")


class JobTelemetry:
    """Live per-episode / per-job atomic status writer and append-only JSONL event logger."""

    def __init__(
        self,
        out_dir: Path,
        job_name: str,
        stages_total: int = 6,
        json_stdout: bool = False,
        on_update: Callable[[dict], None] | None = None,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.out_dir / "status.json"
        self.events_path = self.out_dir / "pipeline.jsonl"
        self.json_stdout = bool(json_stdout)
        self.on_update = on_update
        self.t0 = time.perf_counter()
        self.stage_t0 = self.t0
        self.state: dict[str, Any] = {
            "version": "celengine_v7",
            "job": job_name,
            "out_dir": str(self.out_dir.resolve()),
            "state": "running",
            "stage": "init",
            "stage_idx": 0,
            "stages_total": int(stages_total),
            "done": 0,
            "total": 0,
            "pct": 0.0,
            "rate": 0.0,
            "unit": "",
            "eta_sec": None,
            "elapsed_sec": 0.0,
            "started_utc": _utc_now(),
            "updated_utc": _utc_now(),
            "video": {},
            "potts": {},
            "metrics": {},
            "stage_timings_sec": {},
            "error": None,
        }
        self._flush(emit_event=True, event_type="job_start")

    def start_stage(self, stage: str, stage_idx: int, total: int = 0, unit: str = "", extra: dict | None = None) -> None:
        now = time.perf_counter()
        prev_stage = self.state.get("stage")
        if prev_stage and prev_stage not in ("init", "complete", "error"):
            self.state["stage_timings_sec"][prev_stage] = round(now - self.stage_t0, 2)
        self.stage_t0 = now
        self.state.update({
            "stage": stage,
            "stage_idx": int(stage_idx),
            "done": 0,
            "total": int(total),
            "pct": 0.0,
            "rate": 0.0,
            "unit": unit,
            "eta_sec": None,
            "elapsed_sec": round(now - self.t0, 2),
            "updated_utc": _utc_now(),
        })
        if extra:
            self.state["metrics"].update(extra)
        self._flush(emit_event=True, event_type="stage_start")

    def progress(
        self,
        done: int,
        total: int,
        rate: float | None = None,
        unit: str | None = None,
        metrics: dict | None = None,
    ) -> None:
        now = time.perf_counter()
        st_dt = max(1e-3, now - self.stage_t0)
        r = float(rate) if rate is not None else (done / st_dt)
        pct = round(100.0 * done / max(1, total), 1) if total > 0 else 0.0
        eta = round(max(0, total - done) / max(1e-6, r), 1) if (total > 0 and r > 0) else None
        self.state.update({
            "done": int(done),
            "total": int(total),
            "pct": pct,
            "rate": round(r, 2),
            "eta_sec": eta,
            "elapsed_sec": round(now - self.t0, 2),
            "updated_utc": _utc_now(),
        })
        if unit is not None:
            self.state["unit"] = unit
        if metrics:
            self.state["metrics"].update(metrics)
        self._flush(emit_event=True, event_type="progress")

    def set_section(self, key: str, payload: dict) -> None:
        self.state[key] = payload
        self.state["elapsed_sec"] = round(time.perf_counter() - self.t0, 2)
        self.state["updated_utc"] = _utc_now()
        self._flush(emit_event=False)

    def complete(self, metrics: dict) -> None:
        now = time.perf_counter()
        prev_stage = self.state.get("stage")
        if prev_stage and prev_stage not in ("init", "complete", "error"):
            self.state["stage_timings_sec"][prev_stage] = round(now - self.stage_t0, 2)
        self.state.update({
            "state": "complete",
            "stage": "complete",
            "stage_idx": self.state["stages_total"],
            "pct": 100.0,
            "eta_sec": 0.0,
            "elapsed_sec": round(now - self.t0, 2),
            "updated_utc": _utc_now(),
        })
        self.state["metrics"].update(metrics)
        self._flush(emit_event=True, event_type="job_complete")

    def fail(self, error_msg: str) -> None:
        now = time.perf_counter()
        self.state.update({
            "state": "error",
            "error": str(error_msg),
            "elapsed_sec": round(now - self.t0, 2),
            "updated_utc": _utc_now(),
        })
        self._flush(emit_event=True, event_type="job_error")

    def _flush(self, emit_event: bool = False, event_type: str = "update") -> None:
        _atomic_write_json(self.status_path, self.state)
        if emit_event:
            ev = {
                "ts": self.state["updated_utc"],
                "event": event_type,
                "job": self.state["job"],
                "state": self.state["state"],
                "stage": self.state["stage"],
                "stage_idx": f"{self.state['stage_idx']}/{self.state['stages_total']}",
                "done": self.state["done"],
                "total": self.state["total"],
                "pct": self.state["pct"],
                "rate": self.state["rate"],
                "unit": self.state["unit"],
                "eta_sec": self.state["eta_sec"],
                "elapsed_sec": self.state["elapsed_sec"],
                "metrics": self.state["metrics"],
                "error": self.state["error"],
            }
            _append_jsonl(self.events_path, ev)
            if self.json_stdout:
                print(json.dumps(ev, separators=(",", ":")), flush=True)
        if self.on_update is not None:
            self.on_update(dict(self.state))


class BatchTelemetry:
    """Live library-wide status tracker across dozens of queued anime shows/episodes (`batch_status.json`)."""

    def __init__(self, out_root: Path, job_names: list[str]):
        self.out_root = Path(out_root)
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.status_path = self.out_root / "batch_status.json"
        self.events_path = self.out_root / "batch_events.jsonl"
        self.t0 = time.perf_counter()
        self.jobs: dict[str, dict[str, Any]] = {
            nm: {"name": nm, "state": "queued", "stage": "queued", "pct": 0.0, "pairs": 0, "tiles": 0, "ncc": 0.0, "bend99": 0.0, "hr_cleaned": False, "sec": 0.0, "error": None}
            for nm in job_names
        }
        self.order = list(job_names)
        self._flush(event={"event": "batch_start", "total_jobs": len(job_names)})

    def update_job(self, name: str, job_state: dict) -> None:
        m = job_state.get("metrics", {})
        rec = self.jobs.setdefault(name, {"name": name})
        rec.update({
            "state": job_state.get("state", "running"),
            "stage": f"{job_state.get('stage_idx', 0)}/{job_state.get('stages_total', 6)}:{job_state.get('stage', '')}",
            "done": job_state.get("done", 0),
            "total": job_state.get("total", 0),
            "pct": job_state.get("pct", 0.0),
            "rate": job_state.get("rate", 0.0),
            "unit": job_state.get("unit", ""),
            "eta_sec": job_state.get("eta_sec"),
            "pairs": m.get("pairs_kept", rec.get("pairs", 0)),
            "tiles": m.get("tiles_kept", m.get("tiles_cut", rec.get("tiles", 0))),
            "ncc": m.get("mean_edge_ncc", rec.get("ncc", 0.0)),
            "bend99": m.get("mean_bend_p99_px", rec.get("bend99", 0.0)),
            "hr_cleaned": m.get("hr_cleaned", rec.get("hr_cleaned", False)),
            "sec": job_state.get("elapsed_sec", rec.get("sec", 0.0)),
            "error": job_state.get("error"),
        })
        self._flush()

    def mark_done(self, name: str, manifest: dict, resumed: bool = False) -> None:
        rec = self.jobs.setdefault(name, {"name": name})
        rec.update({
            "state": "resumed" if resumed else "complete",
            "stage": "complete",
            "pct": 100.0,
            "eta_sec": 0.0,
            "shots": manifest.get("shots_matched", 0),
            "pairs": manifest.get("pairs_kept", 0),
            "tiles": manifest.get("tiles_kept", 0),
            "ncc": manifest.get("mean_edge_ncc", 0.0),
            "bend99": manifest.get("mean_bend_p99_px", 0.0),
            "hr_cleaned": bool(manifest.get("hr_cleaned", False)),
            "sec": manifest.get("elapsed_sec", 0.0),
            "error": None,
        })
        self._flush(event={"event": "job_done", "job": name, "resumed": resumed, "tiles": rec["tiles"], "pairs": rec["pairs"], "sec": rec["sec"]})

    def mark_error(self, name: str, err: str) -> None:
        rec = self.jobs.setdefault(name, {"name": name})
        rec.update({"state": "error", "stage": "error", "error": err})
        self._flush(event={"event": "job_error", "job": name, "error": err})

    def finish(self) -> None:
        self._flush(batch_state="complete", event={"event": "batch_complete"})

    def _flush(self, batch_state: str = "running", event: dict | None = None) -> None:
        vals = [self.jobs[nm] for nm in self.order]
        n_done = sum(1 for v in vals if v["state"] in ("complete", "resumed"))
        n_err = sum(1 for v in vals if v["state"] == "error")
        n_run = sum(1 for v in vals if v["state"] == "running")
        n_q = sum(1 for v in vals if v["state"] == "queued")
        tot_tiles = sum(int(v.get("tiles", 0)) for v in vals)
        tot_pairs = sum(int(v.get("pairs", 0)) for v in vals)
        payload = {
            "version": "celengine_v5",
            "state": batch_state,
            "updated_utc": _utc_now(),
            "elapsed_sec": round(time.perf_counter() - self.t0, 1),
            "summary": {
                "total_jobs": len(vals),
                "complete": n_done,
                "running": n_run,
                "queued": n_q,
                "error": n_err,
                "total_pairs": tot_pairs,
                "total_tiles": tot_tiles,
            },
            "jobs": vals,
        }
        _atomic_write_json(self.status_path, payload)
        if event is not None:
            _append_jsonl(self.events_path, {"ts": payload["updated_utc"], **event})


def inspect_status(target: Path) -> dict:
    """Load structured status from any batch root, single episode build dir, or collect output dir."""
    target = Path(target)
    if (target / "batch_status.json").exists():
        data = json.loads((target / "batch_status.json").read_text(encoding="utf-8"))
        # Merge live child status.json for any currently running job
        for j in data.get("jobs", []):
            cp = target / j["name"] / "status.json"
            if cp.exists() and j.get("state") == "running":
                try:
                    j["live"] = json.loads(cp.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return {"kind": "batch", "path": str(target.resolve()), "data": data}

    if (target / "status.json").exists():
        return {"kind": "job", "path": str(target.resolve()), "data": json.loads((target / "status.json").read_text(encoding="utf-8"))}

    if (target / "manifest.json").exists():
        m = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        return {"kind": "manifest", "path": str(target.resolve()), "data": {
            "job": target.name, "state": m.get("status", "complete"), "shots": m.get("shots_matched"),
            "pairs": m.get("pairs_kept"), "tiles": m.get("tiles_kept"), "ncc": m.get("mean_edge_ncc"),
            "bend99": m.get("mean_bend_p99_px"), "hr_cleaned": m.get("hr_cleaned", False),
            "elapsed_sec": m.get("elapsed_sec"), "rejected": m.get("rejected", {}),
        }}

    if (target / "dataset_manifest.json").exists():
        return {"kind": "collect", "path": str(target.resolve()), "data": json.loads((target / "dataset_manifest.json").read_text(encoding="utf-8"))}

    # Directory containing episode subfolders without batch_status.json
    subs = []
    if target.is_dir():
        for d in sorted(target.iterdir()):
            if not d.is_dir():
                continue
            if (d / "status.json").exists():
                st = json.loads((d / "status.json").read_text(encoding="utf-8"))
                subs.append({
                    "name": d.name, "state": st.get("state"), "stage": f"{st.get('stage_idx')}/{st.get('stages_total')}:{st.get('stage')}",
                    "pct": st.get("pct", 0.0), "pairs": st.get("metrics", {}).get("pairs_kept", 0),
                    "tiles": st.get("metrics", {}).get("tiles_kept", st.get("metrics", {}).get("tiles_cut", 0)),
                    "ncc": st.get("metrics", {}).get("mean_edge_ncc", 0.0), "bend99": st.get("metrics", {}).get("mean_bend_p99_px", 0.0),
                    "hr_cleaned": st.get("metrics", {}).get("hr_cleaned", False), "sec": st.get("elapsed_sec", 0.0), "error": st.get("error"),
                })
            elif (d / "manifest.json").exists():
                m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                subs.append({
                    "name": d.name, "state": m.get("status", "complete"), "stage": "complete", "pct": 100.0,
                    "pairs": m.get("pairs_kept", 0), "tiles": m.get("tiles_kept", 0), "ncc": m.get("mean_edge_ncc", 0.0),
                    "bend99": m.get("mean_bend_p99_px", 0.0), "hr_cleaned": m.get("hr_cleaned", False),
                    "sec": m.get("elapsed_sec", 0.0), "error": None,
                })
    return {"kind": "dir_scan", "path": str(target.resolve()), "data": {"jobs": subs}}


def format_status_table(info: dict) -> str:
    kind = info["kind"]
    d = info["data"]
    lines = [f"[CelEngine V5 Status | {kind}] {info['path']}"]
    if kind in ("batch", "dir_scan"):
        s = d.get("summary")
        if s:
            lines.append(
                f"  state={d.get('state')} elapsed={d.get('elapsed_sec')}s | "
                f"done={s['complete']}/{s['total_jobs']} run={s['running']} queue={s['queued']} err={s['error']} | "
                f"pairs={s['total_pairs']} tiles={s['total_tiles']}"
            )
        lines.append(f"  {'JOB':26s} {'STATE':8s} {'STAGE':22s} {'PROG':7s} {'PAIRS':6s} {'TILES':6s} {'NCC':6s} {'BEND':6s} {'CLN':3s} {'SEC':7s}")
        lines.append("  " + "-" * 105)
        for j in d.get("jobs", []):
            st = str(j.get("state", "?"))[:8]
            stg = str(j.get("stage", "?"))[:22]
            pct = f"{float(j.get('pct', 0.0)):5.1f}%"
            cln = "Y" if j.get("hr_cleaned") else "N"
            lines.append(
                f"  {str(j.get('name', '?'))[:26]:26s} {st:8s} {stg:22s} {pct:7s} "
                f"{int(j.get('pairs', 0)):6d} {int(j.get('tiles', 0)):6d} "
                f"{float(j.get('ncc', 0.0)):6.3f} {float(j.get('bend99', 0.0)):5.3f}p {cln:3s} {float(j.get('sec', 0.0)):6.1f}s"
            )
            if j.get("error"):
                lines.append(f"    ! ERROR: {j['error']}")
    elif kind == "job":
        lines.append(
            f"  job={d['job']} state={d['state']} stage={d['stage_idx']}/{d['stages_total']}:{d['stage']} "
            f"progress={d['done']}/{d['total']} ({d['pct']}%) rate={d['rate']} {d['unit']} eta={d['eta_sec']}s elapsed={d['elapsed_sec']}s"
        )
        if d.get("video"):
            lines.append(f"  video={json.dumps(d['video'])}")
        if d.get("metrics"):
            lines.append(f"  metrics={json.dumps(d['metrics'])}")
        if d.get("stage_timings_sec"):
            lines.append(f"  timings={json.dumps(d['stage_timings_sec'])}")
        if d.get("error"):
            lines.append(f"  ERROR: {d['error']}")
    else:
        lines.append(json.dumps(d, indent=2))
    return "\n".join(lines)
