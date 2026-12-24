"""Pure two-level Task -> Subtask hierarchy state machine for domstep-panel."""

from __future__ import annotations

import re
import time
from typing import Any

ESCALATION_STATES = ("thinking", "paused", "takeover", "confirm", "failed", "stopped", "visual")
ACTIVE_STATES = ("active", "retrying", "planning", *ESCALATION_STATES)
TERMINAL_STATES = ("done", "failed")


def _new_task(title: str, state: str = "pending", attempt: int = 1) -> dict[str, Any]:
    return {
        "title": title,
        "base_title": title,
        "state": state,
        "attempt": attempt,
        "inferred": False,
        "subtasks": [],
        "fail_reason": "",
        "started_ts": time.monotonic() if state in ACTIVE_STATES else None,
        "elapsed_s": None,
    }


def _work_state(task: dict[str, Any]) -> str:
    return "retrying" if int(task.get("attempt", 1)) > 1 else "active"


def _freeze_task(task: dict[str, Any], now: float) -> None:
    st_ts = task.get("started_ts")
    if st_ts is not None:
        task["elapsed_s"] = round(max(0.0, now - float(st_ts)), 1)
        task["started_ts"] = None
    state = task.get("state")
    if state in TERMINAL_STATES:
        kept: list[dict[str, Any]] = []
        for sub in task.get("subtasks") or []:
            st = sub.get("state")
            if st == "pending":
                continue
            if st in ACTIVE_STATES and st not in (*TERMINAL_STATES, "stopped"):
                sub["state"] = state
            kept.append(sub)
        task["subtasks"] = kept


def _ensure_task_started(task: dict[str, Any], now: float) -> None:
    if task.get("started_ts") is None and task.get("elapsed_s") is None:
        task["started_ts"] = now


class TaskTree:
    def __init__(self) -> None:
        self.goal = ""
        self.status = "planning"
        self.fail_source = ""
        self.llm_text = "Preparing panel"
        self.tasks: list[dict[str, Any]] = []
        self.active_task_idx = -1
        self.flat_runs: list[tuple[str, list[dict[str, Any]]]] = []
        self.run_started_ts: float | None = None
        self.run_ended_ts: float | None = None

    def reset(self) -> None:
        self.goal = ""
        self.status = "planning"
        self.fail_source = ""
        self.llm_text = "Preparing panel"
        self.tasks = []
        self.active_task_idx = -1
        self.flat_runs = []
        self.run_started_ts = None
        self.run_ended_ts = None

    def _touch_clock(self) -> float:
        now = time.monotonic()
        if self.run_started_ts is None:
            self.run_started_ts = now
        self.run_ended_ts = None
        return now

    def elapsed_seconds(self, now: float | None = None) -> float:
        if self.run_started_ts is None:
            return 0.0
        end = self.run_ended_ts if self.run_ended_ts is not None else (now if now is not None else time.monotonic())
        return max(0.0, end - self.run_started_ts)

    def unique_counts(self) -> tuple[int, int]:
        items = self.display_tasks()
        if not items:
            return (0, 0)
        latest: dict[str, dict[str, Any]] = {}
        for t in items:
            latest[self._base_key(t)] = t
        done_u = sum(1 for t in latest.values() if t["state"] == "done")
        return (done_u, len(latest))

    def summary(self) -> str:
        items = self.display_tasks()
        if not items:
            return ""
        order: list[str] = []
        seen: set[str] = set()
        for t in items:
            k = self._base_key(t)
            if k not in seen:
                seen.add(k)
                order.append(k)
        total_u = len(order)
        if 0 <= self.active_task_idx < len(items):
            cur_key = self._base_key(items[self.active_task_idx])
            cur_u = order.index(cur_key) + 1
        elif self.status in TERMINAL_STATES:
            cur_u = total_u
        else:
            done_u, _ = self.unique_counts()
            cur_u = min(total_u, done_u + 1)
        return f"Task {cur_u} of {total_u}"

    def retry_count(self) -> int:
        return sum(1 for t in self.tasks if int(t.get("attempt", 1)) > 1)

    def done_summary_text(self) -> str:
        from panel_layout import format_elapsed

        sub_cnt = sum(len(t.get("subtasks") or []) for t in self.display_tasks())
        steps = sub_cnt if sub_cnt > 0 else len(self.display_tasks())
        unit = "step" if steps == 1 else "steps"
        retries = self.retry_count()
        base = f"Done · {steps} {unit} · {format_elapsed(self.elapsed_seconds())}"
        if retries > 0:
            r_unit = "retry" if retries == 1 else "retries"
            return f"{base} · {retries} {r_unit}"
        return base

    def _base_key(self, task: dict[str, Any]) -> str:
        return str(task.get("base_title") or task.get("title") or "").strip().lower()

    def _find_task_idx(self, title: str) -> int | None:
        needle = title.strip().lower()
        if not needle:
            return None
        for i in range(len(self.tasks) - 1, -1, -1):
            if self._base_key(self.tasks[i]) == needle:
                return i
        if len(needle) >= 4:
            pat = re.compile(rf"(?<!\w){re.escape(needle)}(?!\w)")
            hits = []
            for i in range(len(self.tasks) - 1, -1, -1):
                key = self._base_key(self.tasks[i])
                if pat.search(key) or (len(key) >= 4 and re.search(rf"(?<!\w){re.escape(key)}(?!\w)", needle)):
                    hits.append(i)
            if hits and len({self._base_key(self.tasks[i]) for i in hits}) == 1:
                return hits[0]
        return None

    def apply_plan(
        self,
        goal: str | None,
        tasks: list[str] | None = None,
        active_task: str | None = None,
        done_tasks: list[str] | None = None,
        failed_tasks: list[str] | None = None,
    ) -> None:
        now = self._touch_clock()
        if goal and goal.strip():
            clean_goal = goal.strip()
            if self.goal and clean_goal.lower() != self.goal.lower():
                all_terminal = (not self.tasks) or all(t["state"] in TERMINAL_STATES for t in self.tasks)
                disjoint = (
                    bool(tasks)
                    and bool(self.tasks)
                    and all(self._find_task_idx(str(x).strip()) is None for x in tasks if str(x).strip())
                )
                if all_terminal or disjoint:
                    self.tasks = []
                    self.active_task_idx = -1
                    self.flat_runs = []
                    self.fail_source = ""
                    self.status = "planning"
                    self.run_started_ts = now
                    self.run_ended_ts = None
            self.goal = clean_goal

        if tasks:
            for raw in tasks:
                clean = str(raw).strip()
                if clean and self._find_task_idx(clean) is None:
                    self.tasks.append(_new_task(clean))

        if done_tasks:
            for raw in done_tasks:
                idx = self._find_task_idx(str(raw))
                if idx is not None:
                    self.tasks[idx]["state"] = "done"
                    self.tasks[idx]["inferred"] = False
                    _freeze_task(self.tasks[idx], now)

        act_key = active_task.strip().lower() if active_task and active_task.strip() else ""
        if failed_tasks:
            for raw in failed_tasks:
                clean_f = str(raw).strip()
                idx = self._find_task_idx(clean_f)
                if idx is None:
                    continue
                t = self.tasks[idx]
                if act_key and self._base_key(t) == act_key and int(t.get("attempt", 1)) > 1 and t["state"] not in TERMINAL_STATES:
                    continue
                t["state"] = "failed"
                t["inferred"] = False
                _freeze_task(t, now)

        if active_task and active_task.strip():
            clean_act = active_task.strip()
            idx = self._find_task_idx(clean_act)
            if idx is None:
                self.tasks.append(_new_task(clean_act))
                self._activate_task(len(self.tasks) - 1)
            elif self.tasks[idx].get("inferred"):
                self.tasks[idx]["inferred"] = False
                self.tasks[idx]["state"] = "active"
                self.tasks[idx]["attempt"] = 1
                self.tasks[idx]["elapsed_s"] = None
                _ensure_task_started(self.tasks[idx], now)
                self.active_task_idx = idx
            elif self.tasks[idx]["state"] in TERMINAL_STATES:
                self._spawn_retry_task(idx)
            else:
                self._activate_task(idx)

        if self.tasks and not (0 <= self.active_task_idx < len(self.tasks)):
            next_idx = next((i for i, t in enumerate(self.tasks) if t["state"] not in TERMINAL_STATES), len(self.tasks) - 1)
            self.active_task_idx = next_idx

    def _activate_task(self, idx: int) -> None:
        now = time.monotonic()
        for i in range(idx):
            t = self.tasks[i]
            if t["state"] not in TERMINAL_STATES:
                if t["state"] == "pending" and not (t.get("subtasks") or []):
                    t["inferred"] = True
                t["state"] = "done"
                _freeze_task(t, now)
        self.tasks[idx]["state"] = _work_state(self.tasks[idx])
        self.tasks[idx]["inferred"] = False
        _ensure_task_started(self.tasks[idx], now)
        self.active_task_idx = idx

    def _spawn_retry_task(self, idx: int) -> None:
        now = time.monotonic()
        cur = self.active_task_idx
        prev = self.tasks[idx]
        base_title = str(prev.get("base_title") or prev["title"])
        if 0 <= cur < len(self.tasks) and cur != idx and self.tasks[cur]["state"] not in (*TERMINAL_STATES, "pending"):
            if idx < cur:
                self.tasks[cur]["state"] = "failed"
                self.tasks[cur]["fail_reason"] = f'Stopped early to redo “{base_title}”'
            else:
                self.tasks[cur]["state"] = "done"
            _freeze_task(self.tasks[cur], now)
        insert_at = min(len(self.tasks), max(idx, cur) + 1)
        next_attempt = int(prev.get("attempt", 1)) + 1
        self.tasks.insert(insert_at, _new_task(base_title, state="retrying", attempt=next_attempt))
        self.active_task_idx = insert_at

    def _upsert_subtasks(self, tidx: int, rid: str, rows: list[dict[str, Any]]) -> None:
        subs = self.tasks[tidx]["subtasks"]
        matches = [i for i, s in enumerate(subs) if s.get("run_id") == rid]
        if matches:
            new_l = {str(r.get("label") or "").strip().lower() for r in rows if str(r.get("label") or "").strip()}
            subs[:] = [s for s in subs[:matches[0]] if s.get("state") == "done" or str(s.get("label") or "").strip().lower() not in new_l] + rows + subs[matches[-1] + 1:]
        else:
            prev_rid = subs[-1].get("run_id") if subs else None
            prev_aborted = prev_rid is not None and any(
                s.get("run_id") == prev_rid and s.get("state") != "done" for s in subs
            )
            new_labels = {
                str(r.get("label") or "").strip().lower()
                for r in rows
                if str(r.get("label") or "").strip()
            }
            kept: list[dict[str, Any]] = []
            for sub in subs:
                st = sub.get("state")
                if st == "pending":
                    continue
                norm = str(sub.get("label") or "").strip().lower()
                if norm in new_labels and (
                    st != "done"
                    or (prev_aborted and sub.get("run_id") == prev_rid)
                    or norm.startswith(("fill ", "select "))
                ):
                    continue
                if st in ACTIVE_STATES and st not in (*TERMINAL_STATES, "stopped"):
                    sub["state"] = "failed"
                kept.append(sub)
            subs[:] = kept + rows

    def apply_run_state(
        self,
        run_id: str | None,
        steps: list[dict[str, Any]],
        active_index: int,
        status: str,
        llm_text: str | None,
        task: str | None = None,
    ) -> None:
        if llm_text is not None:
            self.llm_text = str(llm_text)
        now = self._touch_clock()
        rid = (run_id or "__default__").strip() or "__default__"
        if task and task.strip():
            existing_idx = self._find_task_idx(task)
            same_run = existing_idx is not None and any(
                s.get("run_id") == rid for s in self.tasks[existing_idx]["subtasks"]
            )
            if same_run and existing_idx is not None:
                self.active_task_idx = existing_idx
            else:
                self.apply_plan(None, None, active_task=task)
        st = str(status or "running")
        norm_rows = [
            {"run_id": rid, "label": str(s.get("label") or ""), "state": str(s.get("state") or "pending")}
            for s in steps
        ]
        if self.tasks:
            tidx = (
                self.active_task_idx
                if 0 <= self.active_task_idx < len(self.tasks)
                else next((i for i, t in enumerate(self.tasks) if t["state"] not in TERMINAL_STATES), len(self.tasks) - 1)
            )
            self.active_task_idx = tidx
            is_new_run = not any(s.get("run_id") == rid for s in self.tasks[tidx]["subtasks"])
            if not (task and task.strip()) and self.tasks[tidx]["state"] in TERMINAL_STATES and is_new_run:
                self._spawn_retry_task(tidx)
                tidx = self.active_task_idx
            if norm_rows:
                self._upsert_subtasks(tidx, rid, norm_rows)
            if st in ESCALATION_STATES:
                self.status = st
                self.tasks[tidx]["state"] = st
                if st == "failed":
                    self.fail_source = "engine"
                    if llm_text:
                        self.tasks[tidx]["fail_reason"] = str(llm_text).strip()
                    _freeze_task(self.tasks[tidx], now)
                else:
                    self.fail_source = ""
            elif st == "done":
                self.fail_source = ""
                if self.tasks[tidx]["state"] not in TERMINAL_STATES:
                    self.tasks[tidx]["state"] = _work_state(self.tasks[tidx])
                self.status = "thinking"
                if llm_text is None or not str(llm_text).strip():
                    self.llm_text = "Planning next step"
            else:
                self.fail_source = ""
                ws = _work_state(self.tasks[tidx])
                self.status = "retrying" if (ws == "retrying" and st in ("running", "active")) else st
                if st == "planning":
                    self.tasks[tidx]["state"] = "planning"
                else:
                    self.tasks[tidx]["state"] = ws
                _ensure_task_started(self.tasks[tidx], now)
        else:
            replaced = False
            for i, (existing_id, _) in enumerate(self.flat_runs):
                if existing_id == rid:
                    self.flat_runs[i] = (rid, norm_rows)
                    replaced = True
                    break
            if not replaced:
                self.flat_runs.append((rid, norm_rows))
            self.fail_source = "engine" if st == "failed" else ""
            self.status = st

    def apply_status(self, status: str, llm_text: str | None = None, active_step: str | None = None) -> None:
        now = time.monotonic()
        if self.run_started_ts is None:
            self.run_started_ts = now
        if status:
            self.status = str(status)
        if status not in ("done", "stopped"):
            self.run_ended_ts = None
        if llm_text is not None:
            self.llm_text = str(llm_text)
        elif active_step and self.tasks and not self.llm_text.strip():
            self.llm_text = str(active_step)

        if self.status == "failed":
            self.fail_source = "overlay"
            if self.tasks:
                idx = self.active_task_idx if 0 <= self.active_task_idx < len(self.tasks) else len(self.tasks) - 1
                self.tasks[idx]["state"] = "failed"
                _freeze_task(self.tasks[idx], now)
                if llm_text:
                    self.tasks[idx]["fail_reason"] = str(llm_text).strip()
        elif self.status == "done" and self.tasks:
            upto = self.active_task_idx if 0 <= self.active_task_idx < len(self.tasks) else len(self.tasks) - 1
            for i in range(upto + 1):
                if self.tasks[i]["state"] not in TERMINAL_STATES:
                    self.tasks[i]["state"] = "done"
                    _freeze_task(self.tasks[i], now)
            next_pending = next((i for i, t in enumerate(self.tasks) if t["state"] not in TERMINAL_STATES), None)
            if next_pending is None:
                latest_by_base: dict[str, dict[str, Any]] = {}
                for t in self.tasks:
                    latest_by_base[self._base_key(t)] = t
                has_unresolved_fail = any(t["state"] == "failed" for t in latest_by_base.values())
                self.status = "failed" if has_unresolved_fail else "done"
                self.fail_source = "overlay" if has_unresolved_fail else ""
                self.active_task_idx = len(self.tasks) - 1
                self.run_ended_ts = now
            else:
                self.fail_source = ""
                self.status = "thinking"
                self.active_task_idx = next_pending
                self.llm_text = self.llm_text.strip() or "Planning next step"
        elif self.status in ("done", "stopped"):
            self.fail_source = ""
            self.run_ended_ts = now
        elif active_step and not self.tasks and not self.flat_runs:
            self.fail_source = ""
            rst = self.status if self.status in ("planning", "done", *ESCALATION_STATES) else "active"
            self.flat_runs.append(("__status__", [{"run_id": "__status__", "label": str(active_step), "state": rst}]))
        else:
            self.fail_source = ""

    def clear_paused(self, llm_text: str | None = None) -> None:
        if self.status in ("paused", "takeover"):
            self.status = "thinking"
        if llm_text is not None:
            self.llm_text = str(llm_text)
        if self.tasks and 0 <= self.active_task_idx < len(self.tasks):
            cur = self.tasks[self.active_task_idx]
            if cur["state"] in ("paused", "takeover"):
                cur["state"] = _work_state(cur)
                if cur["state"] == "retrying":
                    self.status = "retrying"
            for sub in cur["subtasks"]:
                if sub.get("state") in ("paused", "takeover"):
                    sub["state"] = "active"
        for _, rows in self.flat_runs:
            for row in rows:
                if row.get("state") in ("paused", "takeover"):
                    row["state"] = "active"

    def display_tasks(self) -> list[dict[str, Any]]:
        if self.tasks:
            return self.tasks
        out: list[dict[str, Any]] = []
        for _, rows in self.flat_runs:
            for r in rows:
                out.append({"title": r.get("label", ""), "state": r.get("state", "pending"), "subtasks": []})
        return out

    def progress(self) -> tuple[int, int]:
        items = self.display_tasks()
        total = len(items)
        if total == 0:
            return (0, 0)
        done_cnt = sum(1 for t in items if t["state"] == "done")
        if self.status in TERMINAL_STATES and all(t["state"] in TERMINAL_STATES for t in items):
            return (total, total)
        if self.tasks:
            if 0 <= self.active_task_idx < total:
                return (self.active_task_idx + 1, total)
            return (min(total, done_cnt + 1), total)
        idx = next((i for i, t in enumerate(items) if t["state"] in ACTIVE_STATES), None)
        return (idx + 1 if idx is not None else min(total, done_cnt + 1), total)

    def snapshot(self) -> dict[str, Any]:
        cur, total = self.progress()
        return {
            "goal": self.goal,
            "status": self.status,
            "fail_source": self.fail_source,
            "elapsed_s": round(self.elapsed_seconds(), 1),
            "progress": [cur, total],
            "active_task_idx": self.active_task_idx,
            "tasks": [
                {
                    "title": t["title"],
                    "base_title": str(t.get("base_title") or t["title"]),
                    "state": t["state"],
                    "attempt": int(t.get("attempt", 1)),
                    "attempts": int(t.get("attempt", 1)),
                    "inferred": bool(t.get("inferred", False)),
                    "fail_reason": str(t.get("fail_reason") or ""),
                    "elapsed_s": t.get("elapsed_s"),
                    "subtasks": [dict(s) for s in t["subtasks"]],
                }
                for t in self.display_tasks()
            ],
        }
