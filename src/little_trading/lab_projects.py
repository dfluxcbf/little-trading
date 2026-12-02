"""Lab experimentation projects (REQ-000000049): the user writes a project's goals in the web app, and Claude implements
them as lab work through a little-workshop agent run.

A project is a title and goals, stored in `<data dir>/lab/projects.db`, apart from the live database. Asking Claude
starts `lws agent run-task` on a new feature branch of little-trading with manual review: Claude writes the code, tests
and card on that branch and nothing reaches `dev` until the user finishes it in little-workshop. The brief keeps the
work in the lab (a service under `lab/services/`, its card and its tests) and out of the live engine, server and
portfolio. The run's status, branch and summary are read back from `lws agent runs`.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import threading
import time
from datetime import datetime, timezone
from typing import Callable

PROJECT_ID = "little-trading"
MAX_TITLE = 120
MAX_GOALS = 20_000
ACTIVE = ("queued", "running", "awaiting_finish")  # a run still going or waiting for the user's review
REFRESH_SECONDS = 20

BRIEF = """Lab experimentation project "{title}" (project {id} of the little-trading web app's Lab > Projects page).

The user's goals:

{goals}

Implement these goals as lab work for training, testing and evaluating decision making:
- Read docs/design.md, docs/architecture.md (section "The lab") and docs/plans/improvements-lab.md first, and follow the lab's rules.
- Put the work in the lab: a service module under src/little_trading/lab/services/ (registered in the lab's catalog), its
  experiment card under docs/lab/cards/ (check it with `little-trading lab card check FILE`) and unit tests under
  tests/unit/ that run without the network. Reuse lab/hypothesis.py, lab/compare.py, lab/splits.py and Ctx.window()
  for training, testing and evaluation; count every variant in the trial ledger; never read the holdout.
- Never change the live engine, server, store, portfolio or web app, never place an order, and keep restricted
  issuers out (restricted.py).
- Register a requirement for the behaviour, tag the tests with it and cite it in the commit.
- Run `python3 -m pytest tests/unit` and report the results, what the experiment measures, and how the user runs it
  (`little-trading lab service create <id> --catalog`, then start it). Say plainly what you could not do.
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ProjectError(ValueError):
    """A request the projects refuse: shown to the user as it is."""


def _lws() -> str:
    return shutil.which("lws") or os.path.expanduser("~/.local/bin/lws")


class LwsRunner:
    """Starts and reads little-workshop agent runs with the `lws` command line."""

    def __init__(self, lws: str | None = None, timeout: float = 60.0):
        self.lws, self.timeout = lws or _lws(), timeout

    def _call(self, *args: str) -> dict | list:
        try:
            done = subprocess.run([self.lws, *args], capture_output=True, text=True, timeout=self.timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ProjectError(f"little-workshop could not be reached: {exc}") from exc
        try:
            return json.loads(done.stdout)
        except json.JSONDecodeError:
            raise ProjectError((done.stderr or done.stdout).strip()[:500] or f"lws exited {done.returncode}") from None

    def start(self, title: str, description: str) -> dict:
        """The Job little-workshop created: its `id`, `status` and, once dispatched, `result.run_id`."""
        job = self._call("agent", "run-task", "--project-id", PROJECT_ID, "--title", title, "--description", description,
                         "--intent", "task", "--review-mode", "manual", "--branch-mode", "new", "--branch-type", "feature")
        if not isinstance(job, dict) or not job.get("id"):
            raise ProjectError(f"little-workshop did not accept the run: {str(job)[:300]}")
        return job

    def runs(self) -> list[dict]:
        out = self._call("agent", "runs", "--project-id", PROJECT_ID)
        return out if isinstance(out, list) else []


SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    goals TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft',
    created TEXT NOT NULL,
    updated TEXT NOT NULL,
    job_id TEXT,
    run_id TEXT,
    branch TEXT,
    summary TEXT,
    report TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS project_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    ts TEXT NOT NULL,
    goals TEXT NOT NULL,
    job_id TEXT,
    run_id TEXT,
    status TEXT
);
"""


class Projects:
    """The projects of the Lab > Projects page. `runner` starts and reads the agent runs (injected in tests)."""

    def __init__(self, directory: str, runner=None, clock: Callable[[], float] = time.monotonic):
        os.makedirs(os.path.join(directory, "lab"), exist_ok=True)
        self.path = os.path.join(directory, "lab", "projects.db")
        self.runner = runner or LwsRunner()
        self.clock = clock
        self._lock = threading.Lock()
        self._refreshed = None
        with self._db() as db:
            db.executescript(SCHEMA)

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def _get(self, db, pid) -> dict:
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            raise ProjectError("no such project") from None
        row = db.execute("SELECT * FROM projects WHERE id = ?", [pid]).fetchone()
        if row is None:
            raise ProjectError("no such project")
        return dict(row)

    @staticmethod
    def _clean(title, goals) -> tuple[str, str]:
        title, goals = str(title or "").strip(), str(goals or "").strip()
        if not title:
            raise ProjectError("a project needs a title")
        if not goals:
            raise ProjectError("a project needs goals")
        if len(title) > MAX_TITLE or len(goals) > MAX_GOALS:
            raise ProjectError(f"the title is at most {MAX_TITLE} characters and the goals {MAX_GOALS}")
        return title, goals

    def create(self, title, goals) -> dict:
        title, goals = self._clean(title, goals)
        with self._lock, self._db() as db:
            ts = now_iso()
            cur = db.execute("INSERT INTO projects (title, goals, created, updated) VALUES (?, ?, ?, ?)",
                             [title, goals, ts, ts])
            return self._get(db, cur.lastrowid)

    def update(self, pid, title, goals) -> dict:
        title, goals = self._clean(title, goals)
        with self._lock, self._db() as db:
            p = self._get(db, pid)
            if p["status"] in ACTIVE:
                raise ProjectError("the goals cannot change while Claude's run is going or waiting for review")
            db.execute("UPDATE projects SET title = ?, goals = ?, updated = ? WHERE id = ?", [title, goals, now_iso(), p["id"]])
            return self._get(db, p["id"])

    def delete(self, pid) -> None:
        with self._lock, self._db() as db:
            p = self._get(db, pid)
            if p["status"] in ACTIVE:
                raise ProjectError("a project cannot be deleted while Claude's run is going or waiting for review")
            db.execute("DELETE FROM project_runs WHERE project_id = ?", [p["id"]])
            db.execute("DELETE FROM projects WHERE id = ?", [p["id"]])

    def run(self, pid) -> dict:
        """Asks Claude to implement the goals: one little-workshop agent run on a new branch, under manual review."""
        with self._lock, self._db() as db:
            p = self._get(db, pid)
            if p["status"] in ACTIVE:
                raise ProjectError("Claude is already working on this project, or its run waits for your review")
            brief = BRIEF.format(title=p["title"], id=p["id"], goals=p["goals"])
            try:
                job = self.runner.start(f"Lab project: {p['title']}", brief)
            except ProjectError as exc:
                db.execute("UPDATE projects SET status = 'error', error = ?, updated = ? WHERE id = ?",
                           [str(exc), now_iso(), p["id"]])
                db.commit()  # kept although the request fails
                raise
            run_id = (job.get("result") or {}).get("run_id")
            failed = job.get("status") in ("failed", "cancelled")
            status = "error" if failed else "running" if run_id else "queued"
            error = (job.get("error") or "little-workshop refused the run") if failed else None
            db.execute("UPDATE projects SET status = ?, job_id = ?, run_id = ?, branch = NULL, summary = NULL,"
                       " report = NULL, error = ?, updated = ? WHERE id = ?",
                       [status, job["id"], run_id, error, now_iso(), p["id"]])
            db.execute("INSERT INTO project_runs (project_id, ts, goals, job_id, run_id, status) VALUES (?, ?, ?, ?, ?, ?)",
                       [p["id"], now_iso(), p["goals"], job["id"], run_id, status])
            self._refreshed = None
            if failed:
                db.commit()
                raise ProjectError(error)
            return self._get(db, p["id"])

    def refresh(self, force: bool = False) -> None:
        """Reads the status of the active runs from little-workshop, at most every REFRESH_SECONDS."""
        with self._lock, self._db() as db:
            active = [dict(r) for r in db.execute(
                f"SELECT * FROM projects WHERE status IN ({','.join('?' * len(ACTIVE))})", ACTIVE)]
            if not active or (not force and self._refreshed is not None
                              and self.clock() - self._refreshed < REFRESH_SECONDS):
                return
            self._refreshed = self.clock()
            try:
                runs = self.runner.runs()
            except ProjectError:
                return  # little-workshop down: the page shows the last known status
            by_job = {r.get("job_id"): r for r in runs}
            by_id = {r.get("id"): r for r in runs}
            for p in active:
                r = by_id.get(p["run_id"]) or by_job.get(p["job_id"])
                if r is None:
                    continue
                db.execute("UPDATE projects SET status = ?, run_id = ?, branch = ?, summary = ?, report = ?, updated = ?"
                           " WHERE id = ?", [r.get("status") or p["status"], r.get("id"), r.get("branch"),
                                             r.get("summary"), r.get("report"), now_iso(), p["id"]])
                db.execute("UPDATE project_runs SET run_id = ?, status = ? WHERE job_id = ?",
                           [r.get("id"), r.get("status"), p["job_id"]])

    def list(self) -> list[dict]:
        self.refresh()
        with self._db() as db:
            projects = [dict(r) for r in db.execute("SELECT * FROM projects ORDER BY id DESC")]
            for p in projects:
                p["runs"] = [dict(r) for r in db.execute(
                    "SELECT ts, job_id, run_id, status FROM project_runs WHERE project_id = ? ORDER BY id DESC", [p["id"]])]
        return projects
