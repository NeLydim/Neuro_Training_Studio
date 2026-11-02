from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from neuro_trainer.tasks import TaskCancelled, TaskManager
from neuro_trainer.workspace import Workspace


class TaskManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.manager = TaskManager(Workspace(Path(self.temporary.name) / "workspace"))

    def tearDown(self) -> None:
        self.manager.close()
        self.temporary.cleanup()

    def wait(self, task_id: str, status: str = "done", timeout: float = 5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            record = self.manager.get(task_id)
            if record.status == status:
                return record
            time.sleep(0.01)
        self.fail(f"task {task_id} did not reach {status}: {self.manager.get(task_id)}")

    def test_jobs_run_sequentially_and_persist_results(self) -> None:
        events = []
        active = []

        def work(name):
            def run(context):
                active.append(name)
                self.assertEqual(len(active), 1)
                time.sleep(0.05)
                events.append(name)
                active.clear()
                return {"name": name}
            return run

        first = self.manager.submit("test", "first", work("first"))
        second = self.manager.submit("test", "second", work("second"))
        self.wait(first)
        self.wait(second)
        self.assertEqual(events, ["first", "second"])
        self.assertEqual(self.manager.get(second).result, {"name": "second"})

    def test_failure_is_saved_with_error(self) -> None:
        def fail(context):
            raise ValueError("synthetic failure")

        task_id = self.manager.submit("test", "failure", fail)
        record = self.wait(task_id, "failed")
        self.assertIn("synthetic failure", record.message)
        self.assertIn("ValueError", record.error)

    def test_cancellation_is_cooperative(self) -> None:
        started = time.monotonic()

        def long_job(context):
            while True:
                time.sleep(0.01)
                context.check_cancelled()

        task_id = self.manager.submit("test", "long", long_job)
        time.sleep(0.08)
        self.manager.cancel(task_id)
        self.wait(task_id, "cancelled")
        self.assertLess(time.monotonic() - started, 3)

    def test_running_task_is_interrupted_after_manager_restart(self) -> None:
        task_id = self.manager.submit("test", "queued", lambda context: {})
        self.manager._update(task_id, status="running")
        self.manager.close()
        restarted = TaskManager(self.manager.workspace)
        try:
            self.assertEqual(restarted.get(task_id).status, "interrupted")
        finally:
            restarted.close()


if __name__ == "__main__":
    unittest.main()
