"""No Docker, credentials, or provider required for launcher unit tests."""
import contextlib
from datetime import datetime
import io
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from simbench.harbor import entry


TASK = "pendulum_length_period"


class HarborEntrypointTest(unittest.TestCase):
    def setUp(self):
        self.binary = "/tmp/labatlas-harbor-test-binary"
        self.version_result = subprocess.CompletedProcess([], 0, "harbor 0.23.0\n", "")

    def invoke(self, *args, version=None, resources=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(entry.shutil, "which", return_value=self.binary), \
                patch.object(entry.subprocess, "run", side_effect=[
                    version or self.version_result,
                    resources or subprocess.CompletedProcess([], 0, "", ""),
                ]) as call, \
                patch.object(entry, "run_job", return_value=0) as execve, \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = entry.main(["--harbor-bin", self.binary, *args])
        return status, stdout.getvalue(), stderr.getvalue(), call, execve

    def test_public_modes_and_model_selection(self):
        settings = {
            "LABATLAS_AUTH": "subscription",
            "LABATLAS_AUTH_JSON": "/example/auth.json",
            "LABATLAS_MODEL_GATEWAY": "https://gateway.example",
            "LABATLAS_REASONING_EFFORT": "high",
        }
        args = ["--task", TASK, "--standard"]
        prefix = ["--harbor-bin", str(entry.BUNDLED_HARBOR), "--task", TASK]
        with patch.dict(entry.os.environ, settings), patch.object(entry, "main", return_value=0) as launch:
            self.assertTrue(settings.keys().isdisjoint(entry.cli_environment()))
            self.assertEqual(entry.public_main("run", ["-t", TASK, "--standard", "-a", "codex", "-m", "openai/synthetic", "-r", "xhigh"]), 0)
            launch.assert_called_once_with([
                *prefix, "--agent", "codex", "--model", "openai/synthetic", "--reasoning-effort", "xhigh",
                "--auth", "subscription", "--model-gateway", "https://gateway.example",
                "--credential-file", "/example/auth.json",
            ])
            launch.reset_mock()
            self.assertEqual(entry.public_main("check", [*args, "--model", "oracle"]), 0)
            launch.assert_called_once_with([*prefix, "--check", "--agent", "oracle"])
            launch.reset_mock()
            self.assertEqual(entry.public_main("check", [*args, "--agent", "oracle"]), 0)
            launch.assert_called_once_with([*prefix, "--check", "--agent", "oracle"])
            launch.reset_mock()
            self.assertEqual(entry.public_main("run", ["-t", TASK, "-a", "oracle"]), 0)
            launch.assert_called_once_with([*prefix, "--agent", "oracle"])
            launch.reset_mock()
            self.assertEqual(entry.public_main("run", ["-t", TASK, "-m", "openai/synthetic", "-r", "high"]), 0)
            launch.assert_called_once_with([
                *prefix, "--agent", "codex", "--model", "openai/synthetic", "--reasoning-effort", "high",
                "--auth", "subscription", "--model-gateway", "https://gateway.example",
                "--credential-file", "/example/auth.json",
            ])
            launch.reset_mock()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                entry.public_main("run", ["--task", TASK, "--privileged", "--model", "oracle"])
            self.assertEqual(exc.exception.code, 2)
            launch.assert_not_called()
            for model_args in (["--model", "openai/synthetic"], ["--model", "oracle", "--reasoning-effort", "high"]):
                with self.subTest(model_args=model_args), contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
                    entry.public_main("check", [*args, *model_args])
                self.assertIn("--reasoning-effort", error.getvalue())
            for agent, model in (("oracle", "openai/synthetic"), ("codex", "oracle")):
                with self.subTest(agent=agent), contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
                    entry.public_main("check", [*args, "-a", agent, "-m", model])
                self.assertIn("--model", error.getvalue())
            launch.assert_not_called()

    def test_check_does_not_launch(self):
        status, output, _, called, execve = self.invoke("--task", "005", "--check")
        self.assertEqual(status, 0)
        self.assertIn("No container, login, or model", output)
        self.assertIn("Still unverified", output)
        self.assertEqual(called.call_args.args[0], [self.binary, "--version"])
        execve.assert_not_called()

    def test_all_tasks_are_explicit_and_task_ids_can_be_repeated(self):
        cases = [
            (["--task", "all"], entry.suite_tasks(None)),
            (["--task", "005", "--task", "lever_balance"], entry.suite_tasks([TASK, "lever_balance"])),
        ]
        for args, tasks in cases:
            with self.subTest(args=args), patch.object(entry, "reserve_output_run") as run, \
                    patch.object(entry, "run_suite", return_value=0) as batch:
                status, _, _, _, launch = self.invoke(*args)
                self.assertEqual(status, 0)
                frozen = batch.call_args.args[3]
                snapshot = Path(batch.call_args.args[1]["LABATLAS_HARBOR_INPUTS"])
                self.assertEqual(frozen, {task: snapshot / path.parent.name / path.name for task, path in tasks.items()})
                self.assertEqual(batch.call_args.args[2], run.return_value)
                launch.assert_not_called()

    def test_task_option_is_required(self):
        with contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit) as exc:
            entry.main(["--check"])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("--task", error.getvalue())

    def test_oracle_all_checks_solutions_and_dispatches_each_task(self):
        status, out, _, _, launch = self.invoke("--task", "all", "--agent", "oracle", "--check")
        self.assertEqual(status, 0)
        self.assertIn("Selected tasks:", out)
        self.assertIn("005_pendulum_length_and_period", out)
        launch.assert_not_called()
        tasks = entry.suite_tasks(["001", "005"])
        with patch.object(entry, "suite_tasks", return_value=tasks), \
                patch.object(entry, "run_oracle_batch", return_value=0) as batch:
            status, _, _, _, launch = self.invoke("--task", "all", "--agent", "oracle")
            self.assertEqual(status, 0)
            self.assertEqual(batch.call_args.args[1], tasks)
            args = batch.call_args.args[0]
            launch.assert_not_called()
        with patch.object(entry, "run_selected", side_effect=[2, 0]) as select:
            self.assertEqual(entry.run_oracle_batch(args, tasks), 2)
            self.assertEqual([call.args[0].task for call in select.call_args_list],
                             [[path.name] for path in tasks.values()])

    def test_model_runs_use_the_standard_output_directory(self):
        for selected, output_task, effort, name in (
            (["--task", TASK], "005_pendulum_length_and_period", [], "codex_synthetic"),
            (["--task", "003_lever_balance"], "003_lever_balance", ["--reasoning-effort", "high"], "codex_synthetic-high"),
            (["--task", "all"], "suite", ["--reasoning-effort", "xhigh"], "codex_synthetic-xhigh"),
        ):
            with self.subTest(output_task=output_task):
                status, output, _, _, run_job = self.invoke(
                    "--check", "-a", "codex", "-m", "openai/synthetic", *selected, *effort,
                )
                expected = entry.ROOT / "output" / "harbor" / output_task / "standard" / name
                self.assertEqual(status, 0)
                self.assertIn(f"Publication directory: {expected}\n", output)
                run_job.assert_not_called()
        raw = entry.ROOT / ".runtime" / "harbor" / "jobs"
        self.assertNotEqual(entry.unique_job(raw), entry.unique_job(raw))

    def test_dated_publication_uses_sibling_directories(self):
        scratch = entry.ROOT / ".runtime" / "harbor"
        with TemporaryDirectory(dir=scratch, prefix="dated-publication-test-") as tmp:
            base = Path(tmp) / "standard" / "codex_synthetic"
            instant = datetime(2026, 11, 24, 14, 5, 6, 123456)
            with patch.object(entry, "datetime") as clock:
                clock.now.return_value = instant
                first = entry.reserve_output_run(base)
                second = entry.reserve_output_run(base)
            self.assertEqual(first.name, "2026-11-24_14-05-06")
            self.assertEqual(second.name, "2026-11-24_14-05-06.123456")
            self.assertTrue(first.is_dir())
            fake_trial = base / "synthetic-raw-trial"
            with patch.object(entry, "publication_directory", return_value=base), \
                    patch.object(entry, "native_connection"), \
                    patch.object(entry, "effective_config", return_value={"seed": 42}), \
                    patch.object(entry, "verified_trial", return_value=(fake_trial, 0)) as verified, \
                    patch.object(entry, "publish_agent_output") as publish:
                status, _, _, _, run_job = self.invoke("--task", TASK, "-a", "codex", "-m", "openai/synthetic")
            self.assertEqual(status, 0)
            raw = run_job.call_args.args[2]
            self.assertEqual(raw.name, "harbor")
            self.assertEqual(raw.parent.parent, base)
            self.assertTrue(raw.parent.is_dir())
            snapshot = Path(run_job.call_args.args[1]["LABATLAS_HARBOR_INPUTS"])
            verified.assert_called_once_with(raw, TASK, task_dir=snapshot / entry.task_directory(TASK).relative_to(entry.ROOT))
            publish.assert_called_once_with(fake_trial, raw.parent / "published", 0, configuration={"seed": 42})

    def test_codex_session_dates_are_flattened_after_native_exit(self):
        scratch = entry.ROOT / ".runtime" / "harbor"
        with TemporaryDirectory(dir=scratch, prefix="session-archive-test-") as tmp:
            job = Path(tmp) / "job"
            sessions = job / "trial__1" / "agent" / "sessions"
            native = sessions / "2026" / "11" / "24"
            collision = sessions / "2026" / "11" / "25"
            existing = sessions / "2026-11-25"
            text = b'{"type":"session_meta"}\n'
            name = "rollout-2026-11-24T14-17-28-test.jsonl"

            def finish_native_job():
                for path in (native, collision, existing):
                    path.mkdir(parents=True)
                    (path / name).write_bytes(text)
                return 0

            stdout = io.StringIO()
            with patch.object(entry.subprocess, "Popen") as launch, contextlib.redirect_stderr(stdout):
                launch.return_value.__enter__.return_value.wait.side_effect = finish_native_job
                self.assertEqual(entry.run_job([self.binary, "-a", entry.CODEX], {}, job), 0)
                entry.flatten_codex_sessions(sessions.parents[1])

            self.assertEqual((sessions / "2026-11-24" / name).read_bytes(), text)
            self.assertFalse(native.exists())
            self.assertEqual((collision / name).read_bytes(), text)
            self.assertEqual((existing / name).read_bytes(), text)

    def test_nop_execs_official_harbor_command(self):
        _, _, _, _, execve = self.invoke("--task", TASK)
        self.assertEqual(execve.call_args.args[2].parent, entry.ROOT / ".runtime" / "harbor" / "jobs")
        snapshot = Path(execve.call_args.args[1]["LABATLAS_HARBOR_INPUTS"])
        self.assertEqual(execve.call_args.args[0], [
            self.binary, "run", "-p", str(snapshot / entry.task_directory(TASK).relative_to(entry.ROOT)),
            "-e", "docker", "-n", "1", "-a", "nop",
        ])

    def test_missing_cpu_quota_stops_before_running_harbor(self):
        resources = subprocess.CompletedProcess([], 1, "", "Docker cannot enforce the task CPU limit.")
        status, _, error, called, run_job = self.invoke("--task", TASK, resources=resources)
        self.assertEqual(status, 2)
        self.assertIn("cannot enforce the task CPU limit", error)
        self.assertEqual(called.call_args.args[0], [str(entry.ROOT / "docker/preflight.sh"), "run-egress"])
        run_job.assert_not_called()

    def test_wrong_version_is_rejected(self):
        result = subprocess.CompletedProcess([], 0, "Harbor 0.23.0-rc1", "")
        status, _, error, _, execve = self.invoke("--task", TASK, "--check", version=result)
        self.assertEqual(status, 2)
        self.assertIn("0.23.0", error)
        execve.assert_not_called()

    def test_model_requires_scoped_gateway_and_credentials(self):
        status, _, error, _, execve = self.invoke(
            "--task", TASK, "-a", "codex", "-m", "openai/synthetic", "--auth", "subscription")
        self.assertEqual(status, 2)
        self.assertIn("requires --model-gateway and --credential-file", error)
        execve.assert_not_called()

    def test_native_codex_uses_gateway_host_and_path_only_for_trial_auth(self):
        scratch = entry.ROOT / ".runtime" / "harbor"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch, prefix="native-credentials-test-") as directory:
            credential = Path(directory) / "auth.json"
            credential.write_text('{"OPENAI_API_KEY": "synthetic-token"}')
            credential.chmod(0o600)
            args = SimpleNamespace(credential_file=credential, auth="api-key",
                                   model_gateway="https://gateway.example/v1")
            argv = entry.command(self.binary, TASK, "codex", "openai/synthetic")
            env = entry.cli_environment()
            args.reasoning_effort = "xhigh"
            entry.native_connection(argv, env, args)
            self.assertIn("reasoning_effort=xhigh", argv)
            self.assertEqual(argv[argv.index("-a") + 1], entry.CODEX)
            self.assertEqual(argv[argv.index("--allow-agent-host") + 1], "gateway.example")
            self.assertEqual(env["OPENAI_BASE_URL"], args.model_gateway)
            self.assertEqual(env["CODEX_AUTH_JSON_PATH"], str(credential))
            self.assertNotIn("synthetic-token", str(argv) + str(env))
            config = json.loads(argv[-1].removeprefix("config="))
            self.assertEqual(config["web_search"], "disabled")
            self.assertFalse(config["apps"]["_default"]["enabled"])

            args.auth = "subscription"
            args.model_gateway = "https://chatgpt.com/backend-api/codex"
            argv = entry.command(self.binary, TASK, "codex", "openai/synthetic")
            env = entry.cli_environment()
            entry.native_connection(argv, env, args)
            self.assertEqual(env["OPENAI_BASE_URL"], args.model_gateway)
            self.assertNotIn("chatgpt_base_url", json.loads(argv[-1].removeprefix("config=")))

    def test_task_runtime_and_source_are_copied_independently(self):
        from simbench.harbor.results import PROJECT_ROOT, INPUT_ROOT, freeze_inputs

        scratch = entry.ROOT / ".runtime" / "harbor"
        with TemporaryDirectory(dir=scratch, prefix="inputs-test-") as temp:
            work = Path(temp)
            live = work / "live" / "harbor"
            task = live / "tasks" / TASK
            source = live.parent / "tasks" / TASK / "task.yaml"
            bridge = task / "harbor_bridge.py"
            engine = live / "simbench" / "runtime" / "core.py"
            files = {source: "original scene", bridge: "original bridge", engine: "original runtime",
                     live / "docker/agent/seccomp.json": "{}",
                     task / "task.toml": "",
                     task / "environment/docker-compose.yaml":
                         "services:\n  sim:\n    volumes:\n      - type: bind\n"
                         f'        source: "{PROJECT_ROOT}/../tasks/{TASK}/task.yaml"\n'
                         "        target: /opt/labatlas-source/task.yaml\n        read_only: true\n"}
            for path, contents in files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents)
            frozen = work / "copy" / "harbor"
            binary = entry.ROOT / ".tools" / "harbor-0.23.0" / "venv" / "bin" / "harbor"
            freeze_inputs(live, frozen, {TASK: task}, {}, binary)
            for original in (source, bridge, engine):
                staged = frozen.parent / original.relative_to(live.parent)
                original.write_text("changed after launch")
                self.assertEqual(staged.read_text(), files[original])
                self.assertFalse(staged.samefile(original))
            compose = frozen / "tasks" / TASK / "environment/docker-compose.yaml"
            self.assertIn(INPUT_ROOT, compose.read_text())

    def test_compose_root_overrides_ambient_value(self):
        with patch.dict(entry.os.environ, {"LABATLAS_HARBOR_ROOT": "/invalid"}):
            self.assertEqual(entry.cli_environment()["LABATLAS_HARBOR_ROOT"], str(entry.ROOT))

    def test_ambient_auth_and_proxy_are_absent(self):
        with patch.dict(entry.os.environ, {
            "HTTPS_PROXY": "sentinel", "http_proxy": "sentinel",
            "CODEX_API_KEY": "not-a-real-key", "CODEX_HOME": "sentinel",
        }):
            env = entry.cli_environment()
        for key in ("HTTPS_PROXY", "http_proxy", "CODEX_API_KEY", "CODEX_HOME"):
            self.assertNotIn(key, env)

    def test_unscored_harbor_zero_does_not_succeed(self):
        with patch.object(entry, "verified_trial", side_effect=ValueError("unscored")):
            status, _, output, _, _ = self.invoke("--task", TASK)
        self.assertEqual(status, 2)
        self.assertIn("unscored", output)

    def test_verified_result_preserves_progress_and_rejects_invalid_reward(self):
        from uuid import uuid4
        with TemporaryDirectory(dir=entry.ROOT, prefix=".harbor-packaging-smoke-") as root:
            exact = Path(root)
            trial = exact / "trial"
            trial.mkdir()
            identity = str(uuid4())
            payload = {"config":{"job_id":identity},
                       "task_id":{"path":str(entry.task_directory(TASK))},
                       "trial_name":trial.name, "trial_uri":trial.as_uri(),
                       "exception_info":None, "verifier_result":{"rewards":{"reward":0}}}
            job = {"id":identity,"n_total_trials":1,"finished_at":"now",
                   "stats":{"n_completed_trials":1,"n_errored_trials":0,"n_cancelled_trials":0}}
            (exact / "result.json").write_text(json.dumps(job))
            path = trial / "result.json"
            path.write_text(json.dumps(payload))
            self.assertEqual(entry.verified_trial(exact, TASK), (trial, 0))
            for invalid in (True, -0.01, 1.1, float("nan")):
                payload["verifier_result"]["rewards"]["reward"] = invalid
                path.write_text(json.dumps(payload))
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "No trusted"):
                    entry.verified_trial(exact, TASK)
            payload["verifier_result"]["rewards"]["reward"] = 2 / 9
            path.write_text(json.dumps(payload))
            self.assertEqual(entry.verified_trial(exact, TASK), (trial, 2 / 9))
            job["stats"]["n_errored_trials"] = 1
            (exact / "result.json").write_text(json.dumps(job))
            payload["exception_info"] = {"exception_type": "AgentTimeoutError"}
            path.write_text(json.dumps(payload))
            self.assertEqual(entry.verified_trial(exact, TASK), (trial, 2 / 9))
            payload["exception_info"] = {"exception_type": "VerifierTimeoutError"}
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "VerifierTimeoutError"):
                entry.verified_trial(exact, TASK)
            payload["exception_info"] = {"exception_type": "AgentTimeoutError"}
            payload["verifier_result"] = None
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "No trusted"):
                entry.verified_trial(exact, TASK)
            payload["config"]["job_id"] = str(uuid4())
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "identity"):
                entry.verified_trial(exact, TASK)


    def test_agent_publication_contains_only_the_report_and_deliverables(self):
        scratch = entry.ROOT / ".runtime" / "harbor"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch, prefix="publication-test-") as directory:
            root = Path(directory)
            trial = root / "raw" / "trial"
            destination = root / "published" / trial.parent.name
            verifier = trial / "verifier"
            verifier.mkdir(parents=True)
            (verifier / "reward.json").write_text('{"reward": 0.5}')
            checks = {
                "hold_short_at_rest": {"passed": True, "evidence": {"status": "passed"}},
                "release_short_and_withdraw": {"passed": False, "evidence": {"status": "failed"}},
            }
            (verifier / "scoring_evidence.json").write_text(json.dumps(checks))
            files = {
                "artifacts/trusted_sim/control.jsonl": b'{"actions":[]}\n',
                "artifacts/trusted_sim/trajectory.npz": b"compressed trajectory fixture",
                "artifacts/trusted_sim/episode-10.mp4": b"video fixture",
                "artifacts/trusted_sim/episode-2.mp4": b"earlier video fixture",
                "agent/codex.txt": b'{"type":"turn.completed"}\n',
            }
            trusted = {
                "task_id": "test_task", "seed": 42, "termination_reason": "wall_clock", "usage": {"physics_steps": 9},
                "evaluation": {"video": {"status": "truncated", "artifact": "episode-10.mp4"}},
                "trajectory": {"status": "saved", "artifact": "trajectory.npz", "raw_artifact": "trajectory.jsonl",
                               "samples": 1, "sample_hz": 240, "physics_hz": 240},
            }
            official = {"agent_result": {"n_input_tokens": 25, "metadata": {"private": True}}}
            raw_trajectory = "artifacts/trusted_sim/trajectory.jsonl"
            extras = {"result.json": json.dumps(official).encode(), "config.json": b"{}", "agent/setup.log": b"setup",
                      raw_trajectory: b"raw trajectory fixture\n",
                      "artifacts/trusted_sim/result.json": json.dumps(trusted).encode()}
            for name, data in {**files, **extras}.items():
                file = trial / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)

            with self.assertRaisesRegex(ValueError, "Verifier reward disagrees"):
                entry.publish_agent_output(trial, destination, 1)
            self.assertFalse(destination.exists())
            with patch.object(entry.shutil, "copyfileobj", side_effect=OSError("copy failed")):
                with self.assertRaisesRegex(OSError, "copy failed"):
                    entry.publish_agent_output(trial, destination, 0.5)
            self.assertFalse(destination.exists())
            for name, data in {**files, **extras}.items():
                self.assertEqual((trial / name).read_bytes(), data)
            configuration = {"task_id": "test_task", "seed": 42, "agent_version": "test"}
            entry.publish_agent_output(trial, destination, 0.5, configuration=configuration)
            self.assertEqual({item.name for item in destination.iterdir()},
                             {"scoring_evidence.json", *(Path(name).name for name in files)})
            report = (destination / "scoring_evidence.json").read_text()
            self.assertIn('\n  "reward": 0.5,', report)
            published = json.loads(report)
            self.assertEqual(published["reward"], 0.5)
            self.assertFalse(published["completed"])
            self.assertEqual(published["effective_config"], {**configuration, "model_info": None})
            self.assertEqual(published["scoring_checks"], checks)
            self.assertEqual(published["trial"]["termination_reason"], "wall_clock")
            self.assertEqual(published["trial"]["agent_usage"], {"n_input_tokens": 25})
            self.assertEqual(published["artifacts"]["recording"], trusted["evaluation"]["video"])
            self.assertEqual(published["artifacts"]["videos"], ["episode-2.mp4", "episode-10.mp4"])
            self.assertEqual(published["artifacts"]["trajectory"],
                             {key: value for key, value in trusted["trajectory"].items() if key != "raw_artifact"})
            self.assertEqual(published["artifacts"]["agent_log"]["status"], "saved")
            for name, data in files.items():
                original = trial / name
                copy = destination / original.name
                self.assertEqual(copy.read_bytes(), data)
                self.assertEqual(original.read_bytes(), data)
                self.assertFalse(original.samefile(copy))
            self.assertEqual((trial / raw_trajectory).read_bytes(), extras[raw_trajectory])
            self.assertTrue((verifier / "reward.json").is_file())
            self.assertTrue((trial / "config.json").is_file())

            (trial / "agent" / "codex.txt").unlink()
            (trial / "artifacts/trusted_sim/episode-10.mp4").unlink()
            (trial / "artifacts/trusted_sim/trajectory.npz").unlink()
            trusted["trajectory"].update(status="incomplete", artifact=None)
            (trial / "artifacts" / "trusted_sim" / "result.json").write_text(json.dumps(trusted))
            missing = root / "missing"
            entry.publish_agent_output(trial, missing, 0.5)
            artifacts = json.loads((missing / "scoring_evidence.json").read_text())["artifacts"]
            self.assertEqual(artifacts["agent_log"]["status"], "missing")
            self.assertEqual(artifacts["recording"]["status"], "missing")
            self.assertEqual((trial / raw_trajectory).read_bytes(), extras[raw_trajectory])


class SuiteTest(unittest.TestCase):
    @staticmethod
    def write_job(job, tasks, rewards):
        job.mkdir()
        identity = str(uuid4())
        n_errors = 0
        for (task, source), (reward, error) in zip(tasks.items(), rewards, strict=True):
            trial = job / (task + "__fixture")
            verifier = trial / "verifier"
            sim = trial / "artifacts" / "trusted_sim"
            verifier.mkdir(parents=True)
            sim.mkdir(parents=True)
            entry.write_report(trial / "result.json", {
                "task_id": {"path": str(source)}, "config": {"job_id": identity},
                "trial_name": trial.name, "trial_uri": trial.as_uri(),
                "exception_info": {"exception_type": error} if error else None,
                "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
            })
            n_errors += error is not None
            if reward is not None:
                entry.write_report(verifier / "reward.json", {"reward": reward})
                criteria = entry.load_task_config(source).criteria
                count = round(reward * len(criteria))
                checks = {item.id: {"passed": i < count, "evidence": {
                    "status": "passed" if i < count else "failed" if i == count else "blocked",
                }} for i, item in enumerate(criteria)}
                entry.write_report(verifier / "scoring_evidence.json", checks)
                entry.write_report(sim / "result.json", {"task_id": task, "seed": 42})
                (sim / "control.jsonl").write_text("{}\n")
        entry.write_report(job / "result.json", {
            "id": identity, "n_total_trials": len(tasks), "finished_at": "now",
            "stats": {"n_completed_trials": len(tasks), "n_cancelled_trials": 0, "n_errored_trials": n_errors},
        })

    def test_suite_keeps_timeout_score_and_retries_only_failed_infrastructure(self):
        scratch = entry.ROOT / ".runtime" / "harbor"
        tasks = entry.suite_tasks(["pendulum_length_period", "lever_balance"])
        argv = entry.command(Path("harbor"), next(iter(tasks)), "codex", "openai/synthetic")
        argv.extend(["--allow-agent-host", "gateway.example"])
        calls = []

        def launch(command, _env, job):
            calls.append(command)
            if job.name == "harbor":
                self.write_job(job, tasks, [(0, "AgentTimeoutError"), (None, "EnvironmentStartTimeoutError")])
            else:
                self.write_job(job, {TASK: tasks[TASK]}, [(1, None)])
            return 0

        def configuration(path):
            return {"task_id": entry.task_id_from_name(path.name), "seed": 42, "agent_version": "test"}

        with TemporaryDirectory(dir=scratch, prefix="suite-test-") as directory:
            run = Path(directory)
            with patch.object(entry, "run_job", side_effect=launch):
                self.assertEqual(entry.run_suite(argv, {}, run, tasks, configuration, 1), 0)
            self.assertEqual(calls[0][calls[0].index("-p") + 1], str(tasks[TASK].parent))
            self.assertEqual(calls[0][-4:], ["-i", tasks["lever_balance"].name, "-i", tasks[TASK].name])
            self.assertEqual(calls[1][calls[1].index("-p") + 1], str(tasks[TASK]))
            self.assertEqual(calls[1][-2:], ["--allow-agent-host", "gateway.example"])
            self.assertEqual(len(calls), 2)
            summary = entry.read_result(run / "published" / "summary.json")
            self.assertEqual(summary["scored_trials"], 2)
            self.assertEqual(summary["completion_rate"], 0.5)
            self.assertEqual(summary["mean_progress"], 0.5)
            self.assertEqual(summary["infra_failure_attempts"], 1)
            saved = summary["attempts"]["lever_balance"][0]
            self.assertEqual(saved["reward"], 0)
            self.assertEqual(saved["termination"], "AgentTimeoutError")
            raw = run / saved["trial"] / "artifacts/trusted_sim/control.jsonl"
            copy = run / saved["published"] / "control.jsonl"
            self.assertEqual(raw.read_bytes(), copy.read_bytes())
            self.assertFalse(raw.samefile(copy))

    def test_backend_failure_is_retried_and_partial_suite_has_no_mean(self):
        scratch = entry.ROOT / ".runtime" / "harbor"
        tasks = entry.suite_tasks(["pendulum_length_period", "lever_balance"])
        argv = entry.command(Path("harbor"), next(iter(tasks)), "nop", None)

        def launch(_command, _env, job):
            if job.name == "harbor":
                self.write_job(job, tasks, [(1, None), (None, "VerifierOutputParseError")])
                sim = job / (TASK + "__fixture") / "artifacts" / "trusted_sim"
                entry.write_report(sim / "result.json", {
                    "schema": "labatlas-trial/1", "task_id": TASK, "termination_reason": "backend_error",
                })
            else:
                self.write_job(job, {TASK: tasks[TASK]}, [(None, "AgentClockUnavailableError")])
            return 0

        with TemporaryDirectory(dir=scratch, prefix="suite-test-") as directory:
            run = Path(directory)
            with patch.object(entry, "run_job", side_effect=launch) as job:
                config = lambda path: {"task_id": entry.task_id_from_name(path.name), "seed": 42, "agent_version": "test"}
                self.assertEqual(entry.run_suite(argv, {}, run, tasks, config, 1), 2)
            self.assertEqual(job.call_count, 2)
            summary = entry.read_result(run / "published" / "summary.json")
            self.assertEqual(summary["scored_trials"], 1)
            self.assertEqual(summary["infra_failure_attempts"], 2)
            self.assertEqual(summary["unscored_tasks"], [TASK])
            self.assertIsNone(summary["mean_progress"])
            self.assertIsNone(summary["completion_rate"])

    def test_unscored_agent_failure_is_never_automatically_retried(self):
        scratch = entry.ROOT / ".runtime" / "harbor"
        tasks = entry.suite_tasks([TASK])
        argv = entry.command(Path("harbor"), TASK, "nop", None)

        def launch(_command, _env, job):
            self.write_job(job, tasks, [(None, "NonZeroAgentExitCodeError")])
            entry.write_report(job / (TASK + "__fixture") / "verifier/infrastructure_error.json",
                               {"infrastructure_error": "Unscorable task identity or termination"})
            return 0

        with TemporaryDirectory(dir=scratch, prefix="suite-test-") as directory:
            run = Path(directory)
            with patch.object(entry, "run_job", side_effect=launch) as job:
                self.assertEqual(entry.run_suite(argv, {}, run, tasks, lambda _: {}, 1), 2)
            job.assert_called_once()
            summary = entry.read_result(run / "published" / "summary.json")
            self.assertEqual(summary["unscored_tasks"], [TASK])
            self.assertIsNone(summary["mean_progress"])

    def test_validation_checks_all_three_independent_scores(self):
        scratch = entry.ROOT / ".runtime" / "harbor"
        with TemporaryDirectory(dir=scratch, prefix="acceptance-test-") as directory:
            work = Path(directory)
            source = entry.task_directory(TASK)
            full, partial = work / "full" / TASK, work / "partial" / TASK
            for task in (full, partial):
                shutil.copytree(source, task)
            run = work / "run"
            run.mkdir()
            scores = {"nop": 0, "oracle": 1, "partial": 3 / 9}

            def launch(command, _env, job):
                source = Path(command[command.index("-p") + 1])
                self.write_job(job, {TASK: source}, [(scores[job.name], None)])
                return 0

            with patch.object(entry, "run_job", side_effect=launch):
                self.assertEqual(entry.validate_task(Path("harbor"), {}, run, TASK, full, partial, 3), 0)
            report = entry.read_result(run / "validation.json")
            self.assertTrue(report["passed"])
            self.assertEqual({name: case["reward"] for name, case in report["cases"].items()}, scores)
            self.assertEqual(report["cases"]["partial"]["completed_steps"], 3)


@unittest.skipUnless(find_spec("harbor"), "requires the pinned Harbor Python environment")
class NativeCodexTest(unittest.IsolatedAsyncioTestCase):
    async def test_transient_watchdog_failure_does_not_cancel_agent(self):
        import asyncio
        from simbench.harbor.agent import _run_with_clock

        recovered = asyncio.Event()
        reads = 0

        async def execute(command, **kwargs):
            nonlocal reads
            action = command.rsplit(" ", 1)[-1]
            if action == "status":
                reads += 1
                if reads == 1:
                    raise OSError("transient status read")
                recovered.set()
            return SimpleNamespace(return_code=0, stdout='{"remaining_time_s": 1}', stderr="")

        async def run(*_):
            await recovered.wait()

        environment = SimpleNamespace(service_exec=execute)
        await asyncio.wait_for(_run_with_clock(run, "", environment, None), timeout=4)
        self.assertEqual(reads, 2)

    async def test_local_clock_recovers_without_docker_status(self):
        import asyncio
        from time import monotonic
        from simbench.harbor import agent as harbor_agent
        from simbench.harbor.agent_clock import HOST_CLOCK_DIR, status_path, write_status

        clock_id = "1" * 32
        omitted_status = asyncio.Event()
        recovered = asyncio.Event()
        actions = []

        async def execute(command, **kwargs):
            action = command.rsplit(" ", 1)[-1]
            actions.append(action)
            self.assertIn(action, ("start", "finish"))
            return SimpleNamespace(return_code=0, stdout=json.dumps({
                "clock_id": clock_id, "remaining_time_s": .1,
            }), stderr="")

        def read_clock(path, now):
            try:
                value = read_status(path, now)
            except FileNotFoundError:
                omitted_status.set()
                raise
            recovered.set()
            return value

        read_status = harbor_agent.read_status
        with TemporaryDirectory() as root:
            async def run(*_):
                await omitted_status.wait()
                write_status(status_path(root, clock_id), .1, monotonic())
                await recovered.wait()

            with (patch.dict(harbor_agent.os.environ, {HOST_CLOCK_DIR: root}),
                  patch.object(harbor_agent, "read_status", side_effect=read_clock)):
                environment = SimpleNamespace(service_exec=execute)
                await asyncio.wait_for(harbor_agent._run_with_clock(run, "", environment, None), timeout=3)
        self.assertEqual(actions, ["start", "finish"])

    async def test_local_clock_enforces_budget_and_rejects_stale_state(self):
        import asyncio
        from time import monotonic
        from simbench.harbor import agent as harbor_agent
        from simbench.harbor.agent_clock import HOST_CLOCK_DIR, status_path, write_status

        clock_id = "2" * 32
        start = SimpleNamespace(return_code=0, stdout=json.dumps({
            "clock_id": clock_id, "remaining_time_s": .1,
        }), stderr="")

        async def run(*_):
            await asyncio.Event().wait()

        with TemporaryDirectory() as root, patch.dict(harbor_agent.os.environ, {HOST_CLOCK_DIR: root}):
            path = status_path(root, clock_id)
            cases = [(0, monotonic(), harbor_agent.AgentTimeoutError),
                     (.1, monotonic() - 200, harbor_agent.AgentClockUnavailableError)]
            for remaining, timestamp, error in cases:
                with self.subTest(error=error.__name__):
                    write_status(path, remaining, timestamp)
                    environment = SimpleNamespace(service_exec=AsyncMock(return_value=start))
                    with patch.object(harbor_agent, "MAX_STATUS_AGE_S", 0):
                        with self.assertRaises(error):
                            await asyncio.wait_for(harbor_agent._run_with_clock(run, "", environment, None), timeout=3)
                    self.assertEqual([call.args[0].rsplit(" ", 1)[-1]
                                      for call in environment.service_exec.await_args_list], ["start", "finish"])

    async def test_sandbox_is_checked_during_native_setup(self):
        from simbench.harbor.agent import Codex, LabAtlasCodex

        agent = object.__new__(LabAtlasCodex)
        environment = SimpleNamespace(upload_file=AsyncMock())
        with (patch.object(Codex, "setup", new_callable=AsyncMock) as native_setup,
              patch.object(agent, "exec_as_root", return_value=SimpleNamespace(return_code=0)),
              patch.object(agent, "exec_as_agent", side_effect=RuntimeError("sandbox failed")) as probe):
            with self.assertRaisesRegex(RuntimeError, "sandbox failed"):
                await agent.setup(environment)
            native_setup.assert_awaited_once_with(environment)
            environment.upload_file.assert_awaited_once()
            self.assertIn("simbench.harbor.container_agent --check", probe.await_args.args[1])

    async def test_run_enables_sandbox_and_propagates_piped_failure(self):
        from simbench.harbor.agent import Codex, LabAtlasCodex, NonZeroAgentExitCodeError

        agent = object.__new__(LabAtlasCodex)
        command = ("if [ -s ~/.nvm/nvm.sh ]; then . ~/.nvm/nvm.sh; fi; codex exec "
                   "--dangerously-bypass-approvals-and-sandbox --json -- 'instruction' | tee codex.txt")
        with patch.object(Codex, "exec_as_agent", return_value=SimpleNamespace(return_code=19)) as runner:
            with self.assertRaisesRegex(NonZeroAgentExitCodeError, "exited 19"):
                await agent.exec_as_agent(None, command)
        rewritten = runner.await_args.args[1]
        self.assertTrue(rewritten.startswith("set -o pipefail; "))
        self.assertIn("default_permissions=", rewritten)
        self.assertNotIn("--dangerously-bypass-approvals-and-sandbox", rewritten)
        self.assertTrue(rewritten.endswith("-- 'instruction' | tee codex.txt"))


if __name__ == "__main__":
    unittest.main()
