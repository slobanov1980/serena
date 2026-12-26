import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from flask import Flask
from werkzeug.serving import make_server

from serena.config.serena_config import SerenaConfig
from serena.project_server import ProjectServer, ProjectServerClient, QueryProjectRequest


@pytest.fixture
def project_server() -> ProjectServer:
    server = ProjectServer.__new__(ProjectServer)
    server._agent = MagicMock()
    server._loaded_projects_by_root = {}
    server._project_load_locks_by_root = {}
    server._active_project_lock = threading.Lock()
    server._loaded_projects_lock = threading.Lock()
    return server


@pytest.fixture
def authenticated_server(project_server: ProjectServer, monkeypatch: pytest.MonkeyPatch) -> ProjectServer:
    # expose the real HTTP routes with a query handler that needs no language servers
    project_server._agent.serena_config.auth_secret = "test-shared-secret"
    project_server._app = Flask(__name__)
    monkeypatch.setattr(project_server, "_query_project", lambda req: req.project_name)
    project_server._setup_routes()
    return project_server


@pytest.mark.parametrize("authorization", [None, "Bearer wrong-secret", "test-shared-secret", "Bearer café"])
@pytest.mark.parametrize("path", ["/heartbeat", "/query_project", "/reload_config"])
def test_project_server_rejects_invalid_credentials(authenticated_server: ProjectServer, authorization: str | None, path: str) -> None:
    # unauthorized requests are rejected even before query payload validation
    headers = {} if authorization is None else {"Authorization": authorization}
    with authenticated_server._app.test_client() as client:
        response = client.open(path, method="GET" if path == "/heartbeat" else "POST", headers=headers)
    assert response.status_code == 401


@pytest.mark.parametrize("use_wrong_password", [True, False])
def test_project_server_client_authenticates_requests(authenticated_server: ProjectServer, use_wrong_password: bool) -> None:
    # run the authenticated endpoints on an ephemeral local port
    http_server = make_server("127.0.0.1", 0, authenticated_server._app)
    thread = threading.Thread(target=http_server.serve_forever, daemon=True)
    thread.start()
    try:

        def check_client():
            serena_config = SerenaConfig()
            serena_config.auth_secret = "wrong-secret" if use_wrong_password else authenticated_server.get_auth_secret()
            client = ProjectServerClient(serena_config, port=http_server.server_port)
            assert client.query_project("other", "find_symbol", "{}") == "other"

        # construction authenticates the heartbeat, raising a Connection error if using the wrong password
        if use_wrong_password:
            with pytest.raises(expected_exception=ConnectionError, match="401"):
                check_client()
        else:
            check_client()

    finally:
        http_server.shutdown()
        thread.join(timeout=5)
        http_server.server_close()


def test_cached_project_lookup_is_not_blocked_by_unrelated_cold_load(project_server: ProjectServer) -> None:
    cached_root = Path("/cached")
    cold_root = Path("/cold")
    cached_project = MagicMock()
    cold_project = MagicMock()
    cold_load_started = threading.Event()
    allow_cold_load_to_finish = threading.Event()

    cached_registration = MagicMock(project_root=cached_root)
    cold_registration = MagicMock(project_root=cold_root)

    def block_cold_load() -> None:
        cold_load_started.set()
        assert allow_cold_load_to_finish.wait(timeout=5)

    cold_registration.get_project_instance.return_value = cold_project
    cold_project.create_language_server_manager.side_effect = block_cold_load
    project_server._loaded_projects_by_root[str(cached_root)] = cached_project
    serena_config = cast(Any, project_server._agent.serena_config)
    serena_config.get_registered_project.side_effect = {
        "cached": cached_registration,
        "cold": cold_registration,
    }.get

    with ThreadPoolExecutor(max_workers=2) as executor:
        cold_future = executor.submit(project_server._get_project, "cold")
        assert cold_load_started.wait(timeout=1)

        cached_future = executor.submit(project_server._get_project, "cached")
        try:
            assert cached_future.result(timeout=1) is cached_project
        finally:
            allow_cold_load_to_finish.set()

        assert cold_future.result(timeout=1) is cold_project


def test_cold_loads_for_different_projects_can_run_concurrently(project_server: ProjectServer) -> None:
    first_root = Path("/first")
    second_root = Path("/second")
    first_project = MagicMock()
    second_project = MagicMock()
    first_load_started = threading.Event()
    allow_first_load_to_finish = threading.Event()

    first_registration = MagicMock(project_root=first_root)
    second_registration = MagicMock(project_root=second_root)

    def block_first_load() -> None:
        first_load_started.set()
        assert allow_first_load_to_finish.wait(timeout=5)

    first_registration.get_project_instance.return_value = first_project
    first_project.create_language_server_manager.side_effect = block_first_load
    second_registration.get_project_instance.return_value = second_project
    serena_config = cast(Any, project_server._agent.serena_config)
    serena_config.get_registered_project.side_effect = {
        "first": first_registration,
        "second": second_registration,
    }.get

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(project_server._get_project, "first")
        assert first_load_started.wait(timeout=1)

        second_future = executor.submit(project_server._get_project, "second")
        try:
            assert second_future.result(timeout=1) is second_project
        finally:
            allow_first_load_to_finish.set()

        assert first_future.result(timeout=1) is first_project


def test_concurrent_lookups_load_each_project_only_once(project_server: ProjectServer) -> None:
    project_root = Path("/project")
    project = MagicMock()
    load_started = threading.Event()
    second_lookup_started = threading.Event()
    allow_load_to_finish = threading.Event()
    registration = MagicMock(project_root=project_root)
    lookup_count = 0
    lookup_count_lock = threading.Lock()

    def block_load() -> None:
        load_started.set()
        assert allow_load_to_finish.wait(timeout=5)

    registration.get_project_instance.return_value = project
    project.create_language_server_manager.side_effect = block_load
    serena_config = cast(Any, project_server._agent.serena_config)

    def get_registration(project_name: str) -> MagicMock:
        nonlocal lookup_count
        assert project_name == "project"
        with lookup_count_lock:
            lookup_count += 1
            if lookup_count == 2:
                second_lookup_started.set()
        return registration

    serena_config.get_registered_project.side_effect = get_registration

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(project_server._get_project, "project")
        assert load_started.wait(timeout=1)
        second_future = executor.submit(project_server._get_project, "project")
        assert second_lookup_started.wait(timeout=1)
        allow_load_to_finish.set()

        assert first_future.result(timeout=1) is project
        assert second_future.result(timeout=1) is project

    registration.get_project_instance.assert_called_once_with(serena_config)
    project.create_language_server_manager.assert_called_once_with()


def test_concurrent_queries_run_in_parallel_across_projects(project_server: ProjectServer) -> None:
    first_query_started = threading.Event()
    allow_first_query_to_finish = threading.Event()
    thread_local = threading.local()

    @contextmanager
    def active_project_context(project: str) -> Iterator[None]:
        stack = getattr(thread_local, "stack", [])
        stack.append(project)
        thread_local.stack = stack
        try:
            yield
        finally:
            stack.pop()

    def apply_tool(hold: bool = False) -> str:
        if hold:
            first_query_started.set()
            assert allow_first_query_to_finish.wait(timeout=5)
        stack = getattr(thread_local, "stack", [])
        assert stack, "Expected active project in thread-local stack"
        return stack[-1]

    tool = MagicMock()
    tool.is_readonly.return_value = True
    tool.apply_ex.side_effect = apply_tool
    server = cast(Any, project_server)
    server._get_project = MagicMock(side_effect=lambda name: name)
    agent = cast(Any, project_server._agent)
    agent.active_project_context.side_effect = active_project_context
    agent.get_tool_by_name.return_value = tool
    first_request = QueryProjectRequest(project_name="first", tool_name="read_file", tool_params_json='{"hold": true}')
    second_request = QueryProjectRequest(project_name="second", tool_name="read_file", tool_params_json="{}")

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(project_server._query_project, first_request)
        assert first_query_started.wait(timeout=1)
        second_future = executor.submit(project_server._query_project, second_request)

        try:
            assert second_future.result(timeout=1) == "second"
        finally:
            allow_first_query_to_finish.set()

        assert first_future.result(timeout=1) == "first"


def test_concurrent_queries_serialize_within_same_project(project_server: ProjectServer) -> None:
    first_query_started = threading.Event()
    allow_first_query_to_finish = threading.Event()
    in_flight = {"count": 0}
    in_flight_lock = threading.Lock()

    @contextmanager
    def active_project_context(project: str) -> Iterator[None]:
        yield

    def apply_tool(hold: bool = False) -> str:
        with in_flight_lock:
            assert in_flight["count"] == 0, "Same-project queries must serialize"
            in_flight["count"] += 1
        try:
            if hold:
                first_query_started.set()
                assert allow_first_query_to_finish.wait(timeout=5)
            return "same"
        finally:
            with in_flight_lock:
                in_flight["count"] -= 1

    tool = MagicMock()
    tool.is_readonly.return_value = True
    tool.apply_ex.side_effect = apply_tool
    server = cast(Any, project_server)
    server._get_project = MagicMock(side_effect=lambda name: name)
    agent = cast(Any, project_server._agent)
    agent.active_project_context.side_effect = active_project_context
    agent.get_tool_by_name.return_value = tool
    first_request = QueryProjectRequest(project_name="same", tool_name="read_file", tool_params_json='{"hold": true}')
    second_request = QueryProjectRequest(project_name="same", tool_name="read_file", tool_params_json="{}")

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(project_server._query_project, first_request)
        assert first_query_started.wait(timeout=1)
        second_future = executor.submit(project_server._query_project, second_request)

        try:
            with pytest.raises(FutureTimeoutError):
                second_future.result(timeout=0.1)
        finally:
            allow_first_query_to_finish.set()

        assert first_future.result(timeout=1) == "same"
        assert second_future.result(timeout=1) == "same"


def test_reload_config_keeps_unchanged_warm_projects_and_shuts_down_removed_ones(
    project_server: ProjectServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept_root = Path("/kept").resolve()
    removed_root = Path("/removed").resolve()
    changed_root = Path("/changed").resolve()

    def _make_loaded(root: Path, name: str, yaml_dict: dict[str, Any]) -> MagicMock:
        proj = MagicMock()
        proj.project_root = str(root)
        proj.project_name = name
        proj.project_config._to_yaml_dict.return_value = yaml_dict
        return proj

    kept_project = _make_loaded(kept_root, "kept", {"project_name": "kept", "ignored_paths": []})
    removed_project = _make_loaded(removed_root, "removed", {"project_name": "removed"})
    changed_project = _make_loaded(changed_root, "changed", {"project_name": "changed", "ignored_paths": ["old/**"]})

    old_cfg = SerenaConfig().with_headless_mode_overrides()
    new_cfg = SerenaConfig().with_headless_mode_overrides()
    kept_reg = MagicMock(project_root=kept_root, project_name="kept")
    kept_reg.project_config._to_yaml_dict.return_value = {"project_name": "kept", "ignored_paths": []}
    changed_reg = MagicMock(project_root=changed_root, project_name="changed")
    changed_reg.project_config._to_yaml_dict.return_value = {"project_name": "changed", "ignored_paths": ["new/**"]}
    new_cfg.projects = [kept_reg, changed_reg]

    project_server._agent.serena_config = old_cfg
    project_server._loaded_projects_by_root = {
        str(kept_root): kept_project,
        str(removed_root): removed_project,
        str(changed_root): changed_project,
    }
    monkeypatch.setattr(SerenaConfig, "from_config_file", classmethod(lambda cls: new_cfg))

    result = project_server.reload_config()

    assert result["status"] == "reloaded"
    assert result["kept_projects"] == ["kept"]
    assert set(result["unloaded_projects"]) == {"removed", "changed"}
    assert result["total_registered"] == 2
    assert list(project_server._loaded_projects_by_root.keys()) == [str(kept_root)]
    assert kept_project.serena_config is new_cfg
    kept_project.shutdown.assert_not_called()
    removed_project.shutdown.assert_called_once_with(timeout=2.0)
    changed_project.shutdown.assert_called_once_with(timeout=2.0)


def test_real_agent_thread_local_active_project_and_task_executor_isolation() -> None:
    from serena.agent import SerenaAgent
    from serena.task_executor import TaskExecutor

    agent = SerenaAgent.__new__(SerenaAgent)
    agent._active_project = None
    agent._gui_log_viewer = None
    agent._dashboard_manager = None
    agent._task_executor = TaskExecutor("DefaultAgentExec")
    exec_a = TaskExecutor("ExecA")
    exec_b = TaskExecutor("ExecB")
    proj_a = MagicMock(project_name="projA", project_root="/projA")
    proj_b = MagicMock(project_name="projB", project_root="/projB")

    a_started = threading.Event()
    release_a = threading.Event()

    def run_a() -> str:
        with agent.task_executor_context(exec_a), agent.active_project_context(proj_a):
            def inner() -> str:
                a_started.set()
                assert release_a.wait(timeout=5)
                active = agent.get_active_project()
                assert active is proj_a
                return active.project_name

            return agent.execute_task(inner, name="taskA", logged=False)

    def run_b() -> str:
        with agent.task_executor_context(exec_b), agent.active_project_context(proj_b):
            def inner() -> str:
                active = agent.get_active_project()
                assert active is proj_b
                return active.project_name

            return agent.execute_task(inner, name="taskB", logged=False)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(run_a)
            assert a_started.wait(timeout=1)
            fut_b = pool.submit(run_b)
            assert fut_b.result(timeout=1) == "projB"
            release_a.set()
            assert fut_a.result(timeout=1) == "projA"
    finally:
        agent._task_executor.stop(wait=True, timeout=2.0)
        exec_a.stop(wait=True, timeout=2.0)
        exec_b.stop(wait=True, timeout=2.0)
