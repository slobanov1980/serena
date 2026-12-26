import sys
from pathlib import Path
from unittest.mock import Mock, patch

from solidlsp.language_servers.pyright_server import PyrightServer
from solidlsp.ls_config import LanguageServerConfig, LanguageServerId
from solidlsp.settings import SolidLSPSettings


def _make_pyright(tmp_path: Path, custom_settings: dict[str, object] | None = None) -> PyrightServer:
    settings = SolidLSPSettings(
        solidlsp_dir=str(tmp_path / "global"),
        project_data_path=str(tmp_path / "project"),
        ls_specific_settings={LanguageServerId.PYTHON: custom_settings or {}},
    )
    server_interface = Mock()
    with patch.object(PyrightServer, "_create_language_server_interface", return_value=server_interface):
        return PyrightServer(LanguageServerConfig(ls_id=LanguageServerId.PYTHON), str(tmp_path), settings)


def test_pyright_advertises_workspace_configuration_and_builds_extra_paths(tmp_path: Path) -> None:
    server = _make_pyright(
        tmp_path,
        {
            "pythonPath": "/opt/envs/prj/bin/python",
            "extraPaths": [".", "scripts", "services"],
            "diagnosticSeverityOverrides": {"reportMissingImports": "warning"},
            "typeCheckingMode": "basic",
        },
    )
    init_params = server._create_base_initialize_params()
    assert init_params["capabilities"]["workspace"]["configuration"] is True
    assert init_params["initializationOptions"]["reportMissingImports"] == "warning"

    sections = server._build_workspace_configuration()
    assert sections["python"]["pythonPath"] == "/opt/envs/prj/bin/python"
    assert sections["python.analysis"]["extraPaths"] == [".", "scripts", "services"]
    assert sections["python.analysis"]["typeCheckingMode"] == "basic"
    assert sections["python.analysis"]["diagnosticSeverityOverrides"]["reportMissingImports"] == "warning"
    assert sections["python.analysis"]["autoSearchPaths"] is True


def test_pyright_discovers_local_venv_when_python_path_not_explicitly_configured(tmp_path: Path) -> None:
    rel_python = Path(".venv") / ("Scripts" if sys.platform == "win32" else "bin") / ("python.exe" if sys.platform == "win32" else "python")
    venv_python = tmp_path / rel_python
    venv_python.parent.mkdir(parents=True, exist_ok=True)
    venv_python.write_text("", encoding="utf-8")

    server = _make_pyright(tmp_path, {"extraPaths": ["src"]})
    sections = server._build_workspace_configuration()
    assert sections["python"]["pythonPath"] == str(venv_python)


def test_pyright_registers_workspace_configuration_request_handler(tmp_path: Path) -> None:
    server = _make_pyright(tmp_path, {"pythonPath": "/custom/python", "extraPaths": ["pkg"]})
    handlers: dict[str, object] = {}

    def capture_on_request(method: str, handler: object) -> None:
        handlers[method] = handler

    server.server.on_request = capture_on_request
    server.server.send.initialize = Mock(
        return_value={
            "capabilities": {
                "textDocumentSync": 1,
                "completionProvider": {},
                "definitionProvider": True,
            }
        }
    )
    server.analysis_complete.set()
    server._start_server()

    assert "workspace/configuration" in handlers
    handler = handlers["workspace/configuration"]
    result = handler(
        {
            "items": [
                {"section": "python"},
                {"section": "python.analysis"},
                {"section": "python.pythonPath"},
                {"section": "unknown"},
            ]
        }
    )
    assert result[0]["pythonPath"] == "/custom/python"
    assert result[1]["extraPaths"] == ["pkg"]
    assert result[2] == "/custom/python"
    assert result[3] == {}
