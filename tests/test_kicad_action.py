"""The KiCad action must run independently of the router's dependencies."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ddr_router.kicad_action import install
from ddr_router.kicad_action.action import make_command, run_command
from ddr_router.verify.kicad_drc import find_kicad_cli


def test_install_and_register(tmp_path, monkeypatch):
    path = install(tmp_path / "Plugin Folder")
    assert json.loads((path / "runtime.json").read_text())["python"] == sys.executable
    with pytest.raises(FileExistsError):
        install(path.parent)
    assert install(path.parent, update=True) == path
    registered = []

    class ActionPlugin:
        def register(self):
            self.defaults()
            registered.append(self)

    monkeypatch.setitem(sys.modules, "pcbnew", SimpleNamespace(ActionPlugin=ActionPlugin))
    monkeypatch.setitem(sys.modules, "wx", SimpleNamespace())
    spec = importlib.util.spec_from_file_location("ddr_router_action", path / "__init__.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert len(registered) == 1
    assert registered[0].name == "DDR Router"
    assert not registered[0].running


def test_command_paths_with_spaces(tmp_path):
    folder = tmp_path / "Route A"
    board = folder / "Mother Board.kicad_pcb"
    interface = folder / "spec file.yaml"
    command = make_command(sys.executable, board, folder, True, interface)
    assert command[command.index("--input") + 1] == str(board)
    assert command[command.index("--output") + 1] == str(folder / "Mother Board_routed.kicad_pcb")
    assert command[command.index("--interface") + 1] == str(interface)


def test_subprocess_check_saved_board(tmp_path):
    try:
        find_kicad_cli()
    except FileNotFoundError:
        pytest.skip("KiCad CLI unavailable")
    examples = Path(__file__).parents[1] / "examples"
    board = examples / "verified/zynq_6layer.kicad_pcb"
    command = make_command(sys.executable, board, tmp_path, False,
                           examples / "interfaces/zynq_6layer.yaml")
    assert "--output" not in command
    ok, message = run_command(command, tmp_path)
    assert ok, (message, (tmp_path / "router.log").read_text()[-1024:])
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["passed"]
    assert report["routing_area_mm2"] > 0


def test_report_unavailable(tmp_path):
    ok, message = run_command([sys.executable, "-c", "raise SystemExit(2)"], tmp_path)
    assert not ok and "router.log" in message
