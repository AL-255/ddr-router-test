"""KiCad 10 pcbnew ActionPlugin. Runs in KiCad's Python environment."""

import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path


def make_command(python, board, output, route, interface):
    command = [str(python), "-m", "ddr_router.cli", "route-ddr" if route else "check-ddr",
               "--input", str(board), "--report", str(output / "report.json")]
    if route:
        command.extend(["--output", str(output / (board.stem + "_routed.kicad_pcb"))])
    if interface is not None:
        command.extend(["--interface", str(interface)])
    return command


def run_command(command, output):
    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "__PYVENV_LAUNCHER__"):
        env.pop(name, None)
    log = output / "router.log"
    with log.open("wb") as stream:
        process = subprocess.run(
            command, cwd=output, env=env, stdin=subprocess.DEVNULL, stdout=stream,
            stderr=subprocess.STDOUT, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    report = output / "report.json"
    if process.returncode not in (0, 1) or not report.is_file():
        return False, f"Routing or verification failed. See {log}"
    result = json.loads(report.read_text(encoding="utf-8"))
    passed = result["passed"] and process.returncode == 0
    status = "Passed" if passed else "Failed checks " + ", ".join(result["failures"])
    return passed, (
        f"{status}\n{result['routing_area_mm2']:.2f} mm² of DDR routing, "
        f"{result['runtime_s']:.2f} seconds\n\n{result['pcb']}\n\n{report}"
    )


def register(pcbnew, wx):
    class DDRRouterAction(pcbnew.ActionPlugin):
        def defaults(self):
            self.name = "DDR Router"
            self.category = "Routing"
            self.description = "Route a copy or check the last saved DDR board"
            self.show_toolbar_button = False
            self.running = False

        def Run(self):
            if self.running:
                wx.MessageBox("A DDR routing job is already running.", self.name)
                return
            pcb = pcbnew.GetBoard()
            path = Path(pcb.GetFileName()) if pcb else None
            if not path or not path.is_file() or path.suffix != ".kicad_pcb":
                wx.MessageBox("Save the PCB before running DDR Router.", self.name)
                return
            choices = [
                "Route a copy with an interface file",
                "Route a copy with automatic signal detection",
                "Check the saved board with an interface file",
                "Check the saved board with automatic signal detection",
            ]
            with wx.SingleChoiceDialog(None, f"Use the last saved version of {path.name}",
                                       self.name, choices) as choice:
                if choice.ShowModal() != wx.ID_OK:
                    return
                selected = choice.GetSelection()
            spec = None
            if selected in (0, 2):
                with wx.FileDialog(None, "Select memory interface", defaultDir=str(path.parent),
                                   wildcard="Memory interface|*.json;*.yaml;*.yml",
                                   style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST) as picker:
                    if picker.ShowModal() != wx.ID_OK:
                        return
                    spec = Path(picker.GetPath())
            try:
                runtime = Path(__file__).with_name("runtime.json")
                python = json.loads(runtime.read_text(encoding="utf-8"))["python"]
                output = Path(tempfile.mkdtemp(prefix=path.stem + "_ddr_", dir=path.parent))
            except (OSError, KeyError, ValueError) as exc:
                wx.MessageBox(str(exc), self.name, wx.OK | wx.ICON_ERROR)
                return
            command = make_command(python, path, output, selected < 2, spec)
            self.running = True

            def finish(ok, message):
                self.running = False
                icon = wx.ICON_INFORMATION if ok else wx.ICON_WARNING
                wx.MessageBox(message, self.name, wx.OK | icon)

            def worker():
                try:
                    ok, message = run_command(command, output)
                except (OSError, KeyError, ValueError) as exc:
                    ok, message = False, f"{exc}\n{output}"
                wx.CallAfter(finish, ok, message)

            threading.Thread(target=worker, name="ddr-router", daemon=True).start()

    DDRRouterAction().register()


if __name__ != "ddr_router.kicad_action.action":
    import pcbnew
    import wx

    register(pcbnew, wx)
