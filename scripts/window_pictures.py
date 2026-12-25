"""Draw every state of the update window with the real window program, light and dark, and keep a picture
of each. For a machine that is thrown away: python scripts/window_pictures.py FOLDER"""
import ctypes
import sys
import tempfile
import threading
import time
from ctypes import wintypes
from pathlib import Path

from PIL import ImageGrab

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from localm.update_mechanism import window  # noqa: E402

WRAPPER = """
import importlib.util, sys, tkinter
_Tk = tkinter.Tk


class OnTop(_Tk):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.geometry("+80+60")
        self.attributes("-topmost", True)


tkinter.Tk = OnTop
spec = importlib.util.spec_from_file_location("window_tk", PROGRAM)
program = importlib.util.module_from_spec(spec)
spec.loader.exec_module(program)
program.theme = lambda *a, **k: THEME
sys.exit(program.main())
"""
# the lines as an update says them; the window words and filters them itself
PREPARING = ["Ending what localm 0.3.7b3 left running (pid 8320, 10228)...",
             "Fetching Python packages: anyio 4.16.0, av 19.1.0, ctranslate2 4.9.4 and 29 more ...",
             "INFO    localm: localm: memory priority very low (read back 1)",
             "Downloading the uv 0.13.17 installer ...", "Fetching the vulkan runtime b9945...",
             "Downloading https://github.com/ggml-org/llama.cpp/releases/download/b9945/llama.zip",
             "    0%  (31 MB)", "   45%  (31 MB)", "OK - vulkan runtime loads on this machine."]
REPLACING = ["  100%  (31 MB)", "Replacing the files of localm 0.3.7b3 by those of 0.3.8...",
             "Replacing Python packages...", "Replacing the uv inside localm by uv 0.13.17...",
             "Checking that localm 0.3.8 starts..."]


def handle():
    return ctypes.windll.user32.FindWindowW(None, "LocaLM update")


def keep(folder: Path, name: str) -> None:
    time.sleep(1.5)
    box = wintypes.RECT()
    # the frame as it is seen (DWMWA_EXTENDED_FRAME_BOUNDS), without the invisible borders around it
    ctypes.windll.dwmapi.DwmGetWindowAttribute(wintypes.HWND(handle()), 9, ctypes.byref(box), ctypes.sizeof(box))
    ImageGrab.grab(bbox=(box.left, box.top, box.right, box.bottom)).save(folder / f"{name}.png")
    print(name, flush=True)


def press_close() -> None:
    time.sleep(2)   # as a person does: once the window shows what it was sent
    ctypes.windll.user32.PostMessageW(handle(), 0x0010, 0, 0)


def open_window(theme: str, back: bool = False, preparing: bool = True) -> window.Window:
    wrapper = Path(tempfile.mkdtemp()) / "on_top.py"
    wrapper.write_text(WRAPPER.replace("PROGRAM", repr(str(window.PROGRAM))).replace("THEME", repr(theme)),
                       encoding="utf-8")
    shown = window.Window.start(print, wrapper, back=back, preparing=preparing)
    if shown is None:
        raise SystemExit("no window can be shown here")
    return shown


def finish(folder: Path, name: str, shown: window.Window, text: str) -> None:
    shown._send({"end": window.worded(text)})
    keep(folder, name)
    shown.proc.wait(timeout=30)


def main() -> None:
    ctypes.windll.user32.SetProcessDPIAware()
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        for back in (False, True):
            way = "going-back" if back else "update"
            shown = open_window(theme, back)
            shown.stoppable(True)
            for line in PREPARING:
                shown.say(line)
            keep(folder, f"{theme}-{way}-1-preparing")
            shown.stoppable(False)
            for line in REPLACING:
                if back:
                    line = (line.replace("0.3.7b3 by those of 0.3.8", "0.3.8 by those of 0.3.7b3")
                            .replace("that localm 0.3.8", "that localm 0.3.7b3"))
                shown.say(line)
            keep(folder, f"{theme}-{way}-2-running")
            done = "Went back to localm 0.3.7b3." if back else "Updated to localm 0.3.8."
            finish(folder, f"{theme}-{way}-3-done", shown, done)

        shown = open_window(theme)
        shown.stoppable(True)
        shown.say(PREPARING[0])
        press_close()
        keep(folder, f"{theme}-update-4-stopping")
        shown.stoppable(False)
        finish(folder, f"{theme}-update-5-stopped", shown, "The update to 0.3.8 was not started: you stopped it")

        shown = open_window(theme)
        for line in PREPARING:
            shown.say(line)
        finish(folder, f"{theme}-update-6-refused", shown,
               "The update to 0.3.8 was not started: the runtime needs 3.2 GB on the disk, and 1.1 GB are free")

        shown = open_window(theme)
        for line in PREPARING:
            shown.say(line)
        shown.stoppable(False)   # the question comes after the preparing
        asked = threading.Thread(target=shown.ask, daemon=True, args=(
            "these processes of localm run and nobody agreed to end them: chat (pid 4312). Close them, then "
            "try again; cancel leaves localm 0.3.7b3 as it is.",))
        asked.start()
        keep(folder, f"{theme}-update-7-question")
        press_close()
        asked.join(30)
        finish(folder, f"{theme}-update-8-cancelled", shown, "The update to 0.3.8 was not started: cancelled")


if __name__ == "__main__":
    main()
