"""Draw the update window's question with the real window program, light and dark: at rest, with the mouse over
each button and with the keyboard's focus. For a machine that is thrown away: python scripts/window_buttons.py FOLDER"""
import ctypes
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import window_pictures as p  # noqa: E402

user = ctypes.windll.user32


def box():
    r = wintypes.RECT()
    ctypes.windll.dwmapi.DwmGetWindowAttribute(wintypes.HWND(p.handle()), 9, ctypes.byref(r), ctypes.sizeof(r))
    return r


def awareness() -> int:
    """0: Windows enlarges the finished window at 125 percent and above; 1 or 2: the window scales itself."""
    pid = wintypes.DWORD()
    user.GetWindowThreadProcessId(p.handle(), ctypes.byref(pid))
    process = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid.value)
    value = ctypes.c_int(-1)
    ctypes.windll.shcore.GetProcessDpiAwareness(process, ctypes.byref(value))
    ctypes.windll.kernel32.CloseHandle(process)
    return value.value


def mouse(x: int, y: int) -> None:
    user.SetCursorPos(x, y)
    time.sleep(0.3)
    user.mouse_event(0x0001, 1, 0, 0, 0)


def main() -> None:
    user.SetProcessDPIAware()
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        shown = p.open_window(theme)
        for line in p.PREPARING:
            shown.say(line)
        shown.stoppable(False)
        asked = threading.Thread(target=shown.ask, daemon=True, args=(
            "these processes of localm run and nobody agreed to end them: chat (pid 4312). Close them, then "
            "try again; cancel leaves localm 0.3.7b3 as it is.",))
        asked.start()
        time.sleep(2)
        print(f"DPI awareness of the window program: {awareness()}", flush=True)
        mouse(5, 5)
        p.keep(folder, f"{theme}-1-question")
        r = box()
        # the buttons sit 16 pixels in from the right and lower edges, about 39 high
        y = r.bottom - 1 - 16 - 19
        mouse(r.right - 1 - 16 - 30, y)
        p.keep(folder, f"{theme}-2-mouse-on-cancel")
        mouse(r.right - 1 - 16 - 130, y)
        p.keep(folder, f"{theme}-3-mouse-on-try-again")
        mouse(5, 5)
        user.SetForegroundWindow(p.handle())
        user.keybd_event(0x09, 0, 0, 0)
        user.keybd_event(0x09, 0, 2, 0)
        p.keep(folder, f"{theme}-4-keyboard-focus")
        p.press_close()
        asked.join(30)
        p.finish(folder, f"{theme}-5-closed", shown, "The update to 0.3.8 was not started: cancelled")


if __name__ == "__main__":
    main()
