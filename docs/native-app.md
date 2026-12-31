# App window and program icon

LocaLM can open in a window of its own, and it can run under its own name and icon in place of `python`. The two are independent
of each other.

## App window, not a browser tab

Setup asks how the page should open. If you chose the app window, there is nothing more to do.

To add the window later, run setup again, choose **Install again / repair**, and pick **App window**. With pip:

```bash
pip install "localm[desktop]"
```

The next `localm gui` opens the window. If the window cannot open, LocaLM uses a browser tab.

### Settings

They are under **Settings > System > Desktop app**:

| Setting | Default | What it does |
|---|---|---|
| **Default window mode** (`desktop_window_mode`) | `auto` | `auto` opens the app window if it is installed. `browser` always opens a browser tab. Applies at the next start. |
| **Quit when the app window is closed** (`desktop_window_quit_on_close`) | Off | Off: closing hides the window and LocaLM keeps running. On: closing also stops LocaLM. |

`localm gui --no-browser` opens neither a window nor a tab.

### Close, reopen and stop

After you close the window, LocaLM is still running:

- **Windows:** right-click the LocaLM icon in the tray. **Open LocaLM** brings the window back, **Stop LocaLM** ends the program.
- **Linux:** a small status window has **Open** and **Stop**.
- **Terminal, any system:** `localm stop`

If a download is still being saved when you quit, LocaLM asks whether to **Wait** or **Quit anyway**. Quitting cancels the save and
deletes the incomplete file.

### What the window needs

| System | Needs |
|---|---|
| Windows | Microsoft Edge WebView2 |
| Linux | A desktop, and small system libraries such as `libxcb-cursor0`. Most desktops have them. On ARM64 also glibc 2.39 or newer, as in Ubuntu 24.04. On an older system setup says so and LocaLM opens in the browser. |
| macOS | Nothing extra. The window is not tested on a Mac. |

### Where it keeps its data

The sign-in and page storage are in `app-window/` in the [data folder](data.md). If the data folder is on a network drive or
cannot be written, the window forgets them when it closes.

On macOS the window uses the system's web storage. Deleting the data folder does not remove that.

## Run as LocaLM, not python

On Windows and Linux, setup builds a small program that starts LocaLM with its own name and icon. The Task Manager then shows
`LocaLM.exe`. With pip, or to build it again after a Python update:

```bash
localm make-launcher
localm make-launcher --force    # build it again
```

- **Windows:** the program is `localm-app\LocaLM.exe` in the Python environment. Double-click it to open LocaLM.
- **Linux:** the program is `bin/LocaLM` in the Python environment. The command also writes `LocaLM.desktop`, which you can copy
  to `~/.local/share/applications/`.

If a file is in use, close LocaLM and run the command with `--force` again.

On some Linux systems the program cannot run on its own. The menu entry then uses Python, and a process monitor shows `python`.
Everything else works the same.
