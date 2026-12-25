# Update, roll back, uninstall

While its page is open, LocaLM looks for updates and tells you when there is one. In a terminal, run `localm update --check`. LocaLM
never installs an update without your yes.

| Installed with | Update |
|---|---|
| Setup | **Settings > System > Updates**, or `localm update` |
| Git clone | The same, or `git pull` and setup again. Use one way, not both. |
| pip | `pip install --upgrade localm` |
| Docker | Pull the new image and create the container again ([Docker](docker.md#updating)) |

## Update

On the page, open **Settings > System > Updates**, press **Check for updates**, then **Update now**. LocaLM stops, replaces its
files, and starts again. Your data stays.

After the download LocaLM stops and a small window shows what the update does. While it is only fetching and testing what it
needs, closing that window stops the update and LocaLM starts as before. Without a screen, or on a page open from another
computer, the page reconnects by itself when the update has ended. Where there is neither a window nor a terminal, an
update still fetching after 6 hours is stopped and LocaLM starts as before.

In a terminal:

```bash
localm update --check           # only look
localm update                   # look, ask, install
localm update --list            # show all versions
localm update --to VERSION      # install a certain version
```

Updates are signed. LocaLM refuses an update whose signature does not match. If you pick a certain version yourself, it warns you and
installs such a version only after you confirm.

## Go back to the previous version

Press **Roll back** in **Settings > System > Updates**, or run:

```bash
localm update --rollback
```

This downloads the previous version, so it needs an internet connection. **Choose a version** lets you pick any other release.

Before going to an older version, LocaLM saves a copy in `updates/` in the data folder. It holds your settings, the model list, the
keys you made for others, sign-ins, jobs, memory, plugins, coder sessions and Knowledge collections. Chats and models are not in it.

### If LocaLM does not start after an update

Run this in the LocaLM folder. It undoes an update that was interrupted:

```powershell
.\rollback.bat
```

```bash
bash rollback.sh
```

If it finds nothing to undo, run setup again and choose **Install again / repair** (in the setup window: **Repair or
reinstall**).

## Check and repair the files

LocaLM compares its program files with the release when it starts and tells you if some differ. To check or repair by hand, open
**Settings > System > Updates**, switch the view to **Advanced** and use **Integrity**, or run:

```bash
localm integrity                # compare
localm integrity --repair       # put the release's files back
localm integrity --keep         # keep your own changes and stop reporting them
```

This works for an install from a release. A Git clone and a pip install report "Not checked". For pip, use
`pip install --force-reinstall localm`.

## Uninstall

Setup removes what it installed and asks what to do with your data.

- **Window:** run `setup-gui.bat` or `./setup-gui.sh` and choose **Uninstall LocaLM from this computer**.
- **Windows console:** `.\setup.bat uninstall`
- **Linux, macOS:** `bash setup.sh --uninstall`

It removes the Python environment, the llama.cpp build, the shortcut or menu entry, and the `localm` command. Then you can delete the
LocaLM folder.

Warning: if your data is in `home` inside the LocaLM folder, deleting that folder deletes your models, chats and settings.

| Option | Effect |
|---|---|
| `--purge-data` | Also deletes the data folder. In a folder that existed before LocaLM, only LocaLM's own files are deleted. A folder that another LocaLM install uses is kept. |
| `--yes` | Asks nothing |

These stay behind:

- Chats that your browser keeps for the page. Clear them in the browser.
- `.localcoder` folders in your projects.
- uv and Python in your user profile, if you chose **Shared** during setup.

For pip, run `pip uninstall localm` and delete the data folder. For Docker, remove the container, then the volume with
`docker volume rm localm-data`.
