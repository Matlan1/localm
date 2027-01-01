@echo off
rem ===========================================================================
rem  localm self-contained setup - double-click after cloning, anywhere.
rem
rem  Creates a private .venv in THIS folder and (optionally) keeps all data
rem  (models, config, logs, generated images) - and the Python runtime itself -
rem  in THIS folder too.  Multiple clones on one machine never see or affect each
rem  other.  Nothing is installed globally, and your PATH is left unchanged unless
rem  you opt into the global `localm` command near the end.
rem
rem  Detects your GPU and provisions the matching llama.cpp backend, so an
rem  NVIDIA, Intel, AMD, or CPU-only machine all get a working install. Vulkan
rem  runs on any GPU without a toolkit; CUDA/ROCm/SYCL are offered for
rem  NVIDIA/AMD/Intel respectively; CPU for machines with no GPU.
rem ===========================================================================
cd /d "%~dp0"
setlocal DisableDelayedExpansion
set "LOCALM_SETUP_ROOT=%CD%"
set "LOCALM_SETUP=1"

rem ---- command-line options ---------------------------------------------------
rem    uninstall  (or --uninstall / --rollback)  remove LocaLM from this folder
rem    --purge-data   with uninstall: also delete the saved data
rem    --yes, -y      with uninstall: do not ask
rem    finish-uninstall (or --finish-uninstall)  remove the folders an uninstall left for later
rem    --help, -h, /? show the options; any other option changes nothing
set "UNINSTALL=0"
set "PURGE=0"
set "UNYES=0"
set "FINISHONLY=0"
set "LOCALM_UNINSTALL="
set "SHOWHELP="
set "BADOPT="
:next_option
if [%1]==[] goto options_done
set "KNOWN="
if /i "%~1"=="uninstall" (set "UNINSTALL=1" & set "KNOWN=1")
if /i "%~1"=="--uninstall" (set "UNINSTALL=1" & set "KNOWN=1")
if /i "%~1"=="--rollback" (set "UNINSTALL=1" & set "KNOWN=1")
if /i "%~1"=="--purge-data" (set "PURGE=1" & set "KNOWN=1")
if /i "%~1"=="--yes" (set "UNYES=1" & set "KNOWN=1")
if /i "%~1"=="-y" (set "UNYES=1" & set "KNOWN=1")
if /i "%~1"=="finish-uninstall" (set "FINISHONLY=1" & set "KNOWN=1")
if /i "%~1"=="--finish-uninstall" (set "FINISHONLY=1" & set "KNOWN=1")
if /i "%~1"=="--help" (set "SHOWHELP=1" & set "KNOWN=1")
if /i "%~1"=="-h" (set "SHOWHELP=1" & set "KNOWN=1")
if "%~1"=="/?" (set "SHOWHELP=1" & set "KNOWN=1")
if not defined KNOWN if not defined BADOPT set "BADOPT=%~1"
shift /1
goto next_option
:options_done
if defined SHOWHELP goto show_help
if defined BADOPT goto bad_option
if not "%UNINSTALL%%FINISHONLY%"=="00" set "LOCALM_UNINSTALL=1"

rem ---- an update that is not finished --------------------------------------------
rem  Undoing it may replace this file: the command ends in the new start or in exit.
rem  One that is still there then could not be undone; the new .venv ends it.
set "LEFTUPDATE="
if defined LOCALM_UNINSTALL goto :update_gated
if not exist "%~dp0.localm-update\job.json" goto :update_gated
if defined LOCALM_GATE set "LEFTUPDATE=1" & goto :update_gated
set "LOCALM_GATE=1"
set "GATE=%~dp0scripts\update_gate.bat"
call "%%GATE%%" && "%~dp0setup.bat" %* || (
    pause
    exit /b 1
)
:update_gated
set "LOCALM_GATE="
cd /d "%~dp0" || goto :not_here
goto :here
:not_here
echo  setup.bat cannot run from a network folder: "%~dp0"
echo  Copy the folder to a drive of this computer, or map the share to a drive letter,
echo  and run setup.bat there.
if not defined GATE pause
exit /b 1
:here
setlocal EnableDelayedExpansion
set LOCALM_SETUP=1
title LocaLM setup
set "HBSEQ=0"
set "RUNTIME_OK=1"
set "VCMISSING="

if "%FINISHONLY%"=="1" goto finish_only

echo.
setlocal DisableDelayedExpansion
echo  LocaLM setup - self-contained install in: "%CD%"
endlocal
echo.

if "%UNINSTALL%"=="1" goto uninstall

rem ---- LocaLM is already set up here: install again, uninstall, or cancel ------
set "HAVEINSTALL=0"
if exist ".localm-install.json" set "HAVEINSTALL=1"
if exist ".venv\.localm-venv" set "HAVEINSTALL=1"
rem  LOCALM_SETUP_REPAIR makes the uv steps look for half-installed packages: set
rem  for an install again / repair and for a resumed setup.
set "LOCALM_SETUP_REPAIR="
if "%HAVEINSTALL%"=="1" set "LOCALM_SETUP_REPAIR=1"
if exist ".venv\Scripts\localm.exe" set "LOCALM_SETUP_REPAIR=1"
if "%HAVEINSTALL%"=="0" goto fresh_install
:ask_existing
echo  LocaLM is already set up in this folder. What would you like to do?
echo    [1] Install again / repair - your chats, settings and models are kept
echo    [2] Uninstall              - remove LocaLM from this computer
echo    [3] Cancel
set "EXPICK="
rem SETUP-Q: existing-install
set "ASKQ=  Pick 1, 2 or 3 [1]: " & call :ask EXPICK
if not defined EXPICK set "EXPICK=1"
call :check_pick EXPICK 3 || goto ask_existing
if "%EXPICK%"=="2" goto uninstall
if not "%EXPICK%"=="3" goto fresh_install
echo  Nothing changed.
pause
exit /b 0
:fresh_install

rem ---- LocaLM programs running from this folder hold files setup must replace ----
call :find_running
if not defined RUNPIDS goto running_done
echo.
echo  These programs are running from this folder and would block the update:
echo.
call :find_running show
echo.
set "STOPRUN="
rem SETUP-Q: running-localm
set "ASKQ=  Stop them and go on? [Y/n]: " & call :ask STOPRUN
if not defined STOPRUN set "STOPRUN=Y"
if /i "!STOPRUN:~0,1!"=="N" (
    echo  Nothing changed. Close them, then run setup again.
    pause
    exit /b 0
)
for %%p in (!RUNPIDS!) do taskkill /PID %%p /T /F >nul 2>nul
timeout /t 2 /nobreak >nul 2>nul
call :find_running
if defined RUNPIDS (
    echo.
    echo  [^^!] These programs could not be stopped:
    echo.
    call :find_running show
    echo.
    echo  Nothing changed. Close them by hand, then run setup again.
    pause
    exit /b 1
)
:running_done

rem ---- scratch folder and setup journal --------------------------------------
rem  Temporary files setup needs live in .\.localm-setup-tmp inside this folder,
rem  never in the system temp folder. The journal (.localm-setup-journal) gets one
rem  tab-separated line per event, in the format localm.install_manifest reads:
rem  "begin<TAB>step", "done<TAB>step", "complete" and "resume". A run that ends
rem  without "complete" was interrupted, whatever the cause. Run again, setup says
rem  where the last one stopped, reuses what finished and redoes the step that was
rem  cut short. LOCALM_SETUP_ABORT_AFTER=<step> stops a run right after a step
rem  ^(a testing aid^).
set "STMP=.localm-setup-tmp"
if not exist ".localm-setup-tmp" mkdir ".localm-setup-tmp" >nul 2>nul
rem  The output of a failed step, kept for report-issue.bat; setup-llama adds to it.
set "FAILLOG=.localm-setup-failure.log"
set "LOCALM_SETUP_FAILURE_LOG=!CD!\.localm-setup-failure.log"
set "STEPFAILED="
set "GAVEUP="
set "TAB="
for /f "delims=" %%T in ('powershell -NoProfile -Command "[char]9"') do set "TAB=%%T"
set "JRON=1"
if not defined TAB set "JRON=0"
if "%JRON%"=="0" echo  [^^!] Could not set up the setup journal - if this setup is interrupted it cannot say where it stopped.
set "RESUMING=0"
set "OPENSTEP="
set "OPENSET=;"
set "LASTDONE="
set "JCOMP=0"
set "JSEEN=0"
if "%JRON%"=="1" if exist ".localm-setup-journal" call :journal_read
if "%JSEEN%"=="1" if "%JCOMP%"=="1" del ".localm-setup-journal" >nul 2>nul
if "%JSEEN%"=="1" if "%JCOMP%"=="0" set "RESUMING=1"
if "%RESUMING%"=="1" set "LOCALM_SETUP_REPAIR=1"
if "%RESUMING%"=="1" call :resume_notice

rem ---- point at the graphical installer -------------------------------------
rem  Same install, same questions, in a window. Mentioned here rather than only
rem  in the README because the person who would rather not answer questions in a
rem  console is, by definition, already looking at one.
if exist "setup-gui.bat" (
    echo.
    echo  Prefer a window? Close this and double-click setup-gui.bat instead -
    echo  it performs this same setup graphically. Otherwise, carry on here.
)

rem ---- portable vs shared: where localm's Python tooling lives ---------------
rem  Portable pulls uv ITSELF (when we have to install it below), its managed
rem  Python, and its wheel cache INTO this folder, so the clone is truly
rem  self-contained (delete it and nothing is left behind) at the cost of a
rem  per-clone re-download. Shared reuses (or installs) uv at its normal
rem  per-user location and reuses its per-user Python + cache. Asked BEFORE the
rem  uv bootstrap below so a Portable pick also confines uv's own binary to this
rem  folder, not just the runtime it manages - silently installing a tool into
rem  the user's profile without ever asking where is exactly the kind of
rem  outside-the-root write this project forbids. The UV_* vars are set for
rem  THIS setup process only (not setx / not global), so they never touch any
rem  other uv project. --python-preference only-managed forces the contained
rem  download instead of reusing a system Python.
call :jr begin portable-choice
echo.
:ask_store
echo  Keep localm's Python tooling ^(uv itself, its runtime, and downloads^) inside this folder?
echo    [1] Portable - everything in this folder (self-contained; re-downloads per clone)
echo    [2] Shared   - reuse/install uv at its normal per-user location (faster; lives in your user profile; a new install adds it to your user PATH)
set "STOREPICK="
rem SETUP-Q: tooling-store
set "ASKQ=  Pick 1 or 2 [1]: " & call :ask STOREPICK
if not defined STOREPICK set "STOREPICK=1"
call :check_pick STOREPICK 2 || goto ask_store
set "CONTAINED=0"
set "PYPREF="
set "UVDIR="
if "%STOREPICK%"=="1" (
    set "CONTAINED=1"
    set "UV_PYTHON_INSTALL_DIR=!CD!\.python"
    set "UV_CACHE_DIR=!CD!\.cache"
    set "PYPREF=--python-preference only-managed"
    echo  Portable: uv, Python, and downloads all under this folder
) else (
    echo  Shared: reusing/installing uv and its Python + cache ^(outside this folder^).
)
rem  What the install manifest records about this choice.
set "UVSHARED="
set "RCFLAG="
set "PYDIR="
set "CACHEDIR="
if "%CONTAINED%"=="1" (
    set "RCFLAG=--runtime-contained"
    set "PYDIR=!CD!\.python"
    set "CACHEDIR=!CD!\.cache"
)
call :step_done portable-choice || exit /b 99

rem ---- uv is required; bootstrap it ourselves if it is missing --------------
rem  uv (Astral's fast Python package manager) drives the whole install: it builds
rem  the venv and resolves the GPU wheels. Rather than dead-ending with "go install
rem  it yourself", fetch it via Astral's official installer, then make it callable in
rem  THIS process. The installer updates the persistent USER PATH, but not the PATH
rem  of a shell that was already running, so we prepend its install dir here. We do
rem  not hide a bootstrap failure: we re-check that uv is actually callable and, if
rem  it is not, say so and show the manual options.
rem  Portable (CONTAINED=1) must not settle for whatever uv happens to already be
rem  on PATH - that could be a Shared install, winget, or a different clone
rem  entirely, and reusing it silently would break the "uv itself ... inside this
rem  folder" promise the user just picked two prompts ago. So Portable checks ONLY
rem  for ITS OWN confined copy at .\.uv; anything else on PATH is irrelevant to it
rem  and falls through to the same bootstrap a genuinely-missing uv would trigger.
rem  Shared keeps the original behaviour: any uv already on PATH is fine to reuse.
rem  The proxy of the Windows settings, for uv and everything else this run starts.
if exist "scripts\system_proxy.ps1" for /f "usebackq tokens=1,* delims==" %%a in (`powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\system_proxy.ps1" 2^>nul`) do (
    set "%%a=%%b"
    set "LOCALM_SETUP_PROXY=1"
)
if defined LOCALM_SETUP_PROXY echo  Downloading through the proxy of this computer: %HTTPS_PROXY%
if "%CONTAINED%"=="1" goto uv_check_portable
where uv >nul 2>nul
if not errorlevel 1 goto uv_ready
goto uv_missing

:uv_check_portable
if "%RESUMING%"=="1" if not "!OPENSET:;uv-portable;=!"=="!OPENSET!" if exist ".uv" call :redo_uv
if exist ".uv\uv.exe" (
    set "PATH=!CD!\.uv;!PATH!"
    set "UVDIR=!CD!\.uv"
    goto uv_ready
)

:uv_missing
echo  [^^!] uv (the Python package manager localm builds on) is not installed.
set "GETUV="
rem SETUP-Q: uv-install
set "ASKQ=  Install it now with Astral's official installer? [Y/n]: " & call :ask GETUV
if not defined GETUV set "GETUV=Y"
if /i "!GETUV:~0,1!"=="N" goto uv_manual

echo.
echo  Installing uv ...
set "UVSTEP=uv-bootstrap"
if "%CONTAINED%"=="1" set "UVSTEP=uv-portable"
call :jr begin %UVSTEP%
if "%CONTAINED%"=="1" (
    rem  Portable was picked: confine uv's OWN binary to this folder too, not just
    rem  the Python runtime it manages - UV_INSTALL_DIR is Astral's own documented
    rem  override for the installer's target dir. UV_UNMANAGED_INSTALL also
    rem  stops it adding .\.uv to the user PATH and writing an install receipt
    rem  under %LOCALAPPDATA%\uv.
    set "UV_INSTALL_DIR=!CD!\.uv"
    set "UV_UNMANAGED_INSTALL=!CD!\.uv"
    set "UVDIR=!CD!\.uv"
    echo  Portable: installing uv itself under .\.uv
)
rem  0.13.17, not 0.14: uv 0.14 refuses AMD's rocm-sdk-core (its command "amdclang++").
set "UV_INSTALLER_VERSION=0.13.17"
set "UV_INSTALLER_SHA256=41a22c3abfb499b2b8ab2949343e2cf06e8f6788f304490a7268909be5b51642"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12; $f=$null; $t=$null; $w=$null; try { $d=$env:STMP; if ($d) { $d=[IO.Path]::GetFullPath($d); if (-not [IO.Directory]::Exists($d)) { exit 63 }; if ($d.IndexOfAny([char[]]'[]') -ge 0) { $w=Join-Path ([IO.Path]::GetTempPath()) ('localm-uv-'+[guid]::NewGuid()); try { $null=[IO.Directory]::CreateDirectory($w) } catch { $w=$null; exit 63 }; $d=$w } } else { $d=[IO.Path]::GetTempPath() }; $f=Join-Path $d ('uv-installer-'+[guid]::NewGuid()+'.ps1'); try { $e=@($env:HTTPS_PROXY,$env:ALL_PROXY) | Where-Object { $_ } | Select-Object -First 1; if ($e) { if ($e -notmatch '://') { $e='http://'+$e }; $q=[Uri]$e; $x=New-Object Net.WebProxy($q); if ($q.UserInfo) { $c=@($q.UserInfo.Split(':',2) | ForEach-Object { [Uri]::UnescapeDataString($_) }); $x.Credentials=New-Object Net.NetworkCredential($c[0],[string]$c[1]) }; [Net.WebRequest]::DefaultWebProxy=$x }; Invoke-WebRequest -UseBasicParsing -Uri ('https://github.com/astral-sh/uv/releases/download/'+$env:UV_INSTALLER_VERSION+'/uv-installer.ps1') -OutFile $f -ErrorAction Stop } catch { try { [IO.File]::WriteAllText('.localm-setup-tmp\uv-download-error.txt', $_.Exception.Message) } catch { }; exit 61 }; $h=$null; $fs=$null; try { $fs=[IO.File]::Open($f,'Open','Read','Read'); $h=[BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($fs)).Replace('-','') } catch { }; if ($h -ne $env:UV_INSTALLER_SHA256) { exit 62 }; $t=Join-Path $d ('uv-tmp-'+[guid]::NewGuid()); try { $null=[IO.Directory]::CreateDirectory($t) } catch { $t=$null; exit 63 }; $env:TEMP=$t; $env:TMP=$t; $env:PSModulePath=$null; & powershell -NoProfile -ExecutionPolicy Bypass -File $f; exit $LASTEXITCODE } finally { if ($fs) { $fs.Dispose() }; if ($f) { Remove-Item -LiteralPath $f -Force -ErrorAction SilentlyContinue }; if ($t) { Remove-Item -LiteralPath $t -Recurse -Force -ErrorAction SilentlyContinue }; if ($w) { Remove-Item -LiteralPath $w -Recurse -Force -ErrorAction SilentlyContinue } }"
set "UVRC=%errorlevel%"
rem  407: the proxy wants a sign-in. The variable is looked at by its name, so its
rem  value stands on no command line.
set "PROXYSAYS="
if "%UVRC%"=="61" findstr /c:"(407)" ".localm-setup-tmp\uv-download-error.txt" >nul 2>nul && set "PROXYSAYS=The proxy asks for a name and password."
if defined PROXYSAYS (set HTTPS_PROXY & set ALL_PROXY) 2>nul | findstr "@" >nul && set "PROXYSAYS=The proxy did not accept the name and password in the proxy variable."
if "%UVRC%"=="61" echo  [^^!] Could not download the uv %UV_INSTALLER_VERSION% installer.
if defined PROXYSAYS echo      %PROXYSAYS%
if "%UVRC%"=="62" echo  [^^!] The downloaded uv installer did not match its expected checksum, or could not be read to check it, and was not run.
if "%UVRC%"=="63" echo  [^^!] Could not create a temporary folder in %STMP% for the uv installer.
if "%UVRC%"=="61" goto uv_refused
if "%UVRC%"=="62" goto uv_refused
if "%UVRC%"=="63" goto uv_refused
if not "%CONTAINED%"=="1" set "UVSHARED=--uv-shared-installed"
rem  Make the freshly installed uv callable for the rest of THIS run (the installer
rem  updates the persistent USER PATH, not this already-running shell). Prepend every
rem  dir Astral's installer might have used: an explicit %UV_INSTALL_DIR%, its
rem  %USERPROFILE%\.local\bin default, the older .cargo\bin, and the domain
rem  redirected-home %HOMEDRIVE%%HOMEPATH% form. If uv still is not found (an exotic
rem  install dir), the honest "open a new terminal" fallback below recovers via the
rem  persistent PATH the installer set.
rem  Harmless caveat: under this file's EnableDelayedExpansion a `!` inside the
rem  user's INHERITED PATH is dropped when PATH is re-assigned here.
rem  Proven harmless: this runs only in the uv-missing branch, the change is
rem  process-local (never the persistent PATH), and every OTHER tool the rest of
rem  setup runs resolves via an explicit path (.venv\Scripts, System32). A dir
rem  literally named with `!` in the inherited PATH is exotic, and a bulletproof-
rem  preserving assignment needs fragile batch not worth it here.
set "UVDIRS=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%HOMEDRIVE%%HOMEPATH%\.local\bin"
set "PATH=%UVDIRS%;%PATH%"
rem  UV_INSTALL_DIR itself is prepended fresh from !CD! here rather than
rem  read back - see test_uv_install_dir_is_actually_findable_on_path_after_a_bang_install.
if defined UV_INSTALL_DIR set "PATH=!CD!\.uv;!PATH!"
if "%CONTAINED%"=="1" if not exist ".uv\uv.exe" goto uv_portable_missing
where uv >nul 2>nul
if not errorlevel 1 goto uv_ready

echo.
echo  [^^!] uv still is not callable after the install attempt.
echo      Open a NEW terminal (so the updated PATH applies) and run setup.bat again,
echo      or install uv manually first, then re-run setup.bat:
call :uv_manual_hint
call :offer_report "localm setup could not install uv" "setup.bat tried Astral's installer but uv was still not callable afterwards."
echo.
pause
exit /b 1

:check_pick
rem  check_pick VAR LAST: exit 0 when VAR holds a number from 1 to LAST, else print
rem  a note and exit 1.
set "PICKV=!%~1!"
set "PICKOK="
for /l %%i in (1,1,%~2) do if "!PICKV!"=="%%i" set "PICKOK=1"
if defined PICKOK exit /b 0
echo  [^^!] Type a number from 1 to %~2.
exit /b 1

:uv_portable_missing
call :jr abandon %UVSTEP%
echo.
echo  [^^!] uv was not installed under .\.uv, so Portable cannot go on (another uv on
echo      PATH is not used: Portable keeps uv itself inside this folder).
echo      Run setup.bat again, or install uv manually and pick Shared:
call :uv_manual_hint
call :offer_report "localm setup could not install uv" "setup.bat ran Astral's installer for Portable but .uv\uv.exe was not there afterwards."
echo.
pause
exit /b 1

:uv_refused
call :jr abandon %UVSTEP%
echo.
echo  uv was not installed. Install it yourself, then re-run setup.bat:
call :uv_manual_hint
if not exist "%STMP%\uv-download-error.txt" >"%STMP%\uv-download-error.txt" echo The uv installer could not be downloaded or verified.
call :record_file "Installing uv" "%STMP%\uv-download-error.txt"
del "%STMP%\uv-download-error.txt" >nul 2>nul
call :offer_report "localm setup could not install uv" "setup.bat refused the uv installer: it could not be downloaded or did not match its pinned checksum."
echo.
pause
exit /b 1

:uv_manual
echo.
echo  Setup needs uv. Install it, then re-run setup.bat:
call :uv_manual_hint
echo.
pause
exit /b 1

:uv_ready
if defined UVSTEP call :step_done %UVSTEP% || exit /b 99

rem ---- create the venv in the repo root -------------------------------------
rem  An existing .venv is reused unless the user opts to replace it, so a
rem  re-run never ejects with a misleading "could not create" error (uv refuses
rem  to clobber an existing environment and returns non-zero). Python 3.12 is
rem  required by the AMD ROCm torch wheels; we standardise on it for all flavours.
set "PYVER=3.12"
rem  Portable: uv's scratch files (the lock files its source builds leave) go to
rem  .cache\tmp in this folder. Set only now, after uv is installed: the uv
rem  installer step above needs the system temp folder when this folder's path
rem  contains [ or ].
if "%CONTAINED%"=="1" if not exist ".cache\tmp" mkdir ".cache\tmp" >nul 2>nul
if "%CONTAINED%"=="1" set "TEMP=!CD!\.cache\tmp"
if "%CONTAINED%"=="1" set "TMP=!CD!\.cache\tmp"
rem  1 = verify against the platform's NATIVE certificate store (the Windows ROOT
rem  store) - the same trust a browser, or an IT-provisioned corporate/security-
rem  product proxy's injected root, already has, so a managed machine behind one
rem  verifies on the very first attempt with nothing ever shown (verified live:
rem  uv's own bundled-only default fails such a network with "invalid peer
rem  certificate: UnknownIssuer"; --system-certs does not). Falls back to false
rem  (uv's own bundled Mozilla root list) below ONLY on a certificate error - the
rem  one case native-store-first misses: a freshly-imaged Windows box whose ROOT
rem  store has not yet cached a legitimate CA chain (Windows updates that store
rem  on demand via SChannel / the browser only, never proactively). Real env var
rem  (UV_SYSTEM_CERTS is uv's own documented override), so every uv call for the
rem  REST of this run - venv creation, localm, the runtime wheel, torch/
rem  transformers - inherits whichever choice wins (see the venv-creation retry
rem  loop below for the actual fallback).
set "UV_SYSTEM_CERTS=1"

rem A .venv file can point uv at another environment.
if exist ".venv" if not exist ".venv\" (
    echo  [^^!] .venv in this folder is a file, not a folder. Setup stops so that the
    echo      environment it may point to is not changed. Move or delete the file,
    echo      then run setup again.
    pause
    exit /b 1
)

rem .venv already exists - is it one we created, or a foreign one?
set "OURS=0"
if exist ".venv\.localm-venv" set "OURS=1"
if exist ".venv\Scripts\localm.exe" set "OURS=1"
if "%RESUMING%"=="1" if not "!OPENSET:;venv;=!"=="!OPENSET!" if "!OURS!"=="0" if exist ".venv" call :jr begin venv & goto venv_resume
if not exist ".venv" call :jr begin venv & goto venv_create
if defined LEFTUPDATE echo  An update of LocaLM was interrupted: .venv is made again.
if defined LEFTUPDATE call :jr begin venv & goto venv_create
echo.
set "REPLACEVENV="
set "VENVKIND=Foreign"
if "%OURS%"=="1" set "VENVKIND=LocaLM"
rem SETUP-Q: replace-venv
set "ASKQ=  !VENVKIND! .venv found. Replace it? [y/N]: " & call :ask REPLACEVENV
if not defined REPLACEVENV set "REPLACEVENV=N"
if /i not "!REPLACEVENV:~0,1!"=="Y" (
    echo  Keeping existing .venv.
    call :jr begin venv
    goto venv_done
)
call :jr begin venv

:venv_create
echo.
echo  Creating .venv (Python %PYVER%) ...

rem  Captured, never shown live: the DEFAULT above (native store) already gets
rem  the common case right on the first try - a plain network and a network
rem  behind an IT-provisioned proxy both verify immediately, so this never shows
rem  the user anything beyond the line above. Capturing costs nothing observable
rem  even when the rare fallback below IS needed: a rejected TLS handshake fails
rem  in well under a second, and a real download still completes normally, just
rem  without a live byte-progress readout. A periodic heartbeat line (see
rem  :heartbeat_start below) covers the case that genuinely does take a while -
rem  a fresh machine downloading uv's managed Python - so that never looks
rem  like a hang.
:venv_retry
if exist "%STMP%\localm_uv_err.txt" del "%STMP%\localm_uv_err.txt"
call :heartbeat_start 15 "  ... still creating the environment (this can take a few minutes on a slow connection)"
uv venv --python %PYVER% %PYPREF% --clear .venv >"%STMP%\localm_uv_err.txt" 2>&1
if "!errorlevel!"=="0" (
    call :heartbeat_stop
    goto venv_create_ok
)
call :heartbeat_stop

rem  Failed silently so far. Only ever falls back once: if UV_SYSTEM_CERTS is
rem  already false, the fallback was already tried - show it for real below
rem  instead of guessing again.
if "%UV_SYSTEM_CERTS%"=="false" goto venv_show_failure
findstr /i "certificate" "%STMP%\localm_uv_err.txt" >nul 2>nul
if errorlevel 1 goto venv_show_failure
del "%STMP%\localm_uv_err.txt" 2>nul
echo  [i] Your system's certificate store did not verify a required download
echo      ^(possibly a freshly-installed Windows that has not cached the real
echo      certificate yet^). Falling back to uv's own verified certificate
echo      bundle ...
set "UV_SYSTEM_CERTS=false"
goto venv_retry

:venv_show_failure
type "%STMP%\localm_uv_err.txt" 2>nul
findstr /c:"os error 5" /c:"os error 32" "%STMP%\localm_uv_err.txt" >nul 2>nul
set "VENVLOCKISH=0"
if not errorlevel 1 set "VENVLOCKISH=1"
set "VENVNET=0"
findstr /c:"error sending request" /c:"dns error" /c:"client error (Connect)" "%STMP%\localm_uv_err.txt" >nul 2>nul
if not errorlevel 1 set "VENVNET=1"
call :record_file "Creating .venv" "%STMP%\localm_uv_err.txt"
del "%STMP%\localm_uv_err.txt" 2>nul
echo.

rem  "Access is denied"/"os error 5" (or "os error 32", a sharing violation)
rem  almost always means something still has a file inside .venv open, or an
rem  attribute is blocking the delete outright. We are localm; find and fix
rem  what we can before ever telling the user to go hunt for it themselves.
set "VENVREASON=generic"
if "!VENVNET!"=="1" set "VENVREASON=network"
if "!VENVLOCKISH!"=="1" (
    rem  A leftover read-only/hidden attribute (an interrupted previous
    rem  install, or how some packages ship their dist-info) makes Windows
    rem  refuse the delete with this exact error before anything is even
    rem  running. Clear it and retry once before looking for a process.
    attrib -R -H ".venv\*.*" /S /D >nul 2>nul
    if not defined VENV_ATTRIB_RETRIED (
        set "VENV_ATTRIB_RETRIED=1"
        goto venv_retry
    )

    call :find_venv_lockers
    if not "!LOCKERS!"=="" (
        echo  One or more localm processes from this folder look like they are
        echo  still running and holding .venv locked:
        echo.
        for /f "usebackq tokens=1,2 delims=|" %%a in ("%STMP%\localm_lockers.txt") do echo    - PID %%a  %%b
        echo.
        set "STOPPICK="
        rem SETUP-Q: venv-lockers
        set "ASKQ=  Stop them and retry now? [Y/n]: " & call :ask STOPPICK
        if not defined STOPPICK set "STOPPICK=Y"
        if /i not "!STOPPICK:~0,1!"=="N" (
            for /f "usebackq tokens=1,2 delims=|" %%a in ("%STMP%\localm_lockers.txt") do taskkill /PID %%a /T /F >nul 2>nul
            del "%STMP%\localm_lockers.txt" 2>nul
            timeout /t 2 /nobreak >nul 2>nul
            goto venv_retry
        )
        del "%STMP%\localm_lockers.txt" 2>nul
        set "VENVREASON=lockers_declined"
    ) else (
        if not defined VENV_WAIT_RETRIED (
            set "VENV_WAIT_RETRIED=1"
            echo  [i] .venv looks locked but nothing obvious owns it - it may be
            echo      a brief antivirus or search-indexer scan. Waiting a moment
            echo      and retrying once more ...
            timeout /t 3 /nobreak >nul 2>nul
            goto venv_retry
        )
        set "VENVREASON=unknown_lock"
    )
)

echo  [^^!] Could not create the environment.
if "!VENVREASON!"=="network" (
    echo      Python could not be downloaded. Check your internet connection, VPN or
    echo      proxy, then try again.
) else if "!VENVREASON!"=="lockers_declined" (
    echo      A localm process from this folder was still running and holding
    echo      .venv locked. Close it, then try again.
) else (
    if "!VENVREASON!"=="unknown_lock" (
        call :onedrive_root
        if defined ONEDRIVE_ROOT (
            echo      This folder is inside a OneDrive-synced location
            echo      ^(!ONEDRIVE_ROOT!^), which can briefly lock a file while it
            echo      syncs. Pausing OneDrive syncing for this folder, or moving
            echo      the clone outside it, usually fixes this.
        ) else (
            echo      Nothing obvious is holding .venv locked, so this is most
            echo      likely antivirus or security software briefly scanning the
            echo      folder, or a localm process this could not identify. Close
            echo      any open LocaLM windows and check your antivirus is not
            echo      scanning this folder.
        )
    ) else (
        echo      If you see "Access is denied" or "os error 5", a localm process is still running.
        echo      Please close any open LocaLM launchers, chat windows, or server consoles.
    )
)
echo.
set "RETRYPICK="
rem SETUP-Q: venv-retry
set "ASKQ=  Try again? [Y/n]: " & call :ask RETRYPICK
if not defined RETRYPICK set "RETRYPICK=Y"
if /i "!RETRYPICK:~0,1!"=="N" (
    echo  Setup aborted. Install Python %PYVER% if it is missing, or close processes and try again.
    call :offer_report "localm setup could not create the environment" "uv venv failed during setup."
    pause
    exit /b 1
)
goto venv_retry

:venv_create_ok
echo  Environment ready.
type nul > ".venv\.localm-venv"
rem  Record the environment now; the record at the end of setup repeats it.
setlocal DisableDelayedExpansion
.venv\Scripts\python -m localm.install_manifest record --root . --venv "%CD%\.venv" %RCFLAG% --python-dir "%PYDIR%" --cache-dir "%CACHEDIR%" --uv-dir "%UVDIR%" %UVSHARED% --note-uv-cache >nul 2>nul
endlocal
call :record_shared_uv
:venv_done
call :step_done venv || exit /b 99

rem ---- choose where data lives ----------------------------------------------
rem  Asked before anything writes data: setup-llama records its builds in this
rem  folder. See test_data_folder_is_chosen_before_the_runtime_is_provisioned.
rem  Default is CONTAINED (.\home): there is NO silent ~/.localm fallback. Anyone
rem  who wants a shared / other location picks Custom, and it is recorded
rem  explicitly in localm-home.cfg (asked + recorded, never guessed).
rem  A repair offers the data folder this install already uses first.
call :jr begin data-folder
.venv\Scripts\python -m localm.install_manifest data-note
.venv\Scripts\python -m localm.install_manifest current-data --root . >nul 2>nul
set "CURDATA_RC=%errorlevel%"
if "%CURDATA_RC%"=="3" goto data_folder_unavailable
if not "%CURDATA_RC%"=="0" goto choose_data_folder
echo.
echo  LocaLM's data for this folder is in:
.venv\Scripts\python -m localm.install_manifest current-data --root .
set "KEEPDATA="
rem SETUP-Q: keep-data
set "ASKQ=  Keep using it? [Y/n]: " & call :ask KEEPDATA
if not defined KEEPDATA set "KEEPDATA=Y"
if /i "!KEEPDATA:~0,1!"=="N" goto choose_data_folder
.venv\Scripts\python -m localm.install_manifest prepare-data --root . --keep-current
if "!errorlevel!"=="0" goto data_folder_chosen
goto choose_data_folder
:data_folder_unavailable
echo.
echo  [^^!] LocaLM's data for this folder is set to:
.venv\Scripts\python -m localm.install_manifest current-data --root .
echo      but that folder is not available right now (a drive that is not
echo      connected, or a network folder that is offline).
echo    [1] Stop setup - connect it, then run setup again
echo    [2] Choose a different data folder now
set "MISSPICK="
rem SETUP-Q: data-offline
set "ASKQ=  Pick 1 or 2 [1]: " & call :ask MISSPICK
if not defined MISSPICK set "MISSPICK=1"
call :check_pick MISSPICK 2 || goto data_folder_unavailable
if "%MISSPICK%"=="2" goto choose_data_folder
echo.
echo  Setup stopped. Connect the data folder, then run setup again.
pause
exit /b 1
:choose_data_folder
echo.
echo  Where should localm keep its data (models, config, logs, images)?
echo    [1] Portable: your models, chats and settings are kept inside the LocaLM folder
echo        (in home). If you delete the LocaLM folder, they are deleted too.
echo    [2] Custom path       - a folder you choose (e.g. a shared models drive)
rem  set /p (type a number, then Enter), NOT `choice`: `choice` returns on a single
rem  keypress, so the user's habitual confirming Enter used to leak into the custom
rem  path's set /p below and be read as an empty path (SETUP-2). With set /p the
rem  Enter belongs to THIS prompt, so the path prompt starts clean.
set "DATAPICK="
rem SETUP-Q: data-folder
set "ASKQ=  Pick 1 or 2 [1]: " & call :ask DATAPICK
if not defined DATAPICK set "DATAPICK=1"
call :check_pick DATAPICK 2 || goto choose_data_folder
rem  Single-line `if ... call` into goto/label subroutines (defined at the end):
rem  a `call` plus nested if/else INSIDE an `if (...)` block trips cmd.exe's
rem  parenthesis parser ("The syntax of the command is incorrect."), so keep the
rem  data-folder flow out of blocks entirely. Both subroutines create the folder
rem  through install_manifest prepare-data, which records it for uninstall.
if "%DATAPICK%"=="2" call :do_custom_home
if not "%DATAPICK%"=="2" call :portable_home
:data_folder_chosen
call :step_done data-folder || exit /b 99

rem ---- browser tab or standalone app window? ---------------------------------
rem  Decides whether the `desktop` extra (pywebview) gets installed at all - a
rem  NEW dependency (pythonnet) every fresh install would otherwise take on
rem  unasked. Default stays Browser for exactly that reason (no surprise new
rem  deps, no silent behavior change). Runtime override
rem  without re-running setup: Settings -> Desktop app -> Default window mode
rem  (config key desktop_window_mode, "auto" - use it if installed - or
rem  "browser"). Leaving that key at its "auto" default here is deliberate:
rem  once the extra IS installed, "auto" already means "use it", so setup
rem  needs no config.json write of its own.
echo.
:ask_window
echo  Open localm's GUI as its own app window, or in your browser?
echo    [1] Browser    - opens in your default browser (no extra install)
echo    [2] App window - its own window, no browser tab (installs localm[desktop])
set "WPICK="
rem SETUP-Q: window-mode
set "ASKQ=  Pick 1 or 2 [1]: " & call :ask WPICK
if not defined WPICK set "WPICK=1"
call :check_pick WPICK 2 || goto ask_window
rem  The pip extras come from localm.setup_spec, the list every setup variant installs.
set "XWIN="
if "%WPICK%"=="2" set "XWIN=app-window"
set "EXTRAS="
.venv\Scripts\python -m localm.setup_spec extras %XWIN% > "%STMP%\localm_extras.txt" 2>nul
if exist "%STMP%\localm_extras.txt" for /f "usebackq delims=" %%a in ("%STMP%\localm_extras.txt") do set "EXTRAS=%%a"
del "%STMP%\localm_extras.txt" 2>nul
if not defined EXTRAS goto extras_failed
rem  WINMODE is that answer in words. The shortcut prompt and the closing
rem  "how to start" lines below both describe what the GUI will actually do,
rem  and that depends on THIS choice - `localm gui` opens a native window when
rem  the desktop extra is installed and a browser tab when it is not. Saying
rem  "Web GUI directly" to someone who picked the app window is simply wrong.
set "WINMODE=in your browser"
if "%WPICK%"=="2" set "WINMODE=in its own app window"

rem ---- install localm (editable) into the venv ------------------------------
rem  Base install first: GGUF chat needs no PyTorch, so this alone is a working
rem  install. The GPU/torch stack for HuggingFace models is added below to match
rem  the detected vendor. [voice] ships speech-to-text; its Whisper model is only
rem  downloaded after the user consents in the GUI.
call :jr begin install-localm
echo.
echo  Installing localm into .venv ...
rem  NO heartbeat here, deliberately. uv writes STRAIGHT TO THE CONSOLE at this
rem  site, so it already draws a live byte-progress readout - and it redraws that
rem  readout IN PLACE (cursor up N lines, rewrite). A second writer printing into
rem  the same console desynchronises the redraw: uv's next frame lands a line low,
rem  the previous frame is stranded on screen for good, and the heartbeat's own
rem  line is overwritten by the redraw that follows it. Reported live as garbled
rem  progress bars during the torch install. The heartbeat is ONLY correct where
rem  uv's output is CAPTURED and the console would otherwise be silent - the ONE
rem  such site is :venv_retry above. Do not copy it back here.
rem  The packages come from the uv.lock in this folder (exact versions, each file
rem  checked against its sha256); localm.setup_spec install-args says how.
set "INSARGS="
.venv\Scripts\python -m localm.setup_spec install-args %EXTRAS% > "%STMP%\localm_install.txt"
if "!errorlevel!"=="0" if exist "%STMP%\localm_install.txt" for /f "usebackq delims=" %%a in ("%STMP%\localm_install.txt") do set "INSARGS=%%a"
del "%STMP%\localm_install.txt" 2>nul
if not defined INSARGS echo  [^^!] Installing the newest versions the project allows instead of the locked set.
set "UVRUN=uv"
set "UVNAME=Installing localm"
set "UVHOW=offer"
if defined INSARGS set "UVARGS=%INSARGS%"
if not defined INSARGS set "UVARGS=pip install -p .venv -e ".[%EXTRAS%]""
call :uv_step
if "!errorlevel!"=="0" goto install_ok
echo  [^^!] Install failed - see the error above.
echo      If it says a file is in use or access is denied, a LocaLM program is still
echo      running from this folder. Close it, run setup.bat again and pick [1] Install
echo      again / repair. Until then this folder is partly updated. Your chats,
echo      settings and models are untouched.
call :offer_report "localm install failed during setup" "installing localm and its packages failed."
pause
exit /b 1
:extras_failed
echo  [^^!] Could not read the list of features to install ^(python -m localm.setup_spec extras^).
call :offer_report "localm setup could not read its install list" "python -m localm.setup_spec extras gave no answer in the new .venv."
pause
exit /b 1
:install_ok
if defined LEFTUPDATE ".venv\Scripts\python.exe" -I -S localm\update_mechanism setup-done . || echo  [^^!] Setup goes on. Run it again to end the interrupted update.
call :step_done install-localm || exit /b 99

rem ---- install the native-runtime wheel (self-contained inference) ----------
rem  localm-llama-runtime carries llama.dll + ggml inside this venv so the
rem  project never depends on a folder elsewhere on disk. Installed empty here;
rem  `localm setup-llama` downloads/copies the actual binaries into it below.
call :jr begin native-runtime
set "UVNAME=Installing the runtime package"
set "UVHOW=no-offer"
set "UVARGS=pip install -p .venv -e ".\runtime""
call :uv_step

rem ---- detect the GPU + recommended backend (the ONE tested policy) ----------
rem  `python -m localm.hwdetect` prints "<vendor> <install-backend>" - the same
rem  arch-aware policy setup.sh uses, so the two installers can never drift. On
rem  Windows NVIDIA gets cuda (the release ships a self-contained cudart bundle,
rem  so it is out-of-the-box with no Toolkit and setup-llama falls back to vulkan
rem  if the driver is too old). An AMD card gets the self-contained amd-rocm
rem  build of its family, hip when no such build has its chip and the hip build
rem  does, and vulkan when neither has it.
echo.
echo  Detecting graphics hardware ...
set "VENDOR=none"
set "REC=cpu"
.venv\Scripts\python -m localm.hwdetect > "%STMP%\localm_hw.txt" 2>nul
if exist "%STMP%\localm_hw.txt" (
    for /f "usebackq tokens=1,2" %%a in ("%STMP%\localm_hw.txt") do (
        set "VENDOR=%%a"
        set "REC=%%b"
    )
)
del "%STMP%\localm_hw.txt" 2>nul
if "%VENDOR%"=="" set "VENDOR=none"
if "%REC%"=="" set "REC=cpu"
echo  Detected graphics vendor: %VENDOR%
echo  Recommended inference backend: %REC%

rem  Plain-language opt-out before the numbered menu below: on blank Enter that
rem  menu defaults to REC, so a GPU box would otherwise fetch and load-test a
rem  sizeable GPU runtime by default even for someone who wants CPU only.
rem  Downgrades the DEFAULT the menu offers; cpu is still in the menu regardless.
rem  Not asked when the graphics card could not be read (VENDOR unknown).
set "CPUONLY="
if /i not "%REC%"=="cpu" if /i not "%VENDOR%"=="unknown" (
    set "GPUUSE="
    rem SETUP-Q: gpu-use
    set "ASKQ=  GPU acceleration looks available (%VENDOR%). Use it? [Y/n] (n = CPU only): " & call :ask GPUUSE
    if not defined GPUUSE set "GPUUSE=Y"
    if /i "!GPUUSE:~0,1!"=="N" set "REC=cpu" & set "CPUONLY=cpu"
)

rem ---- choose the llama.cpp backend (recommended pre-selected) ---------------
rem  `python -m localm.setup_spec backend-menu [cpu] --keys FILE` prints the list
rem  every setup variant shows and writes one "number key" line per entry to FILE:
rem  the builds setup-llama has for this OS and CPU architecture, worded for the
rem  card of this machine, then "own". BKEY_<number> maps a picked number to its
rem  backend, BOPT_<number> to a further setup-llama option ("--keep-choice").
rem  "own-build" is the user's own build that is installed and stays.
for /l %%i in (1,1,30) do set "BKEY_%%i=" & set "BOPT_%%i="
set "SLOPT="
set "BMAX="
:ask_backend
del "%STMP%\localm_menu.txt" 2>nul
echo.
echo  Native inference runtime ^(llama.cpp^) - press Enter for [1]:
.venv\Scripts\python -m localm.setup_spec backend-menu %CPUONLY% --keys "%STMP%\localm_menu.txt" 2>nul
if exist "%STMP%\localm_menu.txt" for /f "usebackq tokens=1,2,3" %%a in ("%STMP%\localm_menu.txt") do set "BKEY_%%a=%%b" & set "BOPT_%%a=%%c" & set "BMAX=%%a"
del "%STMP%\localm_menu.txt" 2>nul
set "BACKEND="
if not defined BMAX goto backend_menu_missing
echo    ^(your pick is load-tested; a failure offers Vulkan, never a silent swap^)
set "BSEL="
rem SETUP-Q: backend
set "ASKQ=  Pick 1-!BMAX! [1]: " & call :ask BSEL
if not defined BSEL set "BSEL=1"
call :check_pick BSEL !BMAX! || goto ask_backend
set "BNUM=1"
for /f "delims=0123456789" %%x in ("!BSEL!") do set "BNUM=0"
if "!BNUM!"=="1" if defined BKEY_%BSEL% set "BACKEND=!BKEY_%BSEL%!" & set "SLOPT=!BOPT_%BSEL%!"
rem  A number the menu did not list on this machine falls back to the recommendation.
if not defined BACKEND if "!BNUM!"=="1" echo   [!BSEL!] is not offered on this machine; using !REC!.
if not defined BACKEND set "BACKEND=!REC!"
goto backend_chosen
:backend_menu_missing
echo  [^^!] Could not list the llama.cpp backends for this machine; using !REC!.
set "BACKEND=!REC!"
:backend_chosen

rem ---- PyTorch + transformers for HuggingFace models (FOLLOWS your backend) --
rem  PyTorch powers the HuggingFace/transformers backend; GGUF chat needs none of
rem  it. The variant FOLLOWS the llama.cpp backend you picked above (not just the
rem  detected vendor), so choosing the vendor-neutral 'vulkan' runtime does NOT
rem  drag in the AMD ROCm stack (the reported SETUP-1 surprise). One shared policy
rem  decides it - `hwdetect torch-args <backend>` resolves the exact wheel SOURCE
rem  for THIS hardware+OS (including AMD-on-Windows per gfx family: gfx103X uses the
rem  bundled self-contained build, RX 7000/9000 use AMD's Windows ROCm wheels), so
rem  setup.bat and setup.sh can never disagree and every card gets correct packages.
call :jr begin torch
set "TORCHSPEC="
.venv\Scripts\python -m localm.hwdetect torch-args %BACKEND% > "%STMP%\localm_torch.txt" 2>nul
if exist "%STMP%\localm_torch.txt" for /f "usebackq delims=" %%a in ("%STMP%\localm_torch.txt") do set "TORCHSPEC=%%a"
del "%STMP%\localm_torch.txt" 2>nul
echo.
rem  The uv of LocaLM's own list, whatever uv this PC has.
if exist ".venv\Scripts\uv.exe" set "UVRUN=.venv\Scripts\uv.exe"
rem  NO heartbeat around the installs below, deliberately - see the base install
rem  above for the mechanism. uv's output goes straight to the console here, so it
rem  already shows live per-package byte progress (which is exactly what a
rem  gigabyte-plus torch download needs), and a second writer would corrupt that
rem  in-place redraw rather than reassure anyone.
set "UVHOW=no-offer"
if not defined TORCHSPEC (
    echo  Skipping the PyTorch/transformers stack ^(not needed for GGUF chat^).
) else if "%TORCHSPEC%"=="-e .[gpu]" (
    rem  gfx103X (RX 6000): the bundled self-contained build carries torch + the HF
    rem  stack + the ROCm runtime; add audio (soundfile) for unified-audio models.
    echo  Installing PyTorch ^(AMD ROCm, gfx103X^) + transformers ...
    set "UVNAME=Installing PyTorch"
    set "UVARGS=pip install -p .venv -e ".[gpu,audio]""
    call :uv_step
    if not "!errorlevel!"=="0" echo  [^^!] ROCm torch install failed. GGUF chat still works. ^(see docs/gpu-setup.md^)
) else (
    echo  Installing PyTorch + transformers ...
    set "UVNAME=Installing PyTorch"
    set "UVARGS=pip install -p .venv %TORCHSPEC%"
    call :uv_step
    if not "!errorlevel!"=="0" echo  [^^!] torch install failed. GGUF chat still works. ^(see docs/gpu-setup.md^)
    .venv\Scripts\python -m localm.hwdetect torch-pins --out ".venv\localm-torch-pins.txt"
    if "!errorlevel!"=="0" (
        set "UVNAME=Installing transformers"
        set "UVARGS=pip install -p .venv -e ".[hf,audio]" -c ".venv\localm-torch-pins.txt""
        call :uv_step
    )
    if not "!errorlevel!"=="0" echo  [^^!] transformers install failed. GGUF chat still works. ^(see docs/gpu-setup.md^)
    .venv\Scripts\python -m localm.hwdetect torch-coupled --out ".venv\localm-torch-coupled.txt"
    if "!errorlevel!"=="0" (
        set "UVNAME=Installing timm and open_clip"
        set "UVARGS=pip install -p .venv -r ".venv\localm-torch-coupled.txt" -c ".venv\localm-torch-pins.txt""
        call :uv_step
    )
    if not "!errorlevel!"=="0" echo  [^^!] timm / open_clip install failed. Image and CLIP models need them. ^(see docs/gpu-setup.md^)
)
call :step_done torch || exit /b 99

rem ---- provision the native llama.cpp binaries ------------------------------
rem  The binaries are large and license/provenance-sensitive, so they are never
rem  committed to git. setup-llama fetches the prebuilt matching the chosen
rem  backend from upstream llama.cpp releases (AMD uses a self-contained ROCm
rem  build), and places them in this venv so the install is runnable.
set "SLFORCE="
if "%RESUMING%"=="1" if not "!OPENSET:;native-runtime;=!"=="!OPENSET!" set "SLFORCE=--force"
rem  SLB: the backends setup-llama has a build of, as "a|b|c", for the
rem  "provision later" hint.
set "SLB="
.venv\Scripts\python -m localm.setup_spec backend-hint > "%STMP%\localm_hint.txt" 2>nul
if exist "%STMP%\localm_hint.txt" for /f "usebackq delims=" %%a in ("%STMP%\localm_hint.txt") do set "SLB=%%a"
del "%STMP%\localm_hint.txt" 2>nul
if not defined SLB set "SLB=backend"
rem  setup-llama exit 3 is localm.setup_spec.VC_RUNTIME_ABSENT_EXIT: the runtime is
rem  in place but Windows lacks the Visual C++ Redistributable, and setup-llama
rem  printed the remedy. Setup goes on with RUNTIME_OK=0 and VCMISSING=1 and no
rem  report offer.
echo.
if /i "%BACKEND%"=="own" (
    set "LLAMABUILD="
    rem SETUP-Q: own-build-dir
    set "ASKQ=  Path to your llama.cpp build dir with llama.dll (blank = skip): " & call :ask LLAMABUILD
    if not "!LLAMABUILD!"=="" (
        .venv\Scripts\localm setup-llama --from "!LLAMABUILD!" --force
        if "!errorlevel!"=="3" (
            set "RUNTIME_OK=0"
            set "VCMISSING=1"
            set "PFHINT=.venv\Scripts\localm setup-llama"
        ) else if not "!errorlevel!"=="0" (
            set "PFHINT=.venv\Scripts\localm setup-llama --from "!LLAMABUILD!" --force"
            set "PFDETAIL=Provisioning the native llama.cpp runtime with --from failed during setup."
            call :provision_failed || exit /b 1
        )
    ) else (
        echo  Skipped - provision later: .venv\Scripts\localm setup-llama --backend ^<!SLB!^>
        set "RUNTIME_OK=0"
        set "PFHINT=.venv\Scripts\localm setup-llama --backend <!SLB!>"
    )
) else if /i "%BACKEND%"=="own-build" (
    .venv\Scripts\localm setup-llama --yes
    if "!errorlevel!"=="3" (
        set "RUNTIME_OK=0"
        set "VCMISSING=1"
        set "PFHINT=.venv\Scripts\localm setup-llama"
    ) else if not "!errorlevel!"=="0" (
        set "PFHINT=.venv\Scripts\localm setup-llama --backend %REC%"
        set "PFDETAIL=Your own llama.cpp build did not pass the load test. It stays installed."
        call :provision_failed || exit /b 1
    )
) else (
    .venv\Scripts\localm setup-llama --backend %BACKEND% %SLFORCE% %SLOPT%
    if "!errorlevel!"=="3" (
        set "RUNTIME_OK=0"
        set "VCMISSING=1"
        set "PFHINT=.venv\Scripts\localm setup-llama"
    ) else if not "!errorlevel!"=="0" (
        set "PFHINT=.venv\Scripts\localm setup-llama --backend %BACKEND% --force"
        if defined SLOPT set "PFHINT=!PFHINT! !SLOPT!"
        set "PFDETAIL=Provisioning the native llama.cpp runtime (--backend %BACKEND%) failed during setup."
        call :provision_failed || exit /b 1
    )
)

call :step_done native-runtime || exit /b 99

rem ---- build the native LocaLM.exe launcher ---------------------------------
call :jr begin launcher
rem  So the running server shows as LocaLM.exe in Task Manager (not python.exe)
rem  and carries the LocaLM icon. It is a branded copy of the venv interpreter,
rem  placed in .venv\localm-app, self-contained in this clone. `localm gui` still
rem  works if this step fails; it never blocks the install.
echo.
echo  Branding the app executable ^(so it shows as LocaLM, not python^) ...
.venv\Scripts\python -m localm make-launcher --force --quiet
if not "!errorlevel!"=="0" echo  [^^!] Could not build LocaLM.exe - `localm gui` still works ^(shows python.exe^).
call :step_done launcher || exit /b 99

rem ---- optional desktop shortcut ----------------------------------------------
echo.
:ask_shortcut
echo  Create a desktop shortcut?
echo    [1] LocaLM launcher - choose GUI / chat / server / coder each time you start
echo    [2] Straight to the GUI - skips that menu, opens %WINMODE%
echo    [3] No shortcut
rem  set /p for a consistent "type a number then Enter" across every menu.
set "SCPICK="
rem SETUP-Q: shortcut
set "ASKQ=  Pick 1, 2 or 3 [1]: " & call :ask SCPICK
if not defined SCPICK set "SCPICK=1"
if /i "%SCPICK:~0,1%"=="Y" set "SCPICK=1" & echo  ^(y taken as [1]^)
call :check_pick SCPICK 3 || goto ask_shortcut
set "SCSTEP="
if "%SCPICK%"=="1" call :intend_shortcut
if "%SCPICK%"=="2" call :intend_shortcut
rem  localm makes, journals and records the shortcut; SCMADE is set when one was
rem  made.
if "%SCPICK%"=="1" (
    .venv\Scripts\python -m localm.winshortcut launcher --root .
    if "!errorlevel!"=="0" set "SCMADE=1"
)
if "%SCPICK%"=="2" (
    .venv\Scripts\python -m localm.winshortcut gui --root .
    if "!errorlevel!"=="0" set "SCMADE=1"
)
if "%SCPICK%"=="3" echo  No shortcut created.
if defined SCSTEP call :step_done menu-entry || exit /b 99

rem ---- optional: make `localm` runnable from any terminal --------------------
rem  Adds a small `localm` shim in .\bin and appends ONLY .\bin to your USER PATH
rem  via the registry (never setx, which truncates + corrupts PATH; never the venv
rem  Scripts dir, which would shadow your own python/pip). Fully reversible by the
rem  uninstaller. Default No - the CLI already works via .venv\Scripts\localm.
echo.
echo  Make 'localm' runnable from any terminal? (adds .\bin to your PATH)
set "GLOBALPICK="
rem SETUP-Q: global-command
set "ASKQ=  [y/N]: " & call :ask GLOBALPICK
if not defined GLOBALPICK set "GLOBALPICK=N"
set "PATHDIR="
set "CMDSHIM="
set "PATHMOD="
set "GCRC=99"
set "GCSTEP="
if /i "%GLOBALPICK%"=="y" call :intend_command
if /i "%GLOBALPICK%"=="y" .venv\Scripts\python -m localm.globalcmd install --root .
if /i "%GLOBALPICK%"=="y" set "GCRC=!errorlevel!"
rem  globalcmd exit code: 0 = installed + PATH modified; 20 = installed but PATH was
rem  already set (record the command but NOT --path-modified, so the manifest never
rem  claims a change it did not make); anything else = failed (record nothing). Flat
rem  single-line ifs, not a paren block, to dodge cmd.exe's nested-paren parser.
if "!GCRC!"=="0" set "PATHMOD=--path-modified"
if "!GCRC!"=="0" set "PATHDIR=!CD!\bin"
if "!GCRC!"=="0" set "CMDSHIM=!CD!\bin\localm.cmd"
if "!GCRC!"=="20" set "PATHDIR=!CD!\bin"
if "!GCRC!"=="20" set "CMDSHIM=!CD!\bin\localm.cmd"
if not defined CMDSHIM goto globalcmd_recorded
setlocal DisableDelayedExpansion
.venv\Scripts\python -m localm.install_manifest record --root . --path-dir "%PATHDIR%" --command-shim "%CMDSHIM%" %PATHMOD% >nul 2>nul
endlocal
:globalcmd_recorded
if defined GCSTEP call :step_done global-command || exit /b 99

rem ---- choose which plugins to enable ---------------------------------------
rem  `localm plugin setup` prints its own header (it states chat is always on),
rem  so this is just a section divider - do not repeat that line here.
echo.
echo  Optional features (plugins):
rem SETUP-Q: plugins
rem SETUP-Q: plugin-deps
set "PLUGINS_OK=1"
.venv\Scripts\localm plugin setup
if not "!errorlevel!"=="0" set "PLUGINS_OK=0"
if "%PLUGINS_OK%"=="0" echo  [^^!] The optional features did not finish installing. Finish them later with:  .venv\Scripts\localm plugin setup

rem ---- record what we installed (uninstall removes ONLY what we created) -----
rem  The data folder was recorded when it was chosen (prepare-data).
call :jr begin record
setlocal DisableDelayedExpansion
.venv\Scripts\python -m localm.install_manifest record --root . --venv "%CD%\.venv" --lib-dir "%CD%\runtime\localm_llama_runtime\lib" %RCFLAG% --python-dir "%PYDIR%" --cache-dir "%CACHEDIR%" --uv-dir "%UVDIR%" %UVSHARED% --path-dir "%PATHDIR%" --command-shim "%CMDSHIM%" %PATHMOD% --note-uv-cache >nul
endlocal
if not "!errorlevel!"=="0" echo  [^^!] Could not record the install manifest (uninstall will be conservative).
call :record_shared_uv
call :step_done record || exit /b 99
call :jr complete
if not defined STEPFAILED if "%RUNTIME_OK%"=="1" del "%FAILLOG%" >nul 2>nul
if exist ".localm-setup-tmp" rmdir /s /q ".localm-setup-tmp" >nul 2>nul

rem ---- done ------------------------------------------------------------------
echo.
echo  Done. Setup complete.
if "%PLUGINS_OK%"=="0" echo  [^^!] The optional features did not finish installing. Finish them any time with:  .venv\Scripts\localm plugin setup
if "%RUNTIME_OK%"=="0" echo.
if "%RUNTIME_OK%"=="0" if defined VCMISSING echo  [^^!] No model can load yet - Windows lacks the Microsoft Visual C++ Redistributable.
if "%RUNTIME_OK%"=="0" if defined VCMISSING echo      Install it from https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist
if "%RUNTIME_OK%"=="0" if defined VCMISSING echo      or run this, which offers to install it:
if "%RUNTIME_OK%"=="0" if not defined VCMISSING echo  [^^!] No model can load yet - the native llama.cpp runtime did not finish
if "%RUNTIME_OK%"=="0" if not defined VCMISSING echo      provisioning. Finish it any time with:
if "%RUNTIME_OK%"=="0" echo        !PFHINT!
rem  The backend setup-llama recorded as installed, when it differs from the pick.
set "INSTALLEDBK="
if exist "runtime\localm_llama_runtime\lib\.localm-backend" for /f "usebackq tokens=1" %%a in ("runtime\localm_llama_runtime\lib\.localm-backend") do if not defined INSTALLEDBK set "INSTALLEDBK=%%a"
set "BKSWAP=0"
if "%RUNTIME_OK%"=="1" if /i not "%BACKEND%"=="own" if /i not "%BACKEND%"=="own-build" if defined INSTALLEDBK if /i not "!INSTALLEDBK!"=="%BACKEND%" set "BKSWAP=1"
if "%BKSWAP%"=="1" echo.
if "%BKSWAP%"=="1" echo  [^^!] The %BACKEND% runtime did not load here; !INSTALLEDBK! is installed and in use.
if "%BKSWAP%"=="1" echo      Retry %BACKEND% any time with:  .venv\Scripts\localm setup-llama --backend %BACKEND% --force
if defined GAVEUP echo  [^^!] Setup finished without: !GAVEUP!. To add them, run setup.bat again and pick install again / repair.
if defined GAVEUP echo      If that fails too, please send a report with report-issue.bat, it helps us fix this.
rem  Tell them how to start the way THEY chose - SCPICK 1/2 created a desktop
rem  shortcut, so name that; only the "no shortcut" case falls back to the bat.
if defined SCMADE if "%SCPICK%"=="1" echo  Start it from the LocaLM shortcut on your desktop.
if defined SCMADE if "%SCPICK%"=="2" echo  Start it from the LocaLM shortcut on your desktop - it opens %WINMODE%.
if not defined SCMADE echo  Run localm-launcher.bat to start.
if defined SCMADE if "%SCPICK%"=="1" echo  Or run localm-launcher.bat from this folder.
if defined SCMADE if "%SCPICK%"=="2" echo  For chat / server / coder mode, run localm-launcher.bat from this folder.
echo  To uninstall later, run setup.bat again and pick Uninstall.
echo.
pause
exit /b 0

rem ===========================================================================
rem  Uninstall. localm.install_manifest does the removal: what setup recorded
rem  (.localm-install.json) plus LocaLM's own fixed folders here, the saved data
rem  only when asked, and never a path it has no record or rule for. It leaves
rem  the Python runtime it runs on (.venv .python .cache .uv) named in
rem  .localm-uninstall-pending; :finish_pending removes those once it has exited.
rem ===========================================================================
:uninstall
echo.
echo  LocaLM uninstall for this folder:
setlocal DisableDelayedExpansion
echo    "%CD%"
endlocal
echo.
call :find_python
if not defined PYBIN goto uninstall_nopython
set "PFLAG="
if "%PURGE%"=="1" set "PFLAG=--purge-data"
"%PYBIN%" %PYARGS% -m localm.install_manifest uninstall --root . %PFLAG% --defer-runtime --dry-run
set "UNRC=!errorlevel!"
if not "!UNRC!"=="0" if not "!UNRC!"=="2" goto uninstall_stop
if "%UNYES%"=="1" goto uninstall_go
if "%PURGE%"=="1" goto uninstall_confirm
echo.
echo  Your saved data - chats, settings, downloaded models, generated images -
echo  is kept unless you choose to delete it now.
set "DELDATA="
rem SETUP-Q: uninstall-data
set "ASKQ=  Also delete your saved data? [y/N]: " & call :ask DELDATA
if not defined DELDATA set "DELDATA=N"
if /i not "!DELDATA:~0,1!"=="Y" goto uninstall_confirm
set "PFLAG=--purge-data"
echo.
"%PYBIN%" %PYARGS% -m localm.install_manifest uninstall --root . --purge-data --defer-runtime --dry-run
set "UNRC=!errorlevel!"
if not "!UNRC!"=="0" if not "!UNRC!"=="2" goto uninstall_stop
:uninstall_confirm
echo.
set "GOON="
rem SETUP-Q: uninstall-confirm
set "ASKQ=  Uninstall LocaLM now? [y/N]: " & call :ask GOON
if not defined GOON set "GOON=N"
if /i "!GOON:~0,1!"=="Y" goto uninstall_go
echo  Nothing changed.
pause
exit /b 0
:uninstall_go
echo.
"%PYBIN%" %PYARGS% -m localm.install_manifest uninstall --root . %PFLAG% --force --stop-running --defer-runtime
set "UNRC=!errorlevel!"
set "PARTIAL="
if "!UNRC!"=="2" set "PARTIAL=1"
if "!UNRC!"=="0" goto uninstall_finish
if "!UNRC!"=="2" goto uninstall_finish
:uninstall_stop
echo.
echo  [^^!] Uninstall stopped - see the messages above. Close any LocaLM window
echo      and run setup.bat again to retry.
if not "%UNYES%"=="1" pause
exit /b 1
:uninstall_finish
call :finish_pending
echo.
if defined LEFTOVER echo  LocaLM was removed, except for the folders listed above.
if not defined LEFTOVER if defined PARTIAL echo  LocaLM was removed, but some things you asked to delete were not deleted - see REFUSED above.
if not defined LEFTOVER if not defined PARTIAL echo  LocaLM was removed from this folder.
echo  To install it again, run setup.bat. If you kept your saved data inside this
echo  folder (.\home), deleting the folder deletes that data too.
if not "%UNYES%"=="1" pause
if defined LEFTOVER exit /b 1
if defined PARTIAL exit /b 2
exit /b 0

:uninstall_nopython
echo  [^^!] No Python was found to run the uninstaller, so only LocaLM's own
echo      folders here can be removed: .venv .python .cache .uv
echo      Run setup.bat again once Python is back to remove the rest.
if "%UNYES%"=="1" goto uninstall_nopython_go
set "GOON="
rem SETUP-Q: uninstall-no-python
set "ASKQ=  Remove those folders now? [y/N]: " & call :ask GOON
if not defined GOON set "GOON=N"
if /i "!GOON:~0,1!"=="Y" goto uninstall_nopython_go
echo  Nothing changed.
pause
exit /b 0
:uninstall_nopython_go
set "KEEPREC=1"
if not exist ".localm-uninstall-pending" call :write_fixed_pending
call :finish_pending
if not "%UNYES%"=="1" pause
if defined LEFTOVER exit /b 1
exit /b 0

:finish_only
call :finish_pending
if defined LEFTOVER exit /b 1
exit /b 0

rem ===========================================================================
rem  :find_python - a Python that can run install_manifest: the clone's .venv,
rem  then the clone's own .python, then the py launcher. Sets PYBIN (and
rem  PYARGS for the launcher), or leaves PYBIN undefined.
rem ===========================================================================
:find_python
set "PYBIN="
set "PYARGS="
if exist ".venv\Scripts\python.exe" call :try_python ".venv\Scripts\python.exe"
if defined PYBIN goto :eof
for /d %%p in (".python\cpython-3*") do if not defined PYBIN if exist "%%~p\python.exe" call :try_python "%%~p\python.exe"
if defined PYBIN goto :eof
where py >nul 2>nul
if not errorlevel 1 call :try_python py -3
goto :eof

:try_python
"%~1" %2 -c "import sys" >nul 2>nul
if not "%errorlevel%"=="0" goto :eof
set "PYBIN=%~1"
set "PYARGS=%~2"
goto :eof

rem ===========================================================================
rem  :finish_pending - remove each folder named in .localm-uninstall-pending
rem  (only .venv .python .cache .uv are accepted), retrying while a closing
rem  program still holds files. When all are gone, delete the pending file and,
rem  unless KEEPREC is set, the install manifest. Sets LEFTOVER when a folder
rem  could not be removed.
rem ===========================================================================
:finish_pending
set "LEFTOVER="
if not exist ".localm-uninstall-pending" goto :eof
for /f "usebackq delims=" %%d in (".localm-uninstall-pending") do call :remove_deferred "%%d"
if defined LEFTOVER goto :eof
del ".localm-uninstall-pending" >nul 2>nul
if not defined KEEPREC del ".localm-install.json" ".localm-setup-journal" >nul 2>nul
goto :eof

:remove_deferred
set "DNAME=%~1"
if /i not "%DNAME%"==".venv" if /i not "%DNAME%"==".python" if /i not "%DNAME%"==".cache" if /i not "%DNAME%"==".uv" goto :eof
if not exist "%DNAME%\" goto :eof
set "DTRIES=0"
:remove_deferred_retry
attrib -R "%DNAME%\*" /S /D >nul 2>nul
rmdir /s /q "%DNAME%" >nul 2>nul
if not exist "%DNAME%\" (
    echo    Removed .\%DNAME%
    goto :eof
)
set /a DTRIES+=1
if %DTRIES% lss 5 (
    ping -n 2 127.0.0.1 >nul
    goto remove_deferred_retry
)
echo  [^^!] Could not remove .\%DNAME% - close any LocaLM window and delete it by hand.
set "LEFTOVER=1"
goto :eof

:write_fixed_pending
(
    if exist ".venv\.localm-venv" echo .venv
    if not exist ".venv\.localm-venv" if exist ".venv\Scripts\localm.exe" echo .venv
    echo .python
    echo .cache
    echo .uv
) > ".localm-uninstall-pending"
goto :eof

rem ===========================================================================
rem  :provision_failed - a setup-llama run failed. Prints PFDETAIL and the
rem  retry command PFHINT, sets RUNTIME_OK=0 and asks whether to continue the
rem  rest of setup without a runtime. Returns 0 to continue (after offering a
rem  report), 1 when the user stops setup here.
rem ===========================================================================
:provision_failed
set "RUNTIME_OK=0"
echo.
echo  [^^!] !PFDETAIL!
echo      No model can load until this is fixed. Retry any time with:
echo        !PFHINT!
echo.
set "RTCONT="
rem SETUP-Q: runtime-failed
set "ASKQ=  Continue the rest of setup without a working runtime? [Y/n]: " & call :ask RTCONT
if not defined RTCONT set "RTCONT=Y"
if /i "!RTCONT:~0,1!"=="N" goto provision_abort
call :offer_report "localm setup-llama failed" "!PFDETAIL! (continuing setup without a runtime)"
exit /b 0
:provision_abort
call :offer_report "localm setup-llama failed" "!PFDETAIL!"
echo  Aborted - re-run setup.bat when ready.
pause
exit /b 1

rem ===========================================================================
rem  :heartbeat_start SECS "MESSAGE" / :heartbeat_stop - print MESSAGE every
rem  SECS seconds while a following long, quiet step is still running (a uv
rem  download, a venv build, a torch install), so it never looks identical to
rem  a hung terminal. The real command still runs completely unchanged in the
rem  foreground - same errorlevel, same output - because only the heartbeat
rem  itself is backgrounded, as a detached PowerShell loop watching a flag
rem  file (there is no simple, reliable way to background and later reap the
rem  REAL command's own exit code in cmd.exe, so the real command stays
rem  synchronous and only the heartbeat is async).
rem
rem  Each call gets its OWN flag file (an HBSEQ counter suffix), never a
rem  shared/reused path: the venv-creation retry loop can call
rem  :heartbeat_start more than once per run (retry after a certificate
rem  fallback), and a shared path lets a still-sleeping OLD loop see a
rem  just-recreated file disappear again and keep printing after the NEW step
rem  already finished - measured live while building this, it doubles every
rem  heartbeat line after the first retry. The loop also ends when %STMP% is
rem  gone: setup deletes that folder, and the flag in it, as its last step. See
rem  test_the_heartbeat_ends_when_setup_deletes_its_temporary_folder.
rem ===========================================================================
:heartbeat_start
set /a HBSEQ+=1
set "HBFLAG=%STMP%\localm_setup_hb.%HBSEQ%.flag"
if exist "%HBFLAG%" del "%HBFLAG%" >nul 2>nul
start "" /b powershell -NoProfile -Command ^
  "function on { (Test-Path -LiteralPath '%STMP%') -and -not (Test-Path -LiteralPath '%HBFLAG%') }; while (on) { Start-Sleep -Seconds %~1; if (on) { Write-Host '%~2' } }; Remove-Item -LiteralPath '%HBFLAG%' -ErrorAction SilentlyContinue"
goto :eof

:heartbeat_stop
if defined HBFLAG type nul > "%HBFLAG%" 2>nul
goto :eof

:venv_resume
echo.
echo  The previous setup stopped while creating .venv; recreating it.
goto venv_create

:redo_uv
echo.
echo  The previous setup stopped while installing uv here; starting that over.
rmdir /s /q ".uv" >nul 2>nul
goto :eof

rem ===========================================================================
rem  :record_shared_uv - Shared only: records the first uv on PATH as the
rem  install's uv (--uv-exe). Runs with delayed expansion off, so a "!" in the
rem  path is kept.
rem ===========================================================================
:record_shared_uv
if "%CONTAINED%"=="1" goto :eof
setlocal DisableDelayedExpansion
set "UVEXE="
for /f "delims=" %%u in ('where uv 2^>nul') do if not defined UVEXE set "UVEXE=%%u"
if defined UVEXE .venv\Scripts\python -m localm.install_manifest record --root . --uv-exe "%UVEXE%" >nul 2>nul
endlocal
goto :eof

:intend_shortcut
call :jr begin menu-entry
set "SCSTEP=1"
goto :eof

:intend_command
.venv\Scripts\python -m localm.install_manifest journal --root . intend command "!CD!\bin\localm.cmd" >nul 2>nul
call :jr begin global-command
set "GCSTEP=1"
goto :eof

rem ===========================================================================
rem  Setup journal helpers. :jr begin|done STEP or :jr complete|resume appends one
rem  event to .localm-setup-journal. :step_done STEP records the step as finished
rem  and stops the script with exit code 99 when LOCALM_SETUP_ABORT_AFTER names it:
rem  the caller writes  call :step_done X ^|^| exit /b 99  so the stop ends setup,
rem  not just the subroutine. :journal_read reads the journal into JSEEN, JCOMP,
rem  LASTDONE, OPENSTEP (the latest step begun) and OPENSET (every step begun and
rem  not finished, as ;a;b;).
rem ===========================================================================
:jr
if "%JRON%"=="0" goto :eof
if "%~2"=="" (
    >>".localm-setup-journal" echo %~1|| call :jr_failed
) else (
    >>".localm-setup-journal" echo %~1%TAB%%~2|| call :jr_failed
)
goto :eof

:jr_failed
if defined JRWARNED goto :eof
set "JRWARNED=1"
echo  [^^!] Could not write .localm-setup-journal - if this setup is interrupted it cannot say where it stopped.
goto :eof

:step_done
call :jr done %~1
if /i "%LOCALM_SETUP_ABORT_AFTER%"=="%~1" (
    echo  ^(stopping after '%~1': LOCALM_SETUP_ABORT_AFTER is set^)
    exit /b 99
)
exit /b 0

:journal_read
for /f "usebackq tokens=1,* delims=%TAB%" %%A in (".localm-setup-journal") do (
    set "JSEEN=1"
    if /i "%%A"=="begin" (
        set "JCOMP=0"
        set "OPENSTEP=%%B"
        if "!OPENSET:;%%B;=!"=="!OPENSET!" set "OPENSET=!OPENSET!%%B;"
    )
    if /i "%%A"=="done" (
        set "LASTDONE=%%B"
        set "OPENSET=!OPENSET:;%%B;=;!"
        if /i "%%B"=="!OPENSTEP!" set "OPENSTEP="
    )
    if /i "%%A"=="abandon" (
        set "OPENSET=!OPENSET:;%%B;=;!"
        if /i "%%B"=="!OPENSTEP!" set "OPENSTEP="
    )
    if /i "%%A"=="complete" (
        set "JCOMP=1"
        set "OPENSTEP="
        set "OPENSET=;"
    )
)
goto :eof

:resume_notice
echo.
set "OPENTXT="
if defined OPENSTEP set "OPENTXT=, while running '!OPENSTEP!'"
if defined LASTDONE (
    echo  A previous setup in this folder stopped after '!LASTDONE!'!OPENTXT!.
) else (
    echo  A previous setup in this folder stopped before finishing its first step!OPENTXT!.
)
echo  Picking it up: what finished is reused, and the step that was cut short is redone.
call :jr resume
goto :eof

rem ===========================================================================
rem  :flush - drop any TYPE-AHEAD before asking a question.
rem
rem  Setup runs long steps between questions (a uv download, a Python download, a
rem  venv build, a backend provision). Anything typed while one of those runs sits
rem  in the CONSOLE INPUT QUEUE and is delivered to the NEXT prompt - answering a
rem  question the user never saw. One stray Enter silently accepts a default; a
rem  double Enter accepts two questions in a row.
rem
rem  This is SETUP-2 again, and the reason it came back: that fix only swapped one
rem  `choice` for a `set /p` at a single site (see the data-dir prompt), so the
rem  Enter belonged to its own prompt. It never emptied the queue, so anything
rem  typed DURING a long step still leaks into whatever asks next - and the four
rem  remaining `choice` prompts consume a buffered keypress outright. Emptying the
rem  queue is the fix that generalises; the per-site set /p choice is now belt and
rem  braces rather than the mechanism.
rem
rem  FlushInputBuffer() empties the queue of the console this process is attached
rem  to, which the powershell child shares. Best-effort by design: if it cannot run
rem  (no console - piped/CI), the prompt still works exactly as before, so this can
rem  never block an install. Errors are swallowed for that reason only.
rem ===========================================================================
:flush
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $Host.UI.RawUI.FlushInputBuffer() } catch { }" >nul 2>nul
goto :eof

rem ===========================================================================
rem  :ask VAR - show the text in ASKQ and read one line into VAR (VAR is left
rem  undefined when the answer is empty). The console's type-ahead is emptied
rem  first. PowerShell's Read-Host reads the line: it ends on Ctrl+C, and then
rem  :ask_stopped ends setup (cmd may first ask "Terminate batch job (Y/N)?",
rem  where Y ends setup at once). The answer comes back through
rem  .localm-setup-tmp\answer.txt in UTF-8, read with code page 65001 and the
rem  console's code page restored after. When input is not a console, or
rem  PowerShell is not on PATH, cannot run or cannot write the answer, the line
rem  is read with set /p instead; a missing PowerShell is noted once per run. See test_ctrl_c_at_a_question_stops_setup.
rem ===========================================================================
:ask
set "%~1="
set "ASKMADE="
if not exist ".localm-setup-tmp\" (
    mkdir ".localm-setup-tmp" >nul 2>nul
    set "ASKMADE=1"
)
set "ASKF=.localm-setup-tmp\answer.txt"
del "%ASKF%" "%ASKF%.wait" "%ASKF%.cp" >nul 2>nul
where /q powershell >nul 2>nul || goto :ask_no_powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "if ([Console]::IsInputRedirected) { exit 3 }; try { $Host.UI.RawUI.FlushInputBuffer() } catch { }; $w = $env:ASKF + '.wait'; try { [IO.File]::WriteAllText($env:ASKF + '.cp', [string][Console]::OutputEncoding.CodePage); [IO.File]::WriteAllText($w, '') } catch { exit 4 }; Write-Host -NoNewline $env:ASKQ; try { $a = Read-Host } catch { Remove-Item -LiteralPath $w -ErrorAction SilentlyContinue; exit 4 }; try { [IO.File]::WriteAllText($env:ASKF, $a, (New-Object Text.UTF8Encoding $false)) } catch { Remove-Item -LiteralPath $w -ErrorAction SilentlyContinue; exit 4 }; Remove-Item -LiteralPath $w; exit 0"
if exist "%ASKF%" goto :ask_read
if exist "%ASKF%.wait" goto :ask_stopped
goto :ask_plain
:ask_no_powershell
if defined ASKNOPS goto :ask_plain
set "ASKNOPS=1"
echo  Note: Windows PowerShell was not found, so Ctrl+C at a question may not stop setup.
:ask_plain
call :ask_cleanup
setlocal EnableDelayedExpansion
<nul set /p "=!ASKQ!"
endlocal
call :flush
set /p "%~1="
goto :eof
:ask_read
set "ASKCP="
if exist "%ASKF%.cp" set /p "ASKCP=" <"%ASKF%.cp"
if defined ASKCP chcp 65001 >nul
set /p "%~1=" <"%ASKF%"
if defined ASKCP chcp %ASKCP% >nul
call :ask_cleanup
goto :eof
:ask_cleanup
del "%ASKF%" "%ASKF%.wait" "%ASKF%.cp" >nul 2>nul
if defined ASKMADE rd ".localm-setup-tmp" >nul 2>nul
goto :eof
rem  :ask_stopped ends every batch level at once: the empty () in :ask_halt is
rem  a syntax error, which stops batch processing however deep the CALLs are.
:ask_stopped
call :ask_cleanup
echo.
echo  Setup stopped: Ctrl+C was pressed at a question. Nothing more was changed.
echo  Run setup.bat again when you are ready.
pause
call :ask_halt 2>nul
:ask_halt
()

rem ===========================================================================
rem  :uv_step - runs `%UVRUN% %UVARGS%`; exit 0 when it worked, 1 when not.
rem  UVNAME names the step. UVHOW is "offer" when setup offers the report next,
rem  else "no-offer". After a failure scripts\setup_failure.py names the cause; the
rem  step is tried again when it says so or when the person answers yes.
rem ===========================================================================
:uv_step
set "UVFLAGS="
if "%UVHOW%"=="no-offer" set "UVFLAGS=--no-offer"
if not defined UVRUN set "UVRUN=uv"
set "UVAGAIN="
set "UVASKED=0"
:uv_step_try
.venv\Scripts\python -I -S scripts\setup_failure.py probe >nul 2>nul
if not "!errorlevel!"=="0" goto uv_step_plain
.venv\Scripts\python -I -S scripts\setup_failure.py run --log "%FAILLOG%" --step "%UVNAME%" %UVAGAIN% %UVFLAGS% -- %UVRUN% %UVARGS%
set "UVRC=!errorlevel!"
goto uv_step_after
:uv_step_plain
%UVRUN% %UVARGS%
set "UVRC=!errorlevel!"
if "!UVRC!"=="0" exit /b 0
>"%STMP%\uv-step-note.txt" echo This step's output could not be recorded.
call :record_file "%UVNAME%" "%STMP%\uv-step-note.txt"
del "%STMP%\uv-step-note.txt" >nul 2>nul
echo   This step's output could not be recorded.
set "UVRC=12"
:uv_step_after
if "!UVRC!"=="0" exit /b 0
set "STEPFAILED=1"
if "!UVRC!"=="13" goto uv_step_gave_up
if "!UVRC!"=="10" set "UVAGAIN=--again" & goto uv_step_try
if "!UVRC!"=="14" set "UV_SYSTEM_CERTS=false" & set "UVAGAIN=--again" & goto uv_step_try
rem  Input that has ended reads as Enter: stop asking after 10 answers.
set /a UVASKED+=1
if !UVASKED! GTR 10 goto uv_step_gave_up
set "RETRYPICK="
if "!UVRC!"=="11" goto uv_step_ask_yes
rem SETUP-Q: step-retry-unsure
set "ASKQ=  Try again? [y/N]: " & call :ask RETRYPICK
if not defined RETRYPICK set "RETRYPICK=N"
goto uv_step_answer
:uv_step_ask_yes
rem SETUP-Q: step-retry
set "ASKQ=  Try again? [Y/n]: " & call :ask RETRYPICK
if not defined RETRYPICK set "RETRYPICK=Y"
:uv_step_answer
if /i "!RETRYPICK:~0,1!"=="Y" goto uv_step_try
:uv_step_gave_up
rem  The names of the given-up steps, for the closing lines.
set "UVSHORT=!UVNAME:Installing =!"
if defined GAVEUP (set "GAVEUP=!GAVEUP!, !UVSHORT!") else set "GAVEUP=!UVSHORT!"
exit /b 1

rem  :record_file "step" "file" - keeps text this script captured, for the report.
:record_file
rem  One line at a time: a date format with parentheses would end a ( ) block.
2>nul >>"%FAILLOG%" echo === setup step: %~1
2>nul >>"%FAILLOG%" echo when: %DATE% %TIME%
2>nul >>"%FAILLOG%" echo.
2>nul >>"%FAILLOG%" type "%~2"
2>nul >>"%FAILLOG%" echo.
goto :eof

rem ===========================================================================
rem  :offer_report "summary" "detail" - offer to file a bug report for a setup
rem  failure via the standalone reporter (report-issue.bat), which works even
rem  though setup did not finish (it needs no working install). Returns so the
rem  CALLER still exits non-zero with its original error; reporting never masks the
rem  failure. No-op if the reporter is missing.
rem ===========================================================================
:offer_report
if not exist "%~dp0report-issue.bat" goto :eof
echo.
set "DOREP="
rem SETUP-Q: report-problem
set "ASKQ=  Report this problem to the maintainer (no GitHub account needed)? [Y/n]: " & call :ask DOREP
if not defined DOREP set "DOREP=Y"
if /i "!DOREP:~0,1!"=="N" goto :eof
call "%~dp0report-issue.bat" --summary "%~1" --detail "%~2"
goto :eof

rem ===========================================================================
rem  :do_custom_home - prompt for a custom data directory and confirm it.
rem  goto/label flow (NO parenthesised blocks) so it is robust under cmd.exe, and
rem  every prompt is set /p: a habitual confirming Enter is consumed by the prompt
rem  it belongs to instead of leaking into the next one (the SETUP-2 bug, where
rem  `choice` auto-advanced and the stray Enter became an empty path).
rem  install_manifest prepare-data creates the folder, writes localm-home.cfg
rem  (UTF-8) and records the folder for uninstall, noting what was already in
rem  it; a path it refuses (relative, a file) is asked again. Blank = .\home.
rem ===========================================================================
:do_custom_home
set "CUSTOMHOME="
rem SETUP-Q: data-folder
set "ASKQ=  Enter the data directory path, or leave blank for the portable .\home: " & call :ask CUSTOMHOME
if not defined CUSTOMHOME goto custom_home_blank
set "OKHOME="
rem SETUP-Q: custom-path-confirm
set "ASKQ=  Use '!CUSTOMHOME!'? [Y/n]: " & call :ask OKHOME
if not defined OKHOME set "OKHOME=Y"
if /i "!OKHOME:~0,1!"=="N" goto do_custom_home
.venv\Scripts\python -m localm.install_manifest prepare-data --root . --data-dir "!CUSTOMHOME!"
if not "!errorlevel!"=="0" goto do_custom_home
echo  ^(recorded in localm-home.cfg^)
exit /b 0
:custom_home_blank
echo  [^^!] No path given - using the portable .\home instead.
goto portable_home

rem ===========================================================================
rem  :portable_home - keep the data in .\home. install_manifest prepare-data
rem  creates it, removes localm-home.cfg and records the folder for uninstall;
rem  if that cannot run, the folder is created here and uninstall still finds
rem  .\home by its fixed name.
rem ===========================================================================
:portable_home
.venv\Scripts\python -m localm.install_manifest prepare-data --root . --portable
if "!errorlevel!"=="0" exit /b 0
if exist "localm-home.cfg" del "localm-home.cfg"
if not exist "home" mkdir "home"
echo  [^^!] Could not record the data folder; created .\home anyway.
exit /b 0

rem ===========================================================================
rem  :uv_manual_hint - the manual uv-install command; used from two call sites
rem  above (declined the auto-install, and the auto-install still failed).
rem ===========================================================================
:uv_manual_hint
echo    winget install astral-sh.uv
echo    or download uv from https://github.com/astral-sh/uv/releases
goto :eof

rem ===========================================================================
rem  :find_venv_lockers - after a failed venv create/clear, look for processes
rem  running from THIS folder's .venv. Matched by executable PATH, never by
rem  process name alone, so a same-named process belonging to a DIFFERENT
rem  localm clone on this machine is never listed or touched. Sets LOCKERS to
rem  a non-empty sentinel and writes "PID|Name" lines to
rem  %STMP%\localm_lockers.txt when it finds any. Best-effort: any
rem  PowerShell/WMI failure leaves LOCKERS empty and the file absent/empty.
rem ===========================================================================
:find_venv_lockers
set "LOCKERS="
if exist "%STMP%\localm_lockers.txt" del "%STMP%\localm_lockers.txt"
powershell -NoProfile -Command ^
    "$root = ($env:LOCALM_SETUP_ROOT + '\.venv\').ToLowerInvariant();" ^
    "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.ToLowerInvariant().StartsWith($root) } | ForEach-Object { '{0}|{1}' -f $_.ProcessId, $_.Name }" ^
    >"%STMP%\localm_lockers.txt" 2>nul
for %%s in ("%STMP%\localm_lockers.txt") do if %%~zs GTR 0 set "LOCKERS=1"
if not defined LOCKERS del "%STMP%\localm_lockers.txt" >nul 2>nul
exit /b 0

rem ===========================================================================
rem  :find_running - every program whose executable lies inside THIS folder
rem  (full path match, so a program of another LocaLM folder is never listed or
rem  touched), except setup's own process and its parents. Sets RUNPIDS to the
rem  PIDs, space separated; with the argument "show" it prints one line per
rem  program instead. Needs no Python. Best-effort: when the process list cannot
rem  be read, RUNPIDS stays empty.
rem ===========================================================================
:find_running
set "RUNPIDS="
for /f "usebackq tokens=1,* delims= " %%a in (`powershell -NoProfile -Command ^
    "$root = ($env:LOCALM_SETUP_ROOT + '\').ToLowerInvariant(); $own = @(); $p = $PID; while ($p -and $own.Count -lt 16) { $own += $p; $p = (Get-CimInstance Win32_Process -Filter ('ProcessId=' + $p)).ParentProcessId }; foreach ($q in Get-CimInstance Win32_Process) { if ($q.ExecutablePath -and $q.ExecutablePath.ToLowerInvariant().StartsWith($root) -and ($own -notcontains $q.ProcessId)) { '{0} {1}' -f $q.ProcessId, $q.ExecutablePath } }" 2^>nul`) do (
    set "RUNPIDS=!RUNPIDS! %%a"
    if /i "%~1"=="show" echo    - %%b ^(PID %%a^)
)
exit /b 0

rem ===========================================================================
rem  :onedrive_root - sets ONEDRIVE_ROOT when the current folder is inside a
rem  known OneDrive-synced location (the OneDrive / OneDriveConsumer /
rem  OneDriveCommercial environment variable Windows itself sets up), which
rem  can transiently lock a file it is syncing. Left undefined when none of
rem  those variables is set, the folder is not under any of them, or the
rem  PowerShell probe itself fails.
rem ===========================================================================
:onedrive_root
set "ONEDRIVE_ROOT="
for /f "usebackq delims=" %%r in (`powershell -NoProfile -Command ^
    "$cwd = ($env:LOCALM_SETUP_ROOT + '\').ToLowerInvariant();" ^
    "foreach ($n in 'OneDrive','OneDriveConsumer','OneDriveCommercial') { $v = [Environment]::GetEnvironmentVariable($n); if ($v) { $p = ($v.TrimEnd('\') + '\').ToLowerInvariant(); if ($cwd.StartsWith($p)) { Write-Output $v; break } } }"`) do (
    set "ONEDRIVE_ROOT=%%r"
)
exit /b 0

rem ===========================================================================
rem  :show_help / :bad_option - the answers to the command line. Neither returns.
rem ===========================================================================
:show_help
echo Usage: setup.bat [options]
echo Without options it installs LocaLM into this folder and asks as it goes.
echo   uninstall           remove LocaLM from this folder (also: --uninstall, --rollback)
echo   --purge-data        with uninstall: also delete the saved data
echo   --yes, -y           with uninstall: do not ask
echo   finish-uninstall    remove the folders an uninstall left for later (also: --finish-uninstall)
echo   --help, -h, /?      show this list
exit /b 0
:bad_option
setlocal EnableDelayedExpansion
echo setup.bat does not know the option "!BADOPT!", so it changed nothing; "setup.bat --help" lists the options.
endlocal
exit /b 1
