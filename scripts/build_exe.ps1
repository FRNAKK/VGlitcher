# Builds two single-file Windows executables into dist\:
#   vglitcher-cli.exe   command line (effects, render, analyze, listen)
#   VGlitcher.exe   desktop interface (no console window)
# Run from the repository root after creating the venv (.venv).
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -q -e ".[live,gui]" pyinstaller
& $py -m PyInstaller --noconfirm --clean --onefile --name vglitcher-cli `
    --collect-all imageio_ffmpeg --collect-all sounddevice --collect-submodules vglitcher `
    packaging\entry.py
& $py -m PyInstaller --noconfirm --clean --onefile --windowed --name VGlitcher `
    --collect-all imageio_ffmpeg --collect-submodules vglitcher `
    packaging\gui_entry.py
Get-ChildItem dist\*.exe | ForEach-Object { Write-Host "built: $($_.FullName)" }
