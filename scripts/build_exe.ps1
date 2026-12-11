# Builds dist/vglitcher.exe (single file, ffmpeg included). Run from the repository root
# with the project venv created (.venv) and the dev extras installed.
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -q -e ".[live]" pyinstaller
& $py -m PyInstaller --noconfirm --clean --onefile --name vglitcher `
    --collect-all imageio_ffmpeg --collect-all sounddevice `
    --collect-submodules vglitcher `
    packaging\entry.py
Write-Host "built: $(Resolve-Path dist\vglitcher.exe)"
