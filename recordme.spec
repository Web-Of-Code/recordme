# PyInstaller spec. Build: .venv/Scripts/python -m PyInstaller recordme.spec --noconfirm
# Bundles only the app and its libraries. No VS3 / .fst content, spike output or presets.
# installer/build.ps1 checks the bundle for licensed content before running Inno Setup.
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

datas, binaries, hiddenimports = [], [], []

for pkg in ("sounddevice", "soundfile"):
    datas += collect_data_files(pkg)          # _sounddevice_data (PortAudio), _soundfile_data (libsndfile)
    binaries += collect_dynamic_libs(pkg)
for pkg in ("pedalboard", "scipy.signal"):
    datas += collect_data_files(pkg)
    hiddenimports += collect_submodules(pkg)
binaries += collect_dynamic_libs("pedalboard")

a = Analysis(
    ["run_gui.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas + [("assets/RecordME.png", "assets")],
    hiddenimports=hiddenimports + collect_submodules("recordme"),
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "PySide6.QtWebEngineCore",
              "PySide6.QtQml", "PySide6.QtQuick", "PySide6.Qt3DCore",
              # librosa and its stack are no longer used (Phase G); keep them out even if
              # installed in the venv. Whisper is optional and never bundled.
              "librosa", "numba", "llvmlite", "soxr", "lazy_loader", "audioread",
              "resampy", "sklearn", "joblib", "pooch", "PIL",
              "faster_whisper", "whisper", "torch", "ctranslate2"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="RecordME", console=False,
          icon="assets/RecordME.ico")
coll = COLLECT(exe, a.binaries, a.datas, name="RecordME")
