# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

from pathlib import Path
from runpy import run_path

ROOT = Path(SPECPATH).resolve().parent
datas = [(str(ROOT / 'dist'), 'dist')]
# Local interpreter caches are not runtime inputs for the frozen worker.
datas += [(str(file), file.parent.relative_to(ROOT).as_posix())
          for file in sorted((ROOT / 'tools/re_convert').rglob('*'))
          if file.is_file() and '__pycache__' not in file.parts
          and file.suffix.lower() not in {'.pyc', '.pyo'}]
datas += [(str(ROOT / name), 'MH-studio') for name in ('package.json', 'LICENSE')]
worker_files = run_path(str(ROOT / 'tools/studio_legacy_worker.py'))['FROZEN_TOOL_FILES']
datas += [(str(ROOT / 'tools/re_rise' / file), 'tools/re_rise') for file in worker_files]
binaries = []
hiddenimports = ['pakx', 'pak_service', 'mhw_chunk', 'wilds_layout', 'noesis_mot', 'wwise_bank', 'PIL', 'numpy']
tmp_ret = collect_all('PIL')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('numpy')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    [str(ROOT / 'tools/motion_studio.py')],
    pathex=[str(ROOT / 'tools/re_rise'), str(ROOT / 'tools/re_convert')],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='MH-studio',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
