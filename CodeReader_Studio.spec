# Build a portable folder: starts without unpacking SciPy on every launch.
from pathlib import Path
root=Path(SPECPATH)
a=Analysis([str(root/'read_code_gui.py')],pathex=[str(root)],
           binaries=[],datas=[(str(root/'read_code_final.py'),'.')],
           hiddenimports=['config','scipy.ndimage','scipy.optimize','scipy.linalg','scipy.signal'],
           hookspath=[],hooksconfig={},runtime_hooks=[],
           excludes=['matplotlib','pptx','reportlab','pandas','IPython','pytest','PyQt5','PyQt6','PySide6','pylibdmtx'],
           noarchive=False)
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,[],exclude_binaries=True,name='CodeReader_Studio',debug=False,
        bootloader_ignore_signals=False,strip=False,upx=False,console=False,
        disable_windowed_traceback=False)
coll=COLLECT(exe,a.binaries,a.datas,strip=False,upx=False,name='CodeReader_Studio')
