"""Load the MakeHuman asset packs into MPFB.

    blender -b -P scripts/synthetic/install_assets.py -- PACK.zip [PACK.zip ...]
"""
import sys
from pathlib import Path

import addon_utils
import bpy

# In-memory only: the preferences file is not saved.
addon_utils.enable("bl_ext.blender_org.mpfb", default_set=True)

for pack in sys.argv[sys.argv.index("--") + 1:]:
    print(pack, bpy.ops.mpfb.load_pack(filepath=str(Path(pack).resolve())))
