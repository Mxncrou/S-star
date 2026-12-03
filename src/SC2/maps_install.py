import shutil
from pathlib import Path

from sc2.paths import Paths

src = Path(__file__).parent / "maps"
dst = Paths.MAPS / "SINT"
dst.mkdir(parents=True, exist_ok=True)

for m in src.glob("*.SC2Map"):
    shutil.copy2(m, dst / m.name)
    print(m.name, "->", dst)