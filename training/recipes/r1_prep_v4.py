"""paper_v4: keep paper_v3's val frames out of training (fair comparison), oversample real full-tray frames 8x."""
import shutil
from pathlib import Path
D = Path("data/datasets")
v3val = {p.name for p in (D / "paper_v3/images/val").iterdir()}
tr = D / "paper_v4/images/train"; lt = D / "paper_v4/labels/train"
removed = 0
for p in list(tr.iterdir()):
    if p.name in v3val:
        p.unlink(); (lt / (p.stem + ".txt")).unlink(missing_ok=True); removed += 1
n = 0
for p in list(tr.glob("*_mixed_*.jpg")):
    for r in range(1, 8):
        shutil.copyfile(p, tr / f"{p.stem}_rep{r}.jpg"); shutil.copyfile(lt / f"{p.stem}.txt", lt / f"{p.stem}_rep{r}.txt")
    n += 1
print(f"removed {removed} paper_v3-val frames from train; oversampled {n} mixed frames; train images: {len(list(tr.iterdir()))}")
