"""Test tahminleri yazıldığında ilgili dosyaların özetlerini kaydeder ve sonradan doğrular."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

LOCK = Path("lock.json")
LOCKED_FILES = ("config.json", "split.csv", "best_model.pth", "cells.csv", "frames.csv", "selection.csv",
                "predictions.csv", "visual_guess.csv", "dataset.py", "classical.py", "unet.py", "objects.py",
                "postprocess_search.py", "seg_metrics.py", "segmentation.py", "features.py", "selection.py",
                "classify.py", "controls.py", "outputs/objects_A.npz", "outputs/objects_B.npz")


def digest(path: str) -> str:
    if path.endswith(".npz"):  # ZIP başlığı değişebilir. Yalnız dizi adları ve içerikleri özetlenir.
        total = hashlib.sha256()
        with np.load(path) as arrays:
            for name in sorted(arrays.files):
                array = arrays[name]
                total.update(f"{name} {array.dtype} {array.shape}".encode() + array.tobytes())
        return total.hexdigest()
    contents = Path(path).read_bytes()
    if not path.endswith(".pth"):
        contents = contents.replace(b"\r\n", b"\n")
    return hashlib.sha256(contents).hexdigest()


def changed_files() -> list[str]:
    """Kilitten sonra özeti değişen dosyalar."""
    recorded = json.loads(LOCK.read_text(encoding="utf-8"))
    return [name for name in LOCKED_FILES if recorded.get(name) != digest(name)]


def write_lock() -> str:
    """İlk çalıştırmada kilidi yazar. Kilit varsa üzerine yazmaz, yeniden üretilen dosyaları karşılaştırır."""
    if LOCK.exists():
        changed = changed_files()
        return "Yeniden üretilen dosyalar kilitle aynı." if not changed else f"Kilitten farklı: {', '.join(changed)}"
    LOCK.write_text(json.dumps({name: digest(name) for name in LOCKED_FILES}, indent=2) + "\n",
                    encoding="utf-8", newline="\n")
    return f"{len(LOCKED_FILES)} dosyanın özeti {LOCK} dosyasına yazıldı."


def verify_lock() -> str:
    """Dosyaları kilitle, kilidi de git kaydıyla karşılaştırır. Kilidin commit kimliğini döndürür."""
    changed = changed_files()
    if changed:
        raise ValueError(f"Test tahminleri kilitlendikten sonra değişen dosyalar: {', '.join(changed)}")
    git = lambda *args: subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    commit = git("log", "-1", "--format=%h", "--", str(LOCK))
    for name in (str(LOCK), "predictions.csv", "config.json"):
        if not commit or git("ls-tree", "--object-only", commit, "--", name) != git("hash-object", name):
            raise ValueError(f"{name} kilit commit'inde aynı içerikle yok. Test ölçütlerinden önce commit'le.")
    return commit
