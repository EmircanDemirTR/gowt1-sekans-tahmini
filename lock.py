"""Test tahminleri yazıldığında ilgili dosyaların özetlerini kaydeder ve sonradan doğrular."""

import hashlib
import json
from pathlib import Path

LOCK = Path("lock.json")
LOCKED_FILES = ("config.json", "split.csv", "best_model.pth", "cells.csv", "frames.csv", "selection.csv",
                "predictions.csv", "dataset.py", "classical.py", "unet.py", "objects.py", "features.py",
                "selection.py", "classify.py")


def digest(path: str) -> str:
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


def verify_lock() -> None:
    changed = changed_files()
    if changed:
        raise ValueError(f"Test tahminleri kilitlendikten sonra değişen dosyalar: {', '.join(changed)}")
