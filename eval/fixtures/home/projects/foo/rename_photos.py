"""Rename photos to the date and time of their last change."""
import sys
import time
from pathlib import Path

for photo in sorted(Path(sys.argv[1]).glob("*.jpg")):
    changed = time.localtime(photo.stat().st_mtime)
    target = photo.with_name(time.strftime("%Y-%m-%d_%H%M.jpg", changed))
    if not target.exists():
        photo.rename(target)
