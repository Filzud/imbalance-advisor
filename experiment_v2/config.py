"""Настройки основного проекта с путями внутри experiment_v2/."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.append(str(_root))
exec(compile((_root / "config.py").read_text(encoding="utf-8"), str(_root / "config.py"), "exec"), globals())
