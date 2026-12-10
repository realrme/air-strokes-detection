"""Count Make Me a Hanzi characters usable as Traditional Chinese, using OpenCC character mappings.

A character is counted as usable in Traditional text if OpenCC s2t leaves it unchanged
(shared or Traditional-only); 'Traditional-only' if OpenCC t2s changes it.
This is an approximation from OpenCC's tables, not an official list.
"""
import json
import sys
from pathlib import Path

from opencc import OpenCC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from airstroke.hanzi import all_characters  # noqa: E402

s2t, t2s = OpenCC("s2t"), OpenCC("t2s")
cs = [c for c in all_characters() if 0x4E00 <= ord(c) <= 0x9FFF]
usable = [c for c in cs if s2t.convert(c) == c]
trad_only = [c for c in usable if t2s.convert(c) != c]
res = {"mmah_total_entries": len(all_characters()), "cjk_unified_basic": len(cs),
       "usable_in_traditional": len(usable), "traditional_only": len(trad_only),
       "simplified_only": len(cs) - len(usable), "method": __doc__.strip().splitlines()[0]}
json.dump(res, open(ROOT / "results/makemeahanzi_traditional_count.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
