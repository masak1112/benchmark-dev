"""Blocking test of family A (v6): every PNG in slides_v6/blocking_test_A/figs vs the same-named v5 PNG: max pixel difference (0 = identical)."""
import os
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

V15 = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/v1.5')
B = V15 / 'slides_v6/blocking_test_A/figs'
res = {}
for p in sorted(B.glob('*.png')):
    q = V15 / 'slides_v5' / p.name
    if not q.exists():
        res[p.name] = 'no v5 file'
        continue
    a, b = np.asarray(Image.open(p).convert('RGBA'), int), np.asarray(Image.open(q).convert('RGBA'), int)
    res[p.name] = 'size differs' if a.shape != b.shape else int(np.abs(a - b).max())
out = V15 / 'slides_v6/blocking_test_A/check_report.json'
out.write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, v)
print('ALL IDENTICAL' if all(v == 0 for v in res.values()) else 'DIFFERENCES')
sys.exit(0 if all(v == 0 for v in res.values()) else 1)
