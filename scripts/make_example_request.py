"""Write api/example_request.json from one real 2015 test application."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from explain import Explainer  # noqa: E402

ex = Explainer.load(ROOT / "models")
test = pd.read_pickle(ROOT / "data/processed/test.pkl")
row = test.sample(1, random_state=7).iloc[0]
payload = {}
for c in ex.features:
    v = row[c]
    if pd.isna(v):
        payload[c] = None
    elif c in ex.numeric:
        payload[c] = float(v)
    else:
        payload[c] = str(v)
out = ROOT / "api/example_request.json"
out.write_text(json.dumps(payload, indent=2))
print(f"Wrote {out} (actual outcome: {'defaulted' if row['default'] else 'repaid'})")
