"""
Manual smoke check for `KVPressLocalModel`: load Llama-3.1-8B under SnapKV (ratio 0) and print one reply.

Not a pytest test -- it needs a GPU and the 8B weights, so the name keeps pytest from collecting it.
Run it by hand from the repo root:

    python tests/check_local_model.py
"""

import sys
from pathlib import Path

# Run as a script, so conftest.py's path setup does not apply: put src/ on the path ourselves.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_swe_agent_model import KVPressLocalModel  # noqa: E402

if __name__ == "__main__":
    m = KVPressLocalModel(model_name="unsloth/Llama-3.1-8B-Instruct", press_name="snapkv",
                          compression_ratio=0.0, max_new_tokens=128, device="cuda")
    r = m.query([{"role": "user", "content":
        "Reply with exactly this shell command in a code block: sed -i 's/foo/bar/' file.py"}])
    print(repr(r))
