from kvpress.mini_swe_agent_model import KVPressLocalModel
m = KVPressLocalModel(model_name="unsloth/Llama-3.1-8B-Instruct", press_name="snapkv",
                      compression_ratio=0.0, max_new_tokens=128, device="cuda")
r = m.query([{"role": "user", "content":
    "Reply with exactly this shell command in a code block: sed -i 's/foo/bar/' file.py"}])
print(repr(r))