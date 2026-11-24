# The LLM-based labeller runs an open model in-process

The LLM-based labeller classifies trajectory commands with `Qwen/Qwen2.5-7B-Instruct`, loaded in-process with transformers, rather than through `litellm` to a hosted API model as the earlier `action_classifier` did. We chose an open model so the labels are reproducible and free per call; we chose in-process over a vLLM server so analysis needs no second job to start and stop; and we chose Qwen over the agent's own model (Llama-3.1-8B-Instruct) so the model under study does not label its own actions.

## Consequences

- Labels are cached per model (`cache_<model>.json`); the taxonomy file is shared. The model is loaded only when some command is uncached, so re-running on labelled slices needs no GPU.
- Classification is one command at a time with greedy decoding: slower than a concurrent API, acceptable for a few thousand unique commands.
- A labelling model swap means a new cache and re-labelling every slice; old figures are not comparable label-for-label.
