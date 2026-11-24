# Actions are labelled with a bash-agent vocabulary, not SWE-agent's tool names

Both labellers (rule-based and LLM-based) label a turn with one label from a fixed action vocabulary built for bash agents: `list_dir`, `find_file`, `search_dir`, `search_file`, `view_file`, `edit_file`, `write_file`, `run_tests`, `run_python`, `run_script`, `install`, `git`, `file_ops`, `inspect_env`, `submit`, `other`. We considered SWE-agent's tool names (`open`, `goto`, `scroll_up`/`scroll_down`, `create`, `edit`, `python` vs `python3`, …), which papers on SWE-agent trajectories report, but a probe of 2,384 mini-swe-agent commands showed they do not fit bash: `create` vs `edit` needs knowing whether the file existed, `goto`/`scroll` need a viewer state bash does not have (and only 13 commands were line-range views), `python` vs `python3` records spelling rather than intent, and about a quarter of turns (`git`, `pip`, `ls`) had no SWE-agent label at all.

## Consequences

- A turn that does several things (27% of turns) gets the highest-priority action, in vocabulary order: changing outranks running, running outranks looking. The rule-based labeller applies this order to the labels of the turn's simple commands; the LLM-based labeller is given the same order as a tie-break.
- The LLM-based labeller may add a category only for an important, recurring kind of action that no label fits; minor or finer-grained actions go to `other`. Added categories rank just above `other`, are recorded for review, can be aliased into a vocabulary label, and count as `other` when the labellers are compared.
- Results are not directly comparable label-for-label with SWE-agent trajectory studies; comparisons go through the B.3 pattern categories (Localization, Editing, Reproduction, Submission) instead.
