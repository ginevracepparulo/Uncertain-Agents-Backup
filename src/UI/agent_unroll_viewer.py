# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Render an `agent_unroll.py` run as one self-contained HTML page: `trajectories.html` in the
run's output directory.

The page is an overview grid (rows = branch turns, columns = the recorded run and each ratio;
a cell is the rollout's pass/fail chip with its action-F1 and a mark if the branch turn was
rejected) next to a transcript panel for whichever trajectory is selected. A transcript is
rendered turn by turn -- reasoning, the command that ran, the observation -- with the replayed
prefix collapsed, the compressed branch turn highlighted with its cache size before and after
eviction, and rejected turns shown as what they are (the harness's error reply, with the
model's discarded text one click away) rather than as assistant turns.

    python src/UI/agent_unroll_viewer.py -o results/entropy_analysis/llama31_8b/agent/lite_2798786/shard_0/astropy__astropy-12907/snapkv/sampled_prefill
    python src/UI/agent_unroll_viewer.py -o results/agent_unroll/llama32_1b/prime_task_snapkv

Reads `config.json`, `unroll.csv`, `gold/result.json`, every `branches/*/agent.traj.json` and
`model_log.jsonl`, and the recording named in `config.json`. No model, no GPU.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import typer

# Run as a script: src/ (this repo's modules) goes first on the path, kvpress's evaluation/
# (evaluate_registry, benchmarks/) last, so its evaluate.py cannot shadow HF `evaluate`.
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.append(str(SRC_DIR.parent / "third_party" / "kvpress" / "evaluation"))
from dataset.create_agentic_tasks import load_agent_branches  # noqa: E402


def turns_from_messages(messages: list[dict]) -> tuple[list[dict], str]:
    """Group a transcript into model calls. An assistant message opens a turn and the
    observation that follows attaches to it; a FormatError reply is a turn of its own (one
    model call, nothing executed); the exit message ends the run."""
    turns, exit_status = [], ""
    for m in messages[2:]:  # system + task
        extra = m.get("extra", {})
        if m["role"] == "assistant":
            turns.append({
                "kind": "assistant", "text": m["content"],
                "action": " && ".join(a["command"] for a in extra.get("actions", [])), "observation": None,
            })
        elif m["role"] == "user" and extra.get("interrupt_type") == "FormatError":
            turns.append({
                "kind": "rejected", "text": extra.get("model_response", ""), "action": "",
                "n_actions": extra.get("n_actions"), "error": m["content"], "observation": None,
            })
        elif m["role"] == "user" and "raw_output" in extra:
            turns[-1]["observation"] = {"returncode": extra.get("returncode"), "output": extra["raw_output"]}
        elif m["role"] == "exit":
            exit_status = extra.get("exit_status", m["content"])
    return turns, exit_status


def gold_trajectory(trajectory_path: Path, branches: list[dict]) -> dict:
    """The recorded run: its own `.traj.json` when it sits next to the log (it carries the
    last observation and the exit), else rebuilt from the last turn's prefix + completion."""
    sibling = trajectory_path.with_name("agent.traj.json")
    if sibling.exists():
        turns, exit_status = turns_from_messages(json.loads(sibling.read_text())["messages"])
    else:
        last = branches[-1]
        turns, exit_status = turns_from_messages(
            last["messages"] + [{"role": "assistant", "content": last["completion"], "extra": {"actions": []}}]
        )
    return {"turns": turns, "exit_status": exit_status}


def branch_trajectory(branch_dir: Path, prefix_turns: int) -> dict:
    traj = json.loads((branch_dir / "agent.traj.json").read_text())
    calls = [json.loads(l) for l in (branch_dir / "model_log.jsonl").read_text().splitlines() if l.strip()]
    turns, exit_status = turns_from_messages(traj["messages"])
    for turn, call in zip(turns[prefix_turns:], calls):
        turn.update(ratio=call["compression_ratio"], prompt_length=call["prompt_length"],
                    cache_seq_length=call["cache_seq_length"], finish_reason=call["finish_reason"])
    retention = branch_dir / "retention.json"  # written by agent_unroll_retention.py, optional
    return {"turns": turns, "exit_status": exit_status, "prefix_turns": prefix_turns,
            "retention": json.loads(retention.read_text()) if retention.exists() else None}


def build_data(out_dir: Path) -> dict:
    config = json.loads((out_dir / "config.json").read_text())["args"]
    # Text columns are read as plain strings (an empty action is "", never NaN): `json.dumps`
    # would otherwise emit a bare NaN, which is not JSON and kills the page at parse time.
    unroll = pd.read_csv(out_dir / "unroll.csv", dtype={"task_id": str, "gold_action": str, "branch_action": str,
                                                        "exit_status": str}, keep_default_na=False)
    trajectory_path = Path(config["trajectory_path"])
    if not trajectory_path.is_absolute():
        trajectory_path = Path(__file__).resolve().parents[2] / trajectory_path
    branches = load_agent_branches(str(trajectory_path))
    by_id = {b["task_id"]: b for b in branches}
    gold = json.loads((out_dir / "gold" / "result.json").read_text())

    rows, trajectories = [], {}
    for _, row in unroll.sort_values(["task_id", "ratio"], key=lambda s: s.astype(float)).iterrows():
        key = f"{row['task_id']}|{row['ratio']}"
        rows.append({
            "key": key, "turn": int(row["task_id"]), "ratio": float(row["ratio"]),
            "success": bool(row["success"]), "exit_status": row["exit_status"], "n_steps": int(row["n_steps"]),
            "action_f1": float(row["action_f1"]), "rejected": bool(row.get("branch_turn_rejected", False)),
            "prompt_length": int(row["prompt_length"]), "cache_seq_length": int(row["cache_seq_length"]),
            "gold_action": row["gold_action"] or "", "branch_action": row["branch_action"] or "",
        })
        branch_dir = out_dir / "branches" / f"turn{int(row['task_id']):03d}_ratio{row['ratio']}"
        prefix_turns = len(turns_from_messages(by_id[row["task_id"]]["messages"])[0])
        trajectories[key] = branch_trajectory(branch_dir, prefix_turns)

    model = {k: v for spec in config.get("config_spec", []) if "=" in spec and spec.startswith("model.")
             for k, v in [spec[6:].split("=", 1)]}
    return {
        "run": {
            "name": out_dir.name, "model": model.get("model_name", "?"), "press": model.get("press_name", "?"),
            "decoding_interval": model.get("decoding_compression_interval"),
            "test_command": config["test_command"], "step_limit": config.get("step_limit"),
            "gold_success": gold["gold_success"], "gold_exit": "", "trajectory_path": str(trajectory_path),
        },
        "ratios": sorted({r["ratio"] for r in rows}),
        # System (format instructions) + task message; `turns_from_messages` skips both, and every
        # branch shares the recording's, so they are stored once.
        "prompt": [{"role": m["role"], "content": m["content"]} for m in branches[0]["messages"][:2]],
        "rows": rows,
        "gold": gold_trajectory(trajectory_path, branches),
        "trajectories": trajectories,
    }


PAGE = r"""<title>__TITLE__</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
:root{--bg:#F5F7FA;--surface:#FFFFFF;--ink:#1B2330;--muted:#5F6B7A;--line:#D9DFE7;--soft:#EEF1F5;
  --accent:#B5601A;--accent-soft:#F8EAD9;--good:#2E7D4F;--good-soft:#E3F1E8;--bad:#B23A3A;--bad-soft:#F6E1E1;
  --grey:#6B7480;--grey-soft:#E6E9ED;--sans:"IBM Plex Sans",system-ui,sans-serif;--mono:"IBM Plex Mono",ui-monospace,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141920;--surface:#1B212A;--ink:#E4E9F0;--muted:#98A3B1;--line:#2B333E;--soft:#222A34;
  --accent:#E39A4A;--accent-soft:#3A2A18;--good:#5DBA84;--good-soft:#1C3328;--bad:#E06B6B;--bad-soft:#3A2020;--grey:#8B95A2;--grey-soft:#262D37}}
:root[data-theme="dark"]{--bg:#141920;--surface:#1B212A;--ink:#E4E9F0;--muted:#98A3B1;--line:#2B333E;--soft:#222A34;
  --accent:#E39A4A;--accent-soft:#3A2A18;--good:#5DBA84;--good-soft:#1C3328;--bad:#E06B6B;--bad-soft:#3A2020;--grey:#8B95A2;--grey-soft:#262D37}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 var(--sans);padding-block:20px 48px;padding-inline:20px}
h1{font-size:20px;font-weight:600;margin:0;text-wrap:balance}
.sub{color:var(--muted);margin:4px 0 0;font-size:13px}
.sub code{font:12px var(--mono);background:var(--soft);padding:1px 5px;border-radius:3px}
.wrap{display:grid;grid-template-columns:minmax(280px,360px) minmax(0,1fr);gap:24px;margin-top:20px;align-items:start}
@media (max-width:820px){.wrap{grid-template-columns:1fr}}
.grid{position:sticky;top:16px;background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:12px}
@media (max-width:820px){.grid{position:static}}
.grid h2,.panel h2{font-size:11px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0 0 8px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th{font-size:11px;font-weight:500;color:var(--muted);text-align:left;padding:4px 6px;border-bottom:1px solid var(--line);font-family:var(--mono)}
td{padding:3px 4px;border-bottom:1px solid var(--soft)}
td.t{font:12px var(--mono);color:var(--muted);width:2.5em}
.cell{display:flex;align-items:center;gap:6px;width:100%;border:1px solid transparent;border-radius:4px;padding:4px 6px;background:none;color:inherit;font:inherit;cursor:pointer;text-align:left}
.cell:hover{border-color:var(--line)}.cell[aria-pressed="true"]{border-color:var(--ink);background:var(--soft)}
.cell:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.dot{width:10px;height:10px;border-radius:50%;flex:none}
.dot.ok{background:var(--good)}.dot.no{background:var(--bad)}.dot.na{background:var(--grey-soft);border:1px solid var(--grey)}
.f1{font:12px var(--mono)}.rej{font:10px var(--mono);color:var(--grey);border:1px solid var(--grey);border-radius:3px;padding:0 4px;letter-spacing:.04em}
.legend{display:flex;flex-wrap:wrap;gap:12px;margin-top:10px;font-size:12px;color:var(--muted)}
.legend span{display:inline-flex;align-items:center;gap:5px}
.panel{min-width:0}
.head{display:flex;flex-wrap:wrap;align-items:baseline;gap:8px 16px;margin-bottom:14px}
.head h2{margin:0}.head .stat{font:12px var(--mono);color:var(--muted)}
.stat b{color:var(--ink);font-weight:500}
.turn{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:12px 14px;margin-bottom:10px;position:relative}
.turn.branch{border-color:var(--accent);box-shadow:inset 3px 0 0 var(--accent)}
.turn.rejected{border-style:dashed}
.turn header{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;margin-bottom:8px;font:12px var(--mono);color:var(--muted)}
.turn header .n{color:var(--ink);font-weight:500}
.badge{border-radius:3px;padding:1px 6px;font:11px var(--mono)}
.badge.acc{background:var(--accent-soft);color:var(--accent)}.badge.grey{background:var(--grey-soft);color:var(--grey)}
.badge.bad{background:var(--bad-soft);color:var(--bad)}.badge.good{background:var(--good-soft);color:var(--good)}
.reason{white-space:pre-wrap;max-width:72ch;margin:0 0 8px;overflow-wrap:anywhere}
pre{font:12px/1.45 var(--mono);background:var(--soft);border-radius:4px;padding:8px 10px;margin:0;overflow-x:auto;white-space:pre-wrap;overflow-wrap:anywhere}
pre.cmd{border-left:3px solid var(--ink)}
.obs{margin-top:8px}.obs .rc{font:11px var(--mono);color:var(--muted);margin-bottom:3px}
.obs .rc b{font-weight:500}.obs .rc.bad b{color:var(--bad)}
details.more{margin-top:6px}summary{cursor:pointer;color:var(--muted);font-size:12px}
.prefix{border:1px dashed var(--line);border-radius:6px;padding:8px 14px;margin-bottom:10px;color:var(--muted);font-size:13px}
.prefix summary{color:var(--muted);font-size:13px}
.prefix .turn{margin-top:10px;opacity:.85}
.prompt-msg{margin-top:10px}.prompt-msg .role{font:11px var(--mono);color:var(--muted);text-transform:uppercase;letter-spacing:.06em;margin-bottom:3px}
.prompt-msg pre{max-height:360px;overflow:auto;color:var(--ink)}
.gold-cmp{margin-top:8px;font-size:12px;color:var(--muted)}.gold-cmp pre{margin-top:3px;border-left:3px solid var(--grey)}
.exit{font:12px var(--mono);color:var(--muted);padding:6px 2px}
.ret{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:12px 14px;margin-bottom:10px}
.ret h3{font-size:11px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0 0 4px}
.ret .note{font-size:12px;color:var(--muted);margin:0 0 10px;max-width:72ch}
.seg{display:grid;grid-template-columns:minmax(120px,180px) 1fr 4.5em;gap:8px;align-items:center;font:12px var(--mono);padding:2px 0}
.seg .bar{height:8px;background:var(--soft);border-radius:2px;overflow:hidden}.seg .bar i{display:block;height:100%;background:var(--accent)}
.seg .pct{text-align:right;color:var(--muted)}
.toks{font:12px/1.7 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere;margin-top:8px;max-height:420px;overflow:auto;padding:8px;background:var(--soft);border-radius:4px}
.toks span{border-radius:2px}
.ret .none{font-size:12px;color:var(--muted)}
.exit b{font-weight:500;color:var(--ink)}
.cut{color:var(--muted);font-style:italic}
@media (prefers-reduced-motion:no-preference){.cell{transition:background .12s,border-color .12s}}
</style>
<h1 id="title"></h1>
<p class="sub" id="subtitle"></p>
<div class="wrap">
  <aside class="grid">
    <h2>Rollout outcome by branch turn</h2>
    <table id="grid"></table>
    <div class="legend"><span><i class="dot ok"></i>test passed</span><span><i class="dot no"></i>failed</span><span><span class="rej">rej</span>branch turn rejected</span><span><span class="f1">0.00–1.00</span> action F1 vs gold at the branch turn</span></div>
  </aside>
  <section class="panel">
    <div class="head" id="head"></div>
    <div id="transcript"></div>
  </section>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const MAX = 900;
function clip(s){ s = String(s ?? ''); return s.length > MAX ? esc(s.slice(0, MAX)) + ` <span class="cut">… ${s.length - MAX} more chars</span>` : esc(s); }
const rowByKey = Object.fromEntries(D.rows.map(r => [r.key, r]));
const goldTurns = D.gold.turns;

document.getElementById('title').textContent = D.run.name;
document.getElementById('subtitle').innerHTML =
  `<code>${esc(D.run.model)}</code> · press <code>${esc(D.run.press)}</code>${D.run.decoding_interval ? ' · decode every ' + esc(D.run.decoding_interval) : ' · prefill only'}`
  + ` · continuation budget <code>${esc(D.run.step_limit ?? 'config')}</code> · test <code>${esc(D.run.test_command)}</code>`;

function renderGrid(selected){
  const turns = [...new Set(D.rows.map(r => r.turn))].sort((a,b)=>a-b);
  let h = `<thead><tr><th>turn</th><th>recorded</th>${D.ratios.map(r => `<th>r=${r}</th>`).join('')}</tr></thead><tbody>`;
  for (const t of turns){
    const g = goldTurns[t];
    h += `<tr><td class="t">${t}</td><td><button class="cell" data-key="gold|${t}" aria-pressed="${selected===`gold|${t}`}"><i class="dot ${D.run.gold_success ? 'ok':'no'}"></i><span class="f1">${g && g.kind==='rejected' ? '<span class="rej">rej</span>' : 'gold'}</span></button></td>`;
    for (const r of D.ratios){
      const row = rowByKey[`${t}|${r}`];
      h += '<td>' + (row
        ? `<button class="cell" data-key="${row.key}" aria-pressed="${selected===row.key}"><i class="dot ${row.success?'ok':'no'}"></i><span class="f1">${row.action_f1.toFixed(2)}</span>${row.rejected ? '<span class="rej">rej</span>' : ''}</button>`
        : '<span class="cell"><i class="dot na"></i></span>') + '</td>';
    }
    h += '</tr>';
  }
  const grid = document.getElementById('grid');
  grid.innerHTML = h + '</tbody>';
  grid.querySelectorAll('button.cell').forEach(b => b.addEventListener('click', () => select(b.dataset.key)));
}

function turnHTML(turn, i, opts){
  const cls = ['turn', opts.branch ? 'branch' : '', turn.kind === 'rejected' ? 'rejected' : ''].join(' ');
  let head = `<span class="n">turn ${i}</span>`;
  if (opts.branch) head += `<span class="badge acc">branch · ratio ${turn.ratio}</span>`;
  else if (turn.ratio !== undefined) head += `<span class="badge grey">${turn.ratio === 0 ? 'full attention' : 'ratio ' + turn.ratio}</span>`;
  if (turn.prompt_length !== undefined) head += `<span>prompt ${turn.prompt_length} tok → cache ${turn.cache_seq_length}</span>`;
  if (turn.finish_reason === 'length') head += `<span class="badge bad">cut at max_new_tokens</span>`;
  if (turn.kind === 'rejected') head += `<span class="badge bad">rejected · ${turn.n_actions} fences, nothing ran</span>`;
  let body = '';
  if (turn.kind === 'rejected'){
    body += `<details class="more"><summary>what the model wrote (discarded by the harness)</summary><pre>${clip(turn.text)}</pre></details>`;
    body += `<details class="more"><summary>error the agent received</summary><pre>${clip(turn.error)}</pre></details>`;
  } else {
    const reasoning = turn.text.replace(/```(?:mswea_bash_command|bash)\s*\n[\s\S]*?\n```/g, '').trim();
    if (reasoning) body += `<p class="reason">${clip(reasoning)}</p>`;
    body += `<pre class="cmd">${esc(turn.action || '(no command)')}</pre>`;
  }
  if (opts.branch && opts.gold !== undefined && opts.gold !== turn.action){
    body += `<div class="gold-cmp">recorded run ran instead:<pre>${esc(opts.gold || '(rejected, nothing ran)')}</pre></div>`;
  }
  if (turn.observation){
    const rc = turn.observation.returncode;
    body += `<div class="obs"><div class="rc ${rc && rc !== 0 ? 'bad' : ''}">returncode <b>${esc(rc)}</b></div><pre>${clip(turn.observation.output) || '<span class="cut">(empty)</span>'}</pre></div>`;
  }
  return `<article class="${cls}"><header>${head}</header>${body}</article>`;
}

function select(key){
  renderGrid(key);
  const head = document.getElementById('head'), out = document.getElementById('transcript');
  if (key.startsWith('gold|')){
    const t = +key.split('|')[1];
    head.innerHTML = `<h2>Recorded run (full attention)</h2><span class="stat">turns <b>${goldTurns.length}</b></span><span class="stat">exit <b>${esc(D.gold.exit_status || '—')}</b></span><span class="stat">test <b>${D.run.gold_success ? 'passed' : 'failed'}</b> after the whole run</span>`;
    out.innerHTML = promptHTML() + goldTurns.map((turn, i) => turnHTML(turn, i, {branch: i === t})).join('') + exitHTML(D.gold.exit_status);
    return;
  }
  const row = rowByKey[key], tr = D.trajectories[key];
  head.innerHTML = `<h2>Branch at turn ${row.turn} · ratio ${row.ratio}</h2>`
    + `<span class="stat">test <b>${row.success ? 'passed' : 'failed'}</b></span><span class="stat">exit <b>${esc(row.exit_status)}</b></span>`
    + `<span class="stat">steps <b>${row.n_steps}</b></span><span class="stat">action F1 vs gold <b>${row.action_f1.toFixed(2)}</b></span>`;
  const prefix = tr.turns.slice(0, tr.prefix_turns), rest = tr.turns.slice(tr.prefix_turns);
  let h = promptHTML() + (prefix.length
    ?`<details class="prefix"><summary>replayed prefix · ${prefix.length} turn${prefix.length>1?'s':''} of the recorded run, re-executed in a fresh workdir</summary>${prefix.map((turn,i)=>turnHTML(turn,i,{})).join('')}</details>`
    : `<div class="prefix">branching at the first turn — nothing to replay</div>`);
  h += rest.map((turn, j) => turnHTML(turn, tr.prefix_turns + j, {branch: j === 0, gold: j === 0 ? row.gold_action : undefined})
      + (j === 0 ? retentionHTML(tr.retention, row) : '')).join('');
  out.innerHTML = h + exitHTML(tr.exit_status);
}
function retentionHTML(ret, row){
  if (!ret){
    return row.ratio === 0 ? '' : `<section class="ret"><h3>Prompt retention at the branch turn</h3><p class="none">not computed — run <code>agent_unroll_retention.py -o &lt;run dir&gt;</code> and regenerate this page</p></section>`;
  }
  const segs = ret.segments.map(sg => `<div class="seg"><span>${esc(sg.label)}</span><span class="bar"><i style="width:${(sg.kept*100).toFixed(1)}%"></i></span><span class="pct">${(sg.kept*100).toFixed(0)}%</span></div>`).join('');
  const toks = ret.tokens.map((t, i) => {
    const gone = 1 - ret.retention[i];
    const bg = gone > 0.02 ? `background:color-mix(in srgb, var(--accent) ${Math.round(gone*75)}%, transparent)` : '';
    return `<span style="${bg}" title="kept by ${(ret.retention[i]*100).toFixed(0)}% of heads">${esc(t)}</span>`;
  }).join('');
  return `<section class="ret"><h3>Prompt retention at the branch turn</h3>
    <p class="note">The press kept <b>${ret.n_kept_per_head}</b> of <b>${ret.prompt_length}</b> keys in each of ${ret.n_layers} layers × ${ret.n_kv_heads} KV heads. Bars: share of a message's tokens kept, averaged over heads and layers. Below, the prompt itself — the darker the amber, the more heads evicted that token.</p>
    ${segs}
    <details class="more"><summary>prompt tokens, shaded by eviction</summary><div class="toks">${toks}</div></details></section>`;
}
function promptHTML(){
  if (!D.prompt || !D.prompt.length) return '';
  const label = {system: 'system · format instructions', user: 'user · task'};
  return `<details class="prefix"><summary>prompt · ${D.prompt.map(m => esc(m.role)).join(' + ')} messages (identical for every trajectory, part of the compressed context)</summary>`
    + D.prompt.map(m => `<div class="prompt-msg"><div class="role">${esc(label[m.role] || m.role)}</div><pre>${esc(m.content)}</pre></div>`).join('')
    + `</details>`;
}
function exitHTML(s){ return `<div class="exit">exit · <b>${esc(s || 'still running')}</b></div>`; }

select(D.rows[0] ? D.rows[0].key : 'gold|0');
</script>
"""


def render(data: dict) -> str:
    payload = json.dumps(data, allow_nan=False).replace("</", "<\\/")
    return PAGE.replace("__TITLE__", data["run"]["name"]).replace("__DATA__", payload)


app = typer.Typer(add_completion=False)


@app.command()
def main(output_dir: Path = typer.Option(..., "-o", "--output_dir", "--output-dir", help="An agent_unroll.py output directory")):
    body = render(build_data(output_dir))
    page = f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"></head><body>\n{body}\n</body></html>\n'
    (output_dir / "trajectories.html").write_text(page)
    typer.echo(f"wrote {output_dir / 'trajectories.html'}")


if __name__ == "__main__":
    app()
