#!/usr/bin/env python3
"""
Independent faithfulness judging of saved pipeline runs, with the same judge, prompt and scoring as the
baselines (eval_entailment.py `judge`).

For each run listed in RUNS, the steps of the final answer are exported to
results/<folder>/steps_<name>.jsonl (schema of eval_entailment's full_final) and judged into
results/<folder>/judged_<name>.jsonl. Resumable: already judged queries are skipped.

  python evals/judge_pipeline_runs.py                 # all runs, in order
  python evals/judge_pipeline_runs.py v6_main v7_main # only these
  python evals/judge_pipeline_runs.py --summary       # verdict table, no API calls

Exit code 0 when every selected run is fully judged, 75 when stopped (quota), 2 when partial.
"""
import json
import sys
from argparse import Namespace
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_entailment as ee  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
# name -> (results folder, pipeline result file stem)
RUNS = {
    "v6_main": ("gemini_v6", "eval_pipeline_v6_t0"),
    "v7_main": ("gemini_v7", "eval_pipeline_v7_t0"),
    "v6_fresh2": ("gemini_v6", "eval_fresh2_v6_t0"),
    "v7_fresh2": ("gemini_v7", "eval_fresh2_v7_t0"),
    "v6_fresh": ("gemini_v6", "eval_fresh_v6_t0"),
    "v7_fresh": ("gemini_v7", "eval_fresh_v7_t0"),
}


def export(name):
    folder, stem = RUNS[name]
    rows = ee.read_jsonl(RES / folder / f"{stem}.jsonl")
    out = []
    for r in rows:
        steps = []
        if not r["abstained"]:
            for d in r.get("domain_results") or []:
                for st in d.get("steps") or []:
                    steps.append({"action": st.get("action", ""), "raw_ids": [st.get("provision_id", "")]})
        out.append({"query": r["query"], "category": r["category"], "should_abstain": r["should_abstain"],
                    "abstained": r["abstained"], "steps": steps, "source": f"{stem}.jsonl"})
    (RES / folder / f"steps_{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out), encoding="utf-8")
    return len(out)


def summary(names):
    for name in names:
        folder, _ = RUNS[name]
        rows = ee.read_jsonl(RES / folder / f"judged_{name}.jsonl")
        c = Counter(p["verdict"] for r in rows if not r["should_abstain"] for p in r["pairs"])
        n = sum(c.values())
        pct = " ".join(f"{v} {c[v]} ({c[v] / n:.1%})" for v in ee.VERDICTS if n) if n else "-"
        print(f"{name:10s} queries {len(rows):3d}  pairs {n:4d}  {pct}")


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(RUNS)
    if "--summary" in sys.argv:
        summary(names)
        return 0
    worst = ee.EXIT_DONE
    for name in names:
        folder, _ = RUNS[name]
        n = export(name)
        print(f"\n=== {name}: {n} queries -> {folder}/judged_{name}.jsonl", flush=True)
        ee.RESULTS_DIR = RES / folder
        code = ee.cmd_judge(Namespace(system=name, judge_model=None, sleep=2.0, resume=True))
        if code == ee.EXIT_STOPPED:
            summary(names)
            return code
        if code != ee.EXIT_DONE:
            worst = code
    summary(names)
    return worst


if __name__ == "__main__":
    sys.exit(main())
