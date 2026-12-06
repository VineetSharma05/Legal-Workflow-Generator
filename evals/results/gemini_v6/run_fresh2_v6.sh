#!/usr/bin/env bash
# v6 on the new held-out set #2 (evals/fresh_queries_v2.py), started after run_final_v6.sh finishes.
cd "$(dirname "$0")/../../.."
export LLM_MAX_RETRIES=30 EVAL_RESULTS_DIR=evals/results/gemini_v6 GEMINI_TEMPERATURE=0 PYTHONIOENCODING=utf-8 TQDM_DISABLE=1
OPTS="--option suggest_provisions=true --option select_context=true --option snippet_mode=overlap
 --option verify_chars=4000 --option domain_guide=true --option none_abstain=true --option strict_grade=true
 --option suggest_cap=8 --option cover_suggested=true --option ground_fallback=true"
probe() { env -u GEMINI_API_KEY timeout 180 .venv/Scripts/python.exe -c "
from legal_workflow_generator.llm import structured_llm, invoke_structured
from legal_workflow_generator.llm.schemas import DomainClassification
invoke_structured(structured_llm(DomainClassification),'Classify the legal domain.','Query: When must a company hold its AGM?')" >/dev/null 2>&1; }
run() {  # $1 tag, rest extra args
  local tag=$1; shift
  for attempt in $(seq 1 500); do
    until probe; do echo "$(date '+%F %T') API not ready, retrying in 20s"; sleep 20; done
    echo "$(date '+%F %T') $tag attempt $attempt"
    env -u GEMINI_API_KEY .venv/Scripts/python.exe evals/eval_complete_multidomain.py --tag "$tag" --sleep 1 --resume $OPTS "$@" >> "evals/results/gemini_v6/$tag.log" 2>&1
    rc=$?
    echo "$(date '+%F %T') $tag exit $rc"
    [ $rc -eq 0 ] && return 0
    sleep 30
  done
  return 1
}
until grep -q "ALL DONE" evals/results/gemini_v6/run_final_v6.out; do sleep 60; done
run fresh2_v6_t0 --test-set fresh2
echo "$(date '+%F %T') ALL DONE"
