#!/usr/bin/env bash
# Final v7 run (v6 + core_citations): main 100, held-out #1 and #2 (50 each), temperature 0.
cd "$(dirname "$0")/../../.."
export LLM_MAX_RETRIES=30 EVAL_RESULTS_DIR=evals/results/gemini_v7 GEMINI_TEMPERATURE=0 PYTHONIOENCODING=utf-8 TQDM_DISABLE=1
OPTS="--option suggest_provisions=true --option select_context=true --option snippet_mode=overlap
 --option verify_chars=4000 --option domain_guide=true --option none_abstain=true --option strict_grade=true
 --option suggest_cap=8 --option cover_suggested=true --option ground_fallback=true --option core_citations=true"
probe() { env -u GEMINI_API_KEY timeout 180 .venv/Scripts/python.exe -c "
from legal_workflow_generator.llm import structured_llm, invoke_structured
from legal_workflow_generator.llm.schemas import DomainClassification
invoke_structured(structured_llm(DomainClassification),'Classify the legal domain.','Query: When must a company hold its AGM?')" >/dev/null 2>&1; }
run() {  # $1 tag, rest extra args
  local tag=$1; shift
  for attempt in $(seq 1 500); do
    until probe; do echo "$(date '+%F %T') API not ready, retrying in 20s"; sleep 20; done
    echo "$(date '+%F %T') $tag attempt $attempt"
    env -u GEMINI_API_KEY .venv/Scripts/python.exe evals/eval_complete_multidomain.py --tag "$tag" --sleep 1 --resume $OPTS "$@" >> "evals/results/gemini_v7/$tag.log" 2>&1
    rc=$?
    echo "$(date '+%F %T') $tag exit $rc"
    [ $rc -eq 0 ] && return 0
    sleep 30
  done
  return 1
}
run pipeline_v7_t0 && run fresh_v7_t0 --test-set fresh && run fresh2_v7_t0 --test-set fresh2
echo "$(date '+%F %T') ALL DONE"
