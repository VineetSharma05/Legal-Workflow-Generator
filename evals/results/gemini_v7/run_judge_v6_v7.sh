#!/usr/bin/env bash
# Independent judge (gemini-3.5-flash) on the final steps of the v6 and v7 runs. Resumes after stops.
cd "$(dirname "$0")/../../.."
for i in $(seq 1 200); do
  env -u GEMINI_API_KEY PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe evals/judge_pipeline_runs.py
  code=$?
  echo "### attempt $i exit $code $(date)"
  [ $code -eq 0 ] && break
  if [ $code -eq 75 ]; then sleep 1800; else sleep 60; fi
done
