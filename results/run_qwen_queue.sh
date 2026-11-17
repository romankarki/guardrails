#!/bin/bash
PY=.venv/Scripts/python.exe
run(){ $PY src/llm_local.py --task $1 --strategy zero_shot --n $2 --model qwen3:4b --think $3 --resume; }
run B 100 off
run A 100 off
echo "STAGE nothink complete"
run B 60 on
run A 60 on
echo "STAGE think complete"
echo "QUEUE DONE"
