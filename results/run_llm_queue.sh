#!/bin/bash
PY=.venv/Scripts/python.exe
M=llama3.2:3b
run(){ $PY src/llm_local.py --task $1 --strategy $2 --n $3 --model $M --resume; }
run A zero_shot 200
run B zero_shot 150
run C zero_shot 150
echo "STAGE zero_shot complete"
run A cot 80
run B cot 80
echo "STAGE cot complete"
run A few_shot 80
run B few_shot 80
echo "STAGE few_shot complete"
run A self_consistency 30
echo "QUEUE DONE"
