#!/bin/bash
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
P=C:/ProgramData/Miniconda3/python.exe
$P run_classic.py weather 4 > logs/classic_weather.log 2>&1 &
for c in price weather; do for s in 0 1 2; do
  $P run_tf.py $c $s 2 > logs/tf_${c}_s$s.log 2>&1 &
done; done
wait
echo ALL_DONE
grep -h "DONE\|Error\|Traceback" logs/*.log
