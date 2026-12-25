# -*- coding: utf-8 -*-
"""Run shell commands from a text file (one per line: <logname> | <command>) with at most N in parallel.
python jobqueue.py jobs.txt N   -- logs to logs/<logname>.txt, progress to logs/queue_<jobs>.txt"""
import subprocess, sys, os, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
jobs = [l.split("|", 1) for l in open(sys.argv[1], encoding="utf-8") if l.strip() and not l.startswith("#")]
qlog = os.path.join("logs", "queue_" + os.path.basename(sys.argv[1]).replace(".txt", "") + ".txt")
def run(j):
    name, cmd = j[0].strip(), j[1].strip(); t = time.time()
    with open(os.path.join("logs", name + ".txt"), "a", encoding="utf-8") as f:
        rc = subprocess.call(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT)
    with open(qlog, "a") as f: f.write(f"{time.strftime('%H:%M:%S')} rc={rc} {time.time()-t:.0f}s {name}\n")
with ThreadPoolExecutor(int(sys.argv[2])) as ex: list(ex.map(run, jobs))
with open(qlog, "a") as f: f.write("QUEUE DONE\n")
