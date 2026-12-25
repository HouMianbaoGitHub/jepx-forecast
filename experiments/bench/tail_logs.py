import glob, os, sys
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", sys.argv[1] if len(sys.argv) > 1 else "*"))):
    L = [l.rstrip() for l in open(f, encoding="utf-8", errors="replace") if l.strip()]
    print("==", os.path.basename(f), "|", " || ".join(x[:250] for x in L[-n:]))
