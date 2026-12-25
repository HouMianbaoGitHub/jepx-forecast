# -*- coding: utf-8 -*-
"""实验记录：每个预测文件旁写一个 <文件名>.run.json，记下这次运行的全部信息，保证结果可追溯、可复现。
记录内容（五要素）：
  代码  —— 脚本与 xpdata.py 的内容指纹 + 快照（runs/code/）；本机有 git 时另记 commit 号与是否有未提交改动
  数据  —— 本次实际读取的数据文件的内容指纹（MD5）与数据截止日期
  配置  —— 命令行参数、argparse 结果、XP_* 环境变量
  环境  —— 机器名、Python 版本、完整软件包列表（pip freeze，存到 runs/env/，记指纹）
  结果  —— 由调用方传入（测试 MAE 等）；统一评价由 manifest.py 完成
用法（在保存预测文件之后）：
    from runlog import record
    record(fn, args, test_mae=...)"""
import glob, hashlib, json, os, platform, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
_CACHE = {}


def _sha(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()[:n]


def snapshot(script):
    """把脚本按内容指纹存一份（同一版本只存一次），返回指纹。"""
    sha = _sha(script); d = os.path.join(RUNS, "code"); os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, f"{os.path.splitext(os.path.basename(script))[0]}__{sha}.py")
    if not os.path.exists(dst): shutil.copy2(script, dst)
    return sha


def data_fingerprint():
    """本次运行读取的数据文件 → 内容指纹（每个进程只算一次）。"""
    if "data" in _CACHE: return _CACHE["data"]
    D = os.path.join(HERE, "data"); files = sorted(glob.glob(os.path.join(D, "jepx", "*.csv")))
    files += [os.path.join(D, "fuel", "fuel_daily.csv.gz"), os.path.join(D, "occto", "ic_features.csv.gz")]
    files += sorted(glob.glob(os.path.join(D, "hjks", "*")))
    for k in ("XP_WHIST", "XP_WTGT"):
        if os.environ.get(k): files.append(os.path.join(D, "weather", os.environ[k] + ".csv"))
    fp = {os.path.relpath(f, D).replace("\\", "/"): _sha(f) for f in files if os.path.isfile(f)}
    end = ""
    try:                                                          # 数据截止日：最新一年 JEPX 文件的最后一行
        last = sorted(glob.glob(os.path.join(D, "jepx", "spot_summary_*.csv")))[-1]
        with open(last, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 4096)); end = f.read().decode("utf-8", "ignore").strip().splitlines()[-1].split(",")[0]
    except Exception: pass
    whole = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:12]
    _CACHE["data"] = dict(data_sha=whole, data_end=end, data_files=fp); return _CACHE["data"]


def env_fingerprint():
    """完整软件包列表 → runs/env/<指纹>.txt（每个进程只算一次）。"""
    if "env" in _CACHE: return _CACHE["env"]
    try:
        txt = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=120).stdout
        sha = hashlib.sha256(txt.encode()).hexdigest()[:12]; d = os.path.join(RUNS, "env"); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{sha}.txt")
        if not os.path.exists(p): open(p, "w", encoding="utf-8").write(txt)
    except Exception as e: sha = f"unavailable: {e}"
    _CACHE["env"] = sha; return sha


def git_state():
    if "git" in _CACHE: return _CACHE["git"]
    try:
        c = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=30)
        s = subprocess.run(["git", "-C", HERE, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=30)
        g = dict(git_commit=c.stdout.strip(), git_dirty=bool(s.stdout.strip())) if c.returncode == 0 else {}
    except Exception: g = {}
    _CACHE["git"] = g; return g


def record(out_path, args=None, **extra):
    script = os.path.abspath(sys.argv[0])
    deps = {m: snapshot(os.path.join(HERE, m)) for m in ("xpdata.py", "runlog.py") if os.path.exists(os.path.join(HERE, m))}
    info = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), host=platform.node(), python=sys.version.split()[0],
                script=os.path.basename(script), code_sha=snapshot(script), deps=deps, **git_state(),
                argv=sys.argv[1:], args=vars(args) if hasattr(args, "__dict__") else (args or {}),
                env={k: v for k, v in os.environ.items() if k.startswith("XP_")}, pip_sha=env_fingerprint(),
                **data_fingerprint(), **extra)
    for mod in ("torch", "xgboost", "tabpfn", "numpy", "pandas"):
        if mod in sys.modules: info[f"v_{mod}"] = getattr(sys.modules[mod], "__version__", "?")
    with open(os.path.splitext(out_path)[0] + ".run.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1, default=str)
