# -*- coding: utf-8 -*-
"""汇总 Optuna study：完成数、现行设置（trial 0）、前 10 名，以及各参数的重要度。"""
import sys, optuna, pandas as pd
optuna.logging.set_verbosity(optuna.logging.WARNING)
st = optuna.load_study(study_name=sys.argv[1] if len(sys.argv) > 1 else "tf1", storage="sqlite:///out_hp/tf1.db")
df = st.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
done = df[df.state == "COMPLETE"].copy(); print(f"完成 {len(done)} / 全部 {len(df)}")
done.columns = [c.replace("params_", "").replace("user_attrs_", "") for c in done.columns]
cols = ["number", "value", "look", "d", "layers", "heads", "ff", "drop", "lr", "wd", "bs", "hiw", "pool"]
pd.set_option("display.width", 250)
print("现行设置（trial 0）:"); print(done[done.number == 0][cols].round(4).to_string(index=False))
print("前 10 名:"); print(done.sort_values("value").head(10)[cols].round(4).to_string(index=False))
if len(done) > 10:
    try: print("参数重要度:", {k: round(v, 3) for k, v in optuna.importance.get_param_importances(st).items()})
    except Exception as e: print(e)
