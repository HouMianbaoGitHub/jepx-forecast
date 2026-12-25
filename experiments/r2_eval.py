import numpy as np, pandas as pd, os
from xpdata import Base
B=Base(); D=pd.DatetimeIndex(B.dates); pos={d:i for i,d in enumerate(D)}
AR=['北海道','東北','東京','中部','北陸','関西','中国','四国','九州']
def r2(Y,P): return 1-((Y-P)**2).sum()/((Y-Y.mean())**2).sum()
rows=[];area=[]
for y in range(2022,2027):
    fe=f"{y}-12-05"; i1=pos[pd.Timestamp(fe)]; t=np.arange(i1-364,i1+1); Y=B.AP[t]
    M={'naive':B.AP[t-1],'LEAR':np.stack([np.load(f"out_lear_fc/{fe}_base_a{a}.npy") for a in range(9)],1),
       'TF':np.mean([np.load(f"out_fc/{fe}_base_r30_s{s}.npy") for s in range(3)],0)}
    for k,f in [('主线',f"out_final/{fe}_stackbf_bias_floor.npy"),('新候选',f"out_final/{fe}_yt1_delta_bias_floor.npy")]:
        if os.path.exists(f):
            P=np.load(f)
            if len(P)==365: M[k]=P
    for k,P in M.items():
        rows.append(dict(year=y,model=k,MAE=np.abs(Y-P).mean(),RMSE=np.sqrt(((Y-P)**2).mean()),R2_pooled=r2(Y,P),
          R2_area_mean=np.mean([r2(Y[:,a],P[:,a]) for a in range(9)]),R2_daily=r2(Y.mean(2),P.mean(2)),
          R2_kyushu=r2(Y[:,8],P[:,8])))
        for a in range(9): area.append(dict(year=y,model=k,area=AR[a],R2=r2(Y[:,a],P[:,a])))
R=pd.DataFrame(rows); pd.set_option('display.width',200)
print(R.round(3).to_string(index=False))
A=pd.DataFrame(area); A=A[A.year>=2023]
print("\n各区域 R²（2023–2026 平均）"); print(A.pivot_table(index='model',columns='area',values='R2')[AR].round(3).to_string())
print("\n2023–2026 平均"); print(R[R.year>=2023].groupby('model').mean(numeric_only=True).drop(columns='year').round(3).to_string())

# 高价时刻一致率（Chen 2026 定义：>15円；带 = ±30 分钟）+ 周 naive（Lago 2021 推荐的 rMAE 基准）
from spike_f1 import spike_f1
rows = []
for y in range(2023, 2027):
    fe = f"{y}-12-05"; i1 = pos[pd.Timestamp(fe)]; t = np.arange(i1 - 364, i1 + 1); Y = B.AP[t]
    M = {'naive': B.AP[t - 1], 'naive7': B.AP[t - 7], 'LEAR': np.stack([np.load(f"out_lear_fc/{fe}_base_a{a}.npy") for a in range(9)], 1),
         'TF': np.mean([np.load(f"out_fc/{fe}_base_r30_s{s}.npy") for s in range(3)], 0),
         '主线': np.load(f"out_final/{fe}_stackbf_bias_floor.npy"), '新候选': np.load(f"out_final/{fe}_yt1_delta_bias_floor.npy")}
    m7 = np.abs(Y - M['naive7']).mean()
    for k, P in M.items():
        f = spike_f1(Y, P); fk = spike_f1(Y[:, 8], P[:, 8])
        rows.append(dict(year=y, model=k, rMAE7=np.abs(Y - P).mean() / m7, F_point=f['F_point'], F_band=f['F_band'], F_tol=f['F_tol'], Kyushu_F_point=fk['F_point']))
F = pd.DataFrame(rows)
print("\n高价一致率 F 与 rMAE（相对周 naive），2023–2026 平均"); print(F.groupby('model').mean(numeric_only=True).drop(columns='year').round(3).to_string())
