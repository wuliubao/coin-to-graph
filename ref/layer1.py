"""第1层 一条直线 的参考实现（需要 NumPy）。页面 layer1-line.html 里的数都和这里对得上。
python layer1.py"""
import json, sys
import numpy as np
from common import rng, pick, penguins, NAME

P = penguins()
V = np.array([p['v'] for p in P]); SP = np.array([p['sp'] for p in P])
BL, BD, FL, MS = range(4)

def solve(x, y, K=None, lam=0.):                # 第一行代码：两列的 Φ，K 是每只企鹅的分量
    Phi = np.column_stack([np.ones(len(x)), x])
    K = np.ones(len(x)) if K is None else K
    return np.linalg.solve(Phi.T * K @ Phi + lam * np.eye(2), Phi.T * K @ y)

def stats(x, y, w):
    e = y - w[0] - w[1] * x
    sse = (e ** 2).sum(); sst = ((y - y.mean()) ** 2).sum()
    return e, sse, sst, 1 - sse / sst, np.sqrt(sse / len(x))

def lad(x, y, it=60):                           # 误差取绝对值：K = 1 / |棍子长|，反复解同一行
    w = solve(x, y)
    for _ in range(it):
        w = solve(x, y, 1 / np.maximum(np.abs(y - w[0] - w[1] * x), 1e-3))
    return w

def lad_exact(x, y):                            # 拿来核对：最好的那条一定穿过两只企鹅，逐对试
    best = None
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if x[i] == x[j]: continue
            b = (y[j] - y[i]) / (x[j] - x[i]); a = y[i] - b * x[i]; L = np.abs(y - a - b * x).sum()
            if best is None or L < best[0] - 1e-9: best = (L, a, b)
    return best

T975 = {10: 2.306, 20: 2.1009, 50: 2.0106, 100: 1.9845}   # t 分布的 97.5% 分位，自由度 n − 2

def resample(n, runs, seed=2, x=V[:, FL], y=V[:, MS]):     # 每次抓 n 只画一条线：斜率、95% 区间
    r = rng(seed); out = []
    for _ in range(runs):
        i = pick(r, len(x), n); xx, yy = x[i], y[i]; w = solve(xx, yy)
        e = yy - w[0] - w[1] * xx
        se = np.sqrt((e ** 2).sum() / (n - 2) / ((xx - xx.mean()) ** 2).sum())
        out.append((w[0], w[1], w[1] - T975[n] * se, w[1] + T975[n] * se))
    return np.array(out)

if __name__ == '__main__':
    x, y = V[:, FL], V[:, MS]; w = solve(x, y); e, sse, sst, r2, s = stats(x, y, w)
    print(f'342 只：体重 = {w[1]:.2f} × 鳍长 {w[0]:+.1f}，R² = {r2:.3f}，一般差 {s:.0f} 克；平均鳍长 {x.mean():.1f}，平均体重 {y.mean():.0f}')
    print(f'  往上的棍子加起来 {e[e>0].sum()/1000:.1f} 公斤，往下的 {-e[e<0].sum()/1000:.1f} 公斤；Σe·x = {(e*x).sum():.6f}')
    Phi = np.column_stack([np.ones(342), x]); print('  ΦᵀΦ =', (Phi.T @ Phi).tolist(), ' Φᵀy =', (Phi.T @ y).tolist())
    print(f'  鳍长 100 毫米会猜成 {w[0] + 100*w[1]:.0f} 克')

    i = np.array(pick(rng(28), 342, 20)); xx, yy = x[i], y[i]; w20 = solve(xx, yy); e, sse, sst, r2, s = stats(xx, yy, w20)
    print(f'抽 20 只（种子 28）：斜率 {w20[1]:.1f}，R² {r2:.2f}；只猜平均数的总面积 {sst/1e6:.2f} 公斤²，最小 {sse/1e6:.2f} 公斤²；品种', np.bincount(SP[i]).tolist())
    L, L0 = lad(xx, yy), lad_exact(xx, yy); print(f'  取绝对值：斜率 {L[1]:.1f}（逐对试 {L0[2]:.1f}）')
    j = np.argmin(xx); y2 = yy.copy(); y2[j] = 10000; a, b, b0 = solve(xx, y2), lad(xx, y2), lad_exact(xx, y2)
    print(f'  鳍最短的那只（{xx[j]:.0f} 毫米，{yy[j]:.0f} 克）改成 10 公斤：平方 {a[1]:.1f}，绝对值 {b[1]:.1f}（逐对试 {b0[2]:.1f}）')

    ll = lambda w, s: (-.5 * ((y - w[0] - w[1] * x) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi))).sum()
    s = stats(x, y, w)[4]; print(f'最大似然：σ = {s:.0f}，最好的那条 ln L = {ll(w, s):.1f}；斜率改成 40（还穿过正中间）是 {ll((y.mean() - 40*x.mean(), 40), s):.1f}')

    for n in (10, 20, 50, 100):
        R = resample(n, 1000); q = np.percentile(R[:, 1], [2.5, 97.5]); print(f'每次抓 {n:3d} 只，重来 1000 次：斜率 95% 落在 {q[0]:.1f} 到 {q[1]:.1f}，标准差 {R[:,1].std():.2f}')
    R = resample(20, 100); q = np.percentile(R[:, 1], [2.5, 97.5]); print(f'页面上那 100 次（种子 2）：最小 {R[:,1].min():.1f}，最大 {R[:,1].max():.1f}，95% 在 {q[0]:.1f} 到 {q[1]:.1f}；区间盖住 49.7 的有 {((R[:,2] < w[1]) & (w[1] < R[:,3])).sum()} 根')
    R = resample(20, 10000); print(f'抓 20 只算 95% 区间，重来一万次：盖住全体那条线的斜率 {((R[:,2] < w[1]) & (w[1] < R[:,3])).mean():.3f}')

    x, y = V[:, BL], V[:, BD]; w = solve(x, y); print(f'嘴长猜嘴厚：斜率 {w[1]:.4f}，R² {stats(x, y, w)[3]:.3f}，相关 {np.corrcoef(x, y)[0,1]:.2f}；分品种', [round(float(solve(x[SP == k], y[SP == k])[1]), 3) for k in range(3)])
    x, y = V[:, FL], V[:, MS]; v = solve(y, x); print(f'倒过来用体重猜鳍长：画在同一张图上，斜率是 {1/v[1]:.1f}（对 {solve(x, y)[1]:.1f}）')
    print('任选两个尺寸的 R²：', {NAME[a] + '→' + NAME[b]: round(float(np.corrcoef(V[:, a], V[:, b])[0, 1] ** 2), 3) for a in range(4) for b in range(4) if a < b})
