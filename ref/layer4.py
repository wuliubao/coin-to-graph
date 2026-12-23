"""第4层 画一条分界线 的参考实现（需要 NumPy）。页面 layer4-logistic.html 里的数都和这里对得上。
python layer4.py"""
import csv, math, os
import numpy as np
from common import rng, gauss, penguins, SPECIES

F = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'penguins.csv')
R = [r for r in csv.DictReader(open(F, encoding='utf-8')) if r['body_mass_g'] != 'NA' and r['sex'] != 'NA']      # 知道雌雄的 333 只
BM, BD = (np.array([float(r[k]) for r in R]) for k in ('body_mass_g', 'bill_depth_mm')); MALE = np.array([r['sex'] == 'male' for r in R], float); N = len(R)
P = penguins(); V = np.array([p['v'] for p in P]); SP = np.array([p['sp'] for p in P])                            # 四个尺寸都量到的 342 只

ruler = lambda a: (a - a.mean(0)) / a.std(0)
one = lambda *c: np.column_stack([np.ones(len(c[0])), *c])                                                       # 一列全是 1，再接几列
sig = lambda s: 1 / (1 + np.exp(-s))

def step(A, y, w, lam=0.):                      # 解一遍：第一行代码，K 换成 p(1 − p)，y 换成 z
    p = sig(A @ w); K = np.maximum(p * (1 - p), 1e-12); z = A @ w + (y - p) / K
    return np.linalg.solve(A.T * K @ A + lam * np.eye(A.shape[1]), A.T @ (K * z))

def fit(A, y, lam=0., it=12):                   # 从全 0 开始反复解，每一遍的 w 都留着
    h = [np.zeros(A.shape[1])]
    for _ in range(it): h.append(step(A, y, h[-1], lam))
    return np.array(h)

def cost(A, y, w): p = sig(A @ w); return -np.log(np.where(y == 1, p, 1 - p)).sum()                              # 交叉熵：把真实的雌雄说成多大机会，取负对数加起来
wrong = lambda A, y, w: int(((A @ w > 0) != (y == 1)).sum())

A1, A2, A3 = one(ruler(BM)), one(ruler(BD)), one(ruler(BM), ruler(BD))                                           # 只看体重、只看嘴厚、两个一起

def poisson(r, mu):                             # 数个数的随机数（Knuth 的办法）
    k, p, L = 0, 1., math.exp(-mu)
    while True:
        p *= r()
        if p <= L: return k
        k += 1

T = np.arange(20.)                              # 天快黑了，每 10 分钟数一次，数 20 次
def land(seed): r = rng(seed); return np.array([poisson(r, math.exp(.6 + .15 * t)) for t in T], float)
def pfit(A, y, it=12):                          # 泊松回归：K 换成平均数 μ
    h = [np.append(math.log(y.mean()), np.zeros(A.shape[1] - 1))]
    for _ in range(it): m = np.exp(A @ h[-1]); z = A @ h[-1] + (y - m) / m; h.append(np.linalg.solve(A.T * m @ A, A.T @ (m * z)))
    return np.array(h)

def giants(seed=3, n=30):                       # 三十只八公斤多的大个子，都是雄的
    r = rng(seed); return np.array([[round(8500 + 180 * gauss(r)), round(19 + 1.1 * gauss(r), 1)] for _ in range(n)])

def bend(kind):                                 # 帽带和另外两种：嘴长、嘴厚；弯的多加平方和乘积三列
    a, b = ruler(V[:, 0]), ruler(V[:, 1]); return one(a, b) if kind == 'line' else one(a, b, a * a, b * b, a * b)

LAND = 6                                        # 页面用的种子

if __name__ == '__main__':
    print(f'{N} 只，雄的 {MALE.sum():.0f}；体重平均 {BM.mean():.1f}，标准差 {BM.std():.1f}；嘴厚平均 {BD.mean():.2f}，标准差 {BD.std():.3f}')
    for n, A in (('只看体重', A1), ('只看嘴厚', A2), ('两个一起', A3)):
        h = fit(A, MALE); w = h[-1]; lo = sum((A[j] @ fit(np.delete(A, j, 0), np.delete(MALE, j), it=8)[-1] > 0) != MALE[j] for j in range(N))
        print(f'  {n}：w = {w.round(3).tolist()}，错 {wrong(A, MALE, w)} 只，对 {1 - wrong(A, MALE, w) / N:.1%}；轮流留一只对 {1 - lo / N:.1%}；交叉熵 {cost(A, MALE, w):.1f}')
    print(f'  只看体重，分界线在 {BM.mean() - fit(A1, MALE)[-1][0] / fit(A1, MALE)[-1][1] * BM.std():.0f} 克；只看嘴厚，在 {BD.mean() - fit(A2, MALE)[-1][0] / fit(A2, MALE)[-1][1] * BD.std():.2f} 毫米')
    for s, n in enumerate(('阿德利', '帽带', '金图')): q = np.array([SPECIES.index(r['species']) == s for r in R]); print(f'    {n} 雄 {BM[q & (MALE == 1)].mean():.0f} 克 {BD[q & (MALE == 1)].mean():.1f} 毫米，雌 {BM[q & (MALE == 0)].mean():.0f} 克 {BD[q & (MALE == 0)].mean():.1f} 毫米')
    h = fit(A3, MALE); print('  一遍一遍的 w：', h[:9].round(3).tolist()); print('  每遍的交叉熵', [round(cost(A3, MALE, w), 1) for w in h[:9]], '一开始是 333 ln 2')
    w = h[-1]; K = sig(A3 @ w) * (1 - sig(A3 @ w)); q = np.sort(K)[::-1]; print(f'  谁说了算：一共 {K.sum():.1f}，最响的 {np.searchsorted(np.cumsum(q), q.sum() / 2) + 1} 只占一半；K 大于 0.1 的 {(K > .1).sum()} 只，小于 0.01 的 {(K < .01).sum()} 只')

    m = SP != 1; A, y = one(ruler(V[m][:, 3]), ruler(V[m][:, 1])), (SP[m] == 0) * 1.; a, b = fit(A, y), fit(A, y, 1.)
    print(f'阿德利和金图 {m.sum()} 只：不拴，w 的长度', np.linalg.norm(a, axis=1).round(1).tolist(), '错', [wrong(A, y, w) for w in a]); print('  λ = 1：', np.linalg.norm(b, axis=1).round(2).tolist(), '错', wrong(A, y, b[-1]))
    for k in ('line', 'curve'): A, y = bend(k), (SP == 1) * 1.; w = fit(A, y, it=25); print(f'帽带和另外两种，{"直的" if k == "line" else "弯的"}：错 {wrong(A, y, w[-1])}，w', w[-1].round(2).tolist())

    G = giants(); X = np.vstack([np.column_stack([BM, BD]), G]); y = np.append(MALE, np.ones(len(G))); mu, sd = np.array([[BM.mean(), BD.mean()]]), np.array([[BM.std(), BD.std()]]); Z = lambda X: np.column_stack([np.ones(len(X)), (X - mu) / sd])
    for n, X_, y_ in (('没有大个子', X[:N], MALE), ('来了 30 只大个子', X, y)):
        A = Z(X_); l = np.linalg.solve(A.T @ A, A.T @ y_); g = fit(A, y_)[-1]; f = A3 @ l; print(f'{n}：直线猜 0 和 1，错 {int(((f > .5) != (MALE == 1)).sum())}，猜出来从 {f.min():.2f} 到 {f.max():.2f}，出界 {int(((f < 0) | (f > 1)).sum())} 只；S 形错 {wrong(A3, MALE, g)}')

    c = land(LAND); A = one(T); w = pfit(A, c)[-1]; l = np.linalg.solve(A.T @ A, A.T @ c); print('每 10 分钟上岸几只', c.astype(int).tolist(), '一共', int(c.sum())); print(f'  泊松：w = {w.round(3).tolist()}，每过 10 分钟乘 {math.exp(w[1]):.3f}（造的时候是 {math.exp(.15):.3f}），第 0 次 {math.exp(w[0]):.1f} 只，第 19 次 {math.exp(w[0] + 19 * w[1]):.1f} 只；直线第 0 次 {l[0]:.1f} 只，每 10 分钟加 {l[1]:.2f}')
    print('  w 每遍', pfit(A, c)[:7].round(4).tolist())
