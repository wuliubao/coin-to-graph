"""第2层 弯过头 的参考实现（需要 NumPy）。页面 layer2-curve.html 里的数都和这里对得上。
python layer2.py"""
import numpy as np
from common import rng, pick, gauss, penguins

P = penguins()
V = np.array([p['v'] for p in P]); X, Y = V[:, 2], V[:, 3]; N = len(X)
U = (X - 200) / 30                              # 鳍长换个单位，落在 −1 到 1 中间

def powers(u, k):                               # Φ：1, u, u², …, u^k
    return np.asarray(u, float)[:, None] ** np.arange(k + 1)

def posts(u, k):                                # 折线的桩子：k − 1 根，按学过的企鹅平均分开
    return np.quantile(u, np.arange(1, k) / k) if k > 1 else np.array([])

def hinge(u, p):                                # Φ：1, u, 过了每根桩子以后多出来的那一段
    u = np.asarray(u, float); return np.column_stack([np.ones(len(u)), u] + [np.maximum(u - a, 0) for a in p])

def solve(A, b): return np.linalg.solve(A.T @ A, A.T @ b)        # 还是第一行代码

def draw(r, n):                                 # 抓 n 只来学；九次的曲线要定 10 个数，鳍长至少得有 10 种
    while True:
        i = pick(r, N, n)
        if len(set(X[i])) >= 10: return i

def design(i, k, kind='poly'):                  # 学的那几行 Φ，和全部 342 行 Φ
    B = powers(U, k) if kind == 'poly' else hinge(U, posts(U[i], k))
    return B[i], B

def errs(i, k, kind='poly', y=Y):               # 学过的、没见过的，一般各差多少克
    A, B = design(i, k, kind); w = solve(A, y[i]); e = y - B @ w; o = np.ones(N, bool); o[i] = False
    return np.sqrt((e[i] ** 2).mean()), np.sqrt((e[o] ** 2).mean()), w

def loo(i, k, y=Y):                             # 轮流留一只当考题，另外的去学
    e = []
    for j in i:
        t = [q for q in i if q != j]; w = solve(powers(U[t], k), y[t]); e.append(y[j] - (powers(U[[j]], k) @ w)[0])
    return np.array(e), np.sqrt(np.mean(np.square(e)))

def batches(n, runs, seed, ks=range(10), kind='poly'):           # 换 runs 批，每批在每个次数上的（学过的、没见过的）
    r = rng(seed); return np.array([[errs(i, k, kind)[:2] for k in ks] for i in (draw(r, n) for _ in range(runs))])

# 造的真相：一天的气温，凌晨 3 点最冷，下午 3 点最热；单数钟点各量一次，温度计每次会偏
H = np.arange(1, 24, 2.); G = np.linspace(0, 24, 97); SD = 2.
truth = lambda h: -8 - 5 * np.cos(2 * np.pi * (h - 3) / 24)
unit = lambda h: (h - 12) / 12

def smoother(k):                                # 曲线 = M @ 12 个读数
    A, B = powers(unit(H), k), powers(unit(G), k); return B @ np.linalg.solve(A.T @ A, A.T)

def bias_var(k):                                # 偏差的平方、方差，都在一整天上取平均；不用抽样，直接算得出来
    M = smoother(k); return ((M @ truth(H) - truth(G)) ** 2).mean(), SD ** 2 * (M ** 2).sum() / len(G)

def days(seed, runs=50):                        # 量 runs 天，每天 12 个读数
    r = rng(seed); return np.array([[truth(h) + SD * gauss(r) for h in H] for _ in range(runs)])

def exam(seed, m=200, n=30, total=333):         # m 个瞎猜雌雄的模型：在 n 只上的成绩，和在另外那些上的成绩
    r = rng(seed); R = np.array([[r() < .5 for _ in range(total)] for _ in range(m)]); return R[:, :n].mean(1), R[:, n:].mean(1)

def learn(ns, ks, runs=300, seed=3):            # 给 n 只学，换 runs 批，没见过的取中间那批
    return np.array([[np.median(b) for b in batches(n, runs, seed, ks)[:, :, 1].T] for n in ns])

def many(runs, seed, ks=(1, 9)):                # 换 runs 批 12 只：鳍长 200 毫米的企鹅，各猜它多重（u = 0，只剩 w₀）
    r = rng(seed); return np.array([[errs(j, k)[2][0] for k in ks] for j in (draw(r, 12) for _ in range(runs))])

BATCH, RUNS, DAYS, EXAM = 829, 1, 32, 47        # 页面用的种子

if __name__ == '__main__':
    f = lambda a: ' '.join(f'{v:,.0f}' for v in a)
    i = draw(rng(BATCH), 12); print('默认这 12 只（种子 829）：', sorted(i), '鳍长', sorted(X[i].astype(int).tolist()))
    E = np.array([errs(i, k)[:2] for k in range(10)]); print('  学过的  ', f(E[:, 0])); print('  没见过的', f(E[:, 1]))
    for k in (1, 2, 3): print(f'  {k} 次的 w：', errs(i, k)[2].round(1))
    print('  9 次的 w：', f(errs(i, 9)[2])); print('  9 次的曲线在鳍长 240 毫米猜', f(powers([(240 - 200) / 30], 9) @ errs(i, 9)[2]), '克')
    print('  轮流留一只', f([loo(i, k)[1] for k in range(10)]))
    for n in (20, 40, 100): j = draw(rng(BATCH), n); print(f'  加到 {n} 只：学过的', f([errs(j, k)[0] for k in range(10)]), '｜没见过的', f([errs(j, k)[1] for k in range(10)]))
    print('  折线（同样多的数）没见过的', f([errs(i, k, 'hinge')[1] for k in range(7)]))

    print('换 500 批，取中间那批：')
    for n in (12, 20, 40, 100):
        T = batches(n, 500, RUNS); m = np.median(T, 0); print(f'  {n} 只  学过的', f(m[:, 0]), '｜没见过的', f(m[:, 1]), '｜最好的次数', np.bincount(T[:, :, 1].argmin(1), minlength=10).tolist())
    for kind in ('poly', 'hinge'):
        T = batches(12, 500, RUNS, [4], kind)[:, 0, 1]; print(f'  4 次、5 个数，{"多项式" if kind == "poly" else "折线"}：中间 {np.median(T):.0f}，最倒霉的 5% 在 {np.quantile(T, .95):.0f} 以上')
    r = rng(RUNS); c = np.zeros(10, int); got = []
    for _ in range(500):
        j = draw(r, 12); k = int(np.argmin([loo(j, k)[1] for k in range(8)])); c[k] += 1; got.append(errs(j, k)[1])
    print('  轮流留一只，500 批里各次数被挑中', c.tolist(), f'挑完以后没见过的，中间那批 {np.median(got):.0f}')
    W = many(500, RUNS); print('  鳍长 200 毫米猜多重，中间九成：直线', f(np.percentile(W[:, 0], [5, 95])), ' 九次', f(np.percentile(W[:, 1], [5, 95])))

    ns = (12, 16, 20, 30, 40, 60, 80, 100, 150, 200); L = learn(ns, (1, 3, 9)); print('给几只学（换 300 批，中间那批）：', ns); [print(f'  {k} 次', f(L[:, c])) for c, k in enumerate((1, 3, 9))]
    print('一天的气温，12 个读数，每次偏 2 度上下：')
    for k in range(10): b, v = bias_var(k); print(f'  {k} 次：偏差² {b:.2f}，方差 {v:.2f}，加上温度计的 4，一共 {b + v + 4:.2f}')
    D = days(DAYS); C = {k: D @ smoother(k).T for k in (1, 4, 9)}; print('  页面上那 50 天：', {k: (round(float(((c.mean(0) - truth(G)) ** 2).mean()), 2), round(float(c.var(0).mean()), 2)) for k, c in C.items()}, '（50 条的平均离真相，50 条自己散多开）')

    a, b = exam(EXAM); j = int(a.argmax()); print(f'200 个瞎猜的模型，30 只的考卷：最好的 {a[j]:.3f}，换新考卷 {b[j]:.3f}')
    q = np.array([(lambda a, b: (a.max(), b[a.argmax()]))(*exam(s)) for s in range(100, 300)]).mean(0); print(f'  重来 200 遍的平均：最好的 {q[0]:.3f}，换新考卷 {q[1]:.3f}')
