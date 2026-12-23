"""第3层 拴住它 的参考实现（需要 NumPy）。页面 layer3-ridge.html 里的数都和这里对得上。
python layer3.py"""
import csv, os
import numpy as np
from common import rng, pick, gauss, DIM
from layer2 import V, Y, U, N, powers, draw, errs, BATCH, RUNS

def ridge(A, b, lam): return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)      # 第一行代码，λ 出场

def lasso(A, b, lam, it=400):                   # 菱形围栏：每个 w 自己的罚款是 λ / |w|，反复解同一行
    w = ridge(A, b, 0.)
    for _ in range(it): w = np.linalg.solve(A.T @ A + np.diag(lam / np.maximum(abs(w), 1e-9)), A.T @ b)
    return np.where(abs(w) < 1e-3, 0, w)

def lasso_cd(A, b, lam, it=20000):              # 拿来核对：一个 w 一个 w 地精确挪
    w = np.zeros(A.shape[1])
    for _ in range(it):
        o = w.copy()
        for j in range(len(w)):
            g = A[:, j] @ (b - A @ w + A[:, j] * w[j]); w[j] = np.sign(g) * max(abs(g) - lam, 0) / (A[:, j] @ A[:, j])
        if abs(w - o).max() < 1e-10: break
    return w

LAMS = [0, 1e-6, 1e-5, 1e-4, 1e-3, .01, .1, 1, 10, 100]                    # 成绩架上的十格

def curve(i, lam, k=9):                         # 九次的曲线，拴 λ 这么紧：w、平均体重、学过的和没见过的各差多少
    A = powers(U[i], k); m = Y[i].mean(); w = ridge(A, Y[i] - m, lam); e = Y - m - powers(U, k) @ w; o = np.ones(N, bool); o[i] = False
    return w, m, np.sqrt((e[i] ** 2).mean()), np.sqrt((e[o] ** 2).mean())

def loo(i, lam):                                # 轮流留一只
    return np.sqrt(np.mean([(Y[j] - m - (powers(U[[j]], 9) @ w)[0]) ** 2 for j in i for w, m, _, _ in [curve([q for q in i if q != j], lam)]]))

SD = 400.                                       # 一只企鹅离曲线一般差多少，当作已知
def evidence(i, lam):                           # 第二行代码里的分母（取对数）：把所有 w 都试一遍，平均有多大机会生出这些体重
    A = powers(U[i], 9); b = Y[i] - Y[i].mean(); C = SD ** 2 * (np.eye(len(i)) + A @ A.T / lam)
    return -.5 * (len(i) * np.log(2 * np.pi) + np.linalg.slogdet(C)[1] + b @ np.linalg.solve(C, b))

def bundle(i, lam, runs=30, seed=1):            # 从后验那座山里抽 runs 个 w
    A = powers(U[i], 9); w = curve(i, lam)[0]; L = np.linalg.cholesky(A.T @ A + lam * np.eye(10)); r = rng(seed)
    return np.array([w + SD * np.linalg.solve(L.T, [gauss(r) for _ in range(10)]) for _ in range(runs)])

def spread(i, lam, x):                          # 后验的宽度：在鳍长 x 处，曲线上下晃多少
    A = powers(U[i], 9); f = powers([(x - 200) / 30], 9)[0]; return SD * np.sqrt(f @ np.linalg.solve(A.T @ A + lam * np.eye(10), f))

def ruler(a): return (a - a.mean(0)) / a.std(0)                              # 换成同一把尺子
def clues(i, twin=0):                           # 两条线索：鳍长和嘴长；twin 给了种子，就换成同一根鳍、另一个人再量一遍
    a, b = V[i][:, 2], V[i][:, 0]
    if twin: r = rng(twin); b = np.array([round(v + gauss(r), 1) for v in a])
    return ruler(np.column_stack([a, b])), Y[i] - Y[i].mean()

def hills(Z, b, lam, kind, n=30, lo=(-700, -1000), hi=(1300, 1000)):         # 先验、似然、后验，在 n × n 格上
    g = [l + (h - l) * (np.arange(n) + .5) / n for l, h in zip(lo, hi)]; W1, W2 = np.meshgrid(*g, indexing='ij')
    pri = np.exp(-lam * (W1 ** 2 + W2 ** 2) / (2 * SD ** 2)) if kind == 'round' else np.exp(-lam * (abs(W1) + abs(W2)) / SD ** 2)
    sse = ((b[:, None, None] - Z[:, 0][:, None, None] * W1 - Z[:, 1][:, None, None] * W2) ** 2).sum(0); lik = np.exp(-(sse - sse.min()) / (2 * SD ** 2))
    p = pri * lik; return g, pri, lik, p / p.sum()

F = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'penguins.csv')
R = [r for r in csv.DictReader(open(F, encoding='utf-8')) if r['body_mass_g'] != 'NA' and r['sex'] != 'NA']      # 知道雌雄的 333 只
M5 = np.array([[float(r['flipper_length_mm']), float(r['bill_length_mm']), float(r['bill_depth_mm']), r['sex'] == 'male', r['species'] == 'Gentoo'] for r in R], float); W5 = np.array([float(r['body_mass_g']) for r in R])
def junk(seed, n=40, lam=(10, 2800), extra=20): # 5 条真线索，掺进 extra 列随机数，抓 n 只来学
    r = rng(seed); X = np.column_stack([M5, [[gauss(r) for _ in range(extra)] for _ in range(len(M5))]]); i = pick(r, len(X), n); o = np.ones(len(X), bool); o[i] = False
    Z = (X - X[i].mean(0)) / X[i].std(0); m = W5[i].mean(); A, b = Z[i], W5[i] - m; ws = [ridge(A, b, 0.), ridge(A, b, lam[0]), lasso(A, b, lam[1])]
    return np.array(ws), np.array([np.sqrt(((W5 - m - Z @ w)[o] ** 2).mean()) for w in ws])

TWIN, JUNK, BUNDLE = 5, 8, 1                    # 页面用的种子

if __name__ == '__main__':
    f = lambda a: ' '.join(f'{v:,.0f}' for v in a); i = draw(rng(BATCH), 12); C = [curve(i, l) for l in LAMS]
    print('还是第2层那 12 只，九次；λ =', LAMS); print('  学过的    ', f([c[2] for c in C])); print('  没见过的  ', f([c[3] for c in C])); print('  轮流留一只', f([loo(i, l) for l in LAMS])); print('  最大的 w  ', f([abs(c[0]).max() for c in C]))
    print('  分母的对数', ' '.join(f'{evidence(i, l):.1f}' for l in LAMS[1:])); g = np.logspace(-4, 2, 121); print(f'  细细地挑：轮流留一只 λ = {g[np.argmin([loo(i, l) for l in g])]:.2f}，分母 λ = {g[np.argmax([evidence(i, l) for l in g])]:.2f}，真去考 λ = {g[np.argmin([curve(i, l)[3] for l in g])]:.2f}（{min(curve(i, l)[3] for l in g):.0f} 克）')
    A = powers(U[i], 9); print('  ΦᵀΦ 的对角线', (A ** 2).sum(0).round(2)); print('  一束线在 175、200、225、235 毫米上下晃', f([spread(i, 1, x) for x in (175, 200, 225, 235)]))
    r = rng(RUNS); B = [draw(r, 12) for _ in range(500)]; print('  换 500 批，没见过的，中间那批', f([np.median([curve(b, l)[3] for b in B]) for l in LAMS]), '｜学过的', f([np.median([curve(b, l)[2] for b in B]) for l in LAMS]), f'｜直线 {np.median([errs(b, 1)[1] for b in B]):.0f}')

    Z, b = clues(i); print(f'两条线索，鳍长和嘴长（一起变的程度 {np.corrcoef(Z.T)[0, 1]:.3f}）：不拴', f(ridge(Z, b, 0)))
    print('  圆的 ', {l: ridge(Z, b, l).round(0).tolist() for l in (.3, 1, 3, 10, 30)}); print('  菱形 ', {l: lasso(Z, b, l).round(0).tolist() for l in (200, 500, 1000, 3000, 6000)}, '和逐个挪的最大差', max(abs(lasso(Z, b, l) - lasso_cd(Z, b, l)).max() for l in (200, 500, 1000, 3000, 6000)))
    for kind, l in (('round', 3), ('diamond', 1000)): g, pri, lik, p = hills(Z, b, l, kind, 200); j = np.unravel_index(p.argmax(), p.shape); print(f'  {kind} 后验的山顶在格子 ({g[0][j[0]]:.0f}, {g[1][j[1]]:.0f})，直接解 {f(ridge(Z, b, l) if kind == "round" else lasso(Z, b, l))}')
    Z, b = clues(i, TWIN); print(f'同一根鳍两个人各量一遍（{np.corrcoef(Z.T)[0, 1]:.4f}）：不拴', f(ridge(Z, b, 0)), '｜圆的', f(ridge(Z, b, 3)), '｜菱形', f(lasso(Z, b, 1000)), '｜核对', f(lasso_cd(Z, b, 1000)))

    for s in range(1, 9): w, e = junk(s); print(f'掺 20 列随机数，抓 40 只（{s}）：没见过的 不拴 {e[0]:.0f}，圆的 {e[1]:.0f}，菱形 {e[2]:.0f}；菱形留下真的', [n for n, v in zip(('鳍长', '嘴长', '嘴厚', '雌雄', '金图'), w[2]) if v], '随机的', int((w[2][5:] != 0).sum()))
    E = [junk(s) for s in range(100, 300)]; print('  重来 200 遍，中间那遍', f(np.median([e for _, e in E], 0)), '；菱形平均留下真的', np.mean([(w[2][:5] != 0).sum() for w, _ in E]).round(1), '随机的', np.mean([(w[2][5:] != 0).sum() for w, _ in E]).round(1))
