"""第8层 只问附近的 的参考实现（需要 NumPy）。页面 layer8-near.html 里的数都和这里对得上。
python layer8.py"""
import math
import numpy as np
from common import rng, gauss, penguins
from layer2 import draw

P = penguins(); V = np.array([p['v'] for p in P]); SP = np.array([p['sp'] for p in P]); N = len(P)      # 嘴长、嘴厚、鳍长、体重；0 阿德利 1 帽带 2 金图
BL, BD, FL, BM = 0, 1, 2, 3
def plain(a): t = 0.; [t := t + float(v) for v in a]; return t                                            # 从左到右一个一个加，和页面里的 JS 一模一样
MU = np.array([plain(V[:, j]) / N for j in range(4)]); SD = np.array([math.sqrt(plain((V[:, j] - MU[j]) * (V[:, j] - MU[j])) / N) for j in range(4)])
Z = (V - MU) / SD                               # 同一把尺子：减去平均，除以标准差
KS = list(range(1, 252, 2))                     # 问几只，都用单数

# ---------- 问最近的几只 ----------
def far(A, q):                                  # 离 q 多远（平方），一列一列加
    s = np.zeros(len(A))
    for j in range(A.shape[1]): s = s + (A[:, j] - q[j]) ** 2
    return s
near = lambda d: np.lexsort((np.arange(len(d)), d))                                                      # 从近到远的编号，一样远的按编号
def vote(r, k):                                 # 最近的 k 只投票；平票时，谁的人离得最近就听谁的
    n = np.bincount(SP[r[:k]], minlength=3); m = n.max(); return next(int(SP[i]) for i in r[:k] if n[SP[i]] == m), n
def orders(A, own=False):                       # 每只企鹅从近到远看别的企鹅；own 是连自己也算
    R = []
    for i in range(len(A)):
        d = far(A, A[i]); r = near(d); R.append(r if own else r[r != i])
    return R
wrong = lambda R, k: int(sum(vote(r, k)[0] != s for r, s in zip(R, SP)))                                 # 错几只
left = lambda R, k: [int(sum(vote(r, k)[0] == s == t for r, s in zip(R, SP))) for t in range(3)]         # 三种各认对几只
TWO, RAW = Z[:, [BL, BM]], V[:, [BL, BM]]; NEW = np.array([49., 4250.])                                  # 嘴长、体重；新来的那只

# ---------- 远近打折：钟形窗口，每个地方画一小段直线 ----------
X, Y = V[:, FL], V[:, BD]                       # 鳍长猜嘴厚
bell = lambda d, h: np.exp(-d * d / (2 * h * h))
def local(x0, h, K=None):                       # 第一行代码，K 换成钟形；w[0] 是这里的嘴厚，w[1] 是这里往哪边斜
    K = bell(X - x0, h) if K is None else K; F = np.column_stack([np.ones(N), X - x0]); return np.linalg.solve(F.T * K @ F, F.T @ (K * Y))
def loo_h(h):                                   # 轮流留一只，一般差多少毫米
    e = []
    for i in range(N): K = bell(X - X[i], h); K[i] = 0; e.append(Y[i] - local(X[i], h, K)[0])
    return float(np.sqrt(np.mean(np.square(e))))
HS = [.5, .7, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100]                                            # 窗口多宽，毫米

# ---------- 翻个身：每只企鹅一个分量 ----------
U = (X - 200) / 30; TWELVE = draw(rng(2589), 12); TWELVE = sorted(TWELVE, key=lambda i: (X[i], i)); LAM, H12 = .3, 5.
def like(a, b, kind, h=H12):                    # 两只有多像：点积、九次的点积、离得有多近
    m = np.outer(a, b); return 1 + m if kind == 'dot' else sum(m ** j for j in range(10)) if kind == 'nine' else bell((a[:, None] - b) * 30, h)
def dual(i, kind, h=H12): m = Y[i].mean(); return np.linalg.solve(like(U[i], U[i], kind, h) + LAM * np.eye(len(i)), Y[i] - m), m
def primal(i, k): A = U[i][:, None] ** np.arange(k + 1); m = Y[i].mean(); return np.linalg.solve(A.T @ A + LAM * np.eye(k + 1), A.T @ (Y[i] - m)), m
def score(i, kind, h=H12):                      # 学过的、没见过的，一般差多少毫米
    a, m = dual(i, kind, h); e = Y - m - like(U, U[i], kind, h) @ a; o = np.ones(N, bool); o[i] = False; return float(np.sqrt((e[i] ** 2).mean())), float(np.sqrt((e[o] ** 2).mean()))

# ---------- 塞进第7层：点积换成“离得有多近”，路就弯了 ----------
W = Z[:, [BL, BD]]; T = np.where(SP == 1, 1., -1.)                                                       # 嘴长、嘴厚；帽带是 +1，另外两种是 −1
def pairs(A, B, h):                             # h 是 None 就用点积
    if h is None: return A[:, :1] * B[:, 0] + A[:, 1:] * B[:, 1]
    return np.exp(-((A[:, :1] - B[:, 0]) ** 2 + (A[:, 1:] - B[:, 1]) ** 2) / (2 * h * h))
CP = 10.                                        # 踩一脚罚 10 份
def smo(K, y, C=CP, tol=1e-9, it=2000000):       # 和第7层一样：每次挑两只吵得最凶的，重新分一分力气 a；只是 K 从外面给
    n = len(y); a = np.zeros(n); g = -np.ones(n); d = K.diagonal()
    for k in range(it):
        v = -y * g; up = np.where(y > 0, a < C, a > 0); lo = np.where(y > 0, a > 0, a < C); i = int(np.where(up, v, -np.inf).argmax()); j = int(np.where(lo, v, np.inf).argmin())
        if v[i] - v[j] < tol: break
        t = min((v[i] - v[j]) / max(d[i] + d[j] - 2 * K[i, j], 1e-12), C - a[i] if y[i] > 0 else a[i], a[j] if y[j] > 0 else C - a[j])
        a[i] += y[i] * t; a[j] -= y[j] * t; g += t * y * (K[i] - K[j])
        for q in (i, j): a[q] = 0. if a[q] < 1e-12 * C else C if a[q] > C * (1 - 1e-12) else a[q]
    return a, (v[i] + v[j]) / 2, k
def road(h, C=CP):                              # 每只的分、撑着路的几只、判错几只
    K = pairs(W, W, h); a, b, k = smo(K, T, C); f = K @ (a * T) + b; return dict(a=a, b=b, f=f, sv=int((a > 1e-7).sum()), bad=int((f * T <= 0).sum()), it=k, K=K)
def loo_road(h, C=CP):                          # 轮流留一只：不撑路的那些，走了路也不动，不用重修
    r = road(h, C); bad = 0
    for j in range(N):
        if r['a'][j] <= 1e-7: bad += r['f'][j] * T[j] <= 0; continue
        o = np.arange(N) != j; a, b, _ = smo(r['K'][np.ix_(o, o)], T[o], C); bad += (r['K'][j, o] @ (a * T[o]) + b) * T[j] <= 0
    return int(bad)
WS = [.05, .07, .1, .15, .2, .3, .5, .7, 1, 1.5, 2, 3, 5]                                                # 钟多宽，格
FIT = {.05: 0, .07: 0, .1: 1, .15: 1, .2: 2, .3: 5, .5: 6, .7: 7, 1: 8, 1.5: 12, 2: 12, 3: 15, 5: 27, None: 40}               # 学过的错几只
LOO = {.05: 50, .07: 37, .1: 26, .15: 21, .2: 20, .3: 17, .5: 13, .7: 13, 1: 13, 1.5: 14, 2: 14, 3: 18, 5: 31, None: 40}       # 留一只来考：用 loo_road 算好的，窄的几个要算两三分钟

# ---------- 尺寸一多，就没有附近了 ----------
MS = [0, 1, 2, 4, 8, 16, 30, 50, 100, 200, 300]                                                          # 添几个瞎编的尺寸
def junk(seed=1, m=300): r = rng(seed); return np.array([[gauss(r) for _ in range(m)] for _ in range(N)])
def crowd(J, ms=MS, k=5):                       # 每添几个尺寸：错几只，最近的比最远的
    D = sum((Z[:, j][:, None] - Z[:, j]) ** 2 for j in range(4)); o = []
    for m in range(max(ms) + 1):
        if m: D = D + (J[:, m - 1][:, None] - J[:, m - 1]) ** 2
        if m in ms:
            bad, q = 0, 0.
            for i in range(N): r = near(D[i]); r = r[r != i]; bad += vote(r, k)[0] != SP[i]; q += math.sqrt(D[i, r[0]] / D[i, r[-1]])
            o.append((int(bad), q / N, D.copy()))
    return o
side = lambda p, d: p ** (1 / d)                # 想圈住 p 这么多，每条边要圈多长
def dots(seed=1, n=100): r = rng(seed); return [np.array([[r() for _ in range(d)] for _ in range(n)]) for d in (1, 2, 3)]
inside = lambda q, p: int((abs(q - .5) <= side(p, q.shape[1]) / 2).all(1).sum())

if __name__ == '__main__':
    R, Q = orders(TWO), orders(RAW); O = orders(TWO, True)
    print(f'嘴长和体重，一格：{SD[BL]:.2f} 毫米、{SD[BM]:.0f} 克'); print('问几只 → 留一只来考错几只（学过的错几只）', {k: (wrong(R, k), wrong(O, k)) for k in (1, 3, 5, 9, 15, 31, 51, 101, 151, 201, 251)})
    print('  三种各认对几只：', {k: left(R, k) for k in (1, 5, 15, 151, 201, 251)}, '不统一单位', {k: wrong(Q, k) for k in (1, 5, 15, 51)}, left(Q, 5))
    q = (NEW - MU[[BL, BM]]) / SD[[BL, BM]]; r, s = near(far(TWO, q)), near(far(RAW, NEW))
    for n, w, A in (('统一单位', r, V), ('原来的单位', s, V)): print(f'  新来的 {NEW}，{n}，最近的 5 只：', [f'{"阿德利 帽带 金图".split()[SP[i]]} {A[i, BL]} 毫米 {A[i, BM]:.0f} 克' for i in w[:5]], '投票', {k: vote(w, k)[0] for k in (1, 5, 15, 51, 151)})
    F = orders(Z); print('四个尺寸一起用', {k: wrong(F, k) for k in (1, 5, 15)}, '不统一单位', {k: wrong(orders(V), k) for k in (5,)})
    A = np.column_stack([np.ones(N), X]); w = np.linalg.solve(A.T @ A, A.T @ Y); print('鳍长猜嘴厚：一条直线', w.round(4)); print('  窗口宽 3 毫米，各处的嘴厚和斜率', {x: local(x, 3.).round(3).tolist() for x in (180, 186, 192, 198, 205, 210, 216, 222, 228)})
    print('  留一只来考，一般差几毫米', {h: round(loo_h(h), 3) for h in HS})
    i = TWELVE; print('12 只', [(int(X[j]), float(Y[j]), int(SP[j])) for j in i]); x0 = np.array([.2])
    for k in ('dot', 'nine', 'bell'): a, m = dual(i, k); print(f'  {k}：a = {a.round(3).tolist()}，206 毫米处 {float((m + like(x0, U[i], k) @ a)[0]):.6f}，学过的差 {score(i, k)[0]:.2f}，没见过的差 {score(i, k)[1]:.2f}')
    for n, k in (('dot', 1), ('nine', 9)): w, m = primal(i, k); print(f'  零件的写法（{k + 1} 个 w）：206 毫米处 {float(m + (.2 ** np.arange(k + 1)) @ w):.6f}')
    for h in [None] + WS: r = road(h); print(f'帽带对另外两种，{"点积" if h is None else f"钟宽 {h} 格"}：错 {r["bad"]}，撑着路的 {r["sv"]}，b {r["b"]:.3f}，调了 {r["it"]} 遍' + (f'，留一只来考错 {loo_road(h)}' if h is None or h >= .5 else f'，留一只来考错 {LOO[h]}（算好的）'), flush=True)
    C = crowd(junk()); print('添几个瞎编的尺寸 → 错几只，最近比最远', {m: (c[0], round(c[1], 2)) for m, c in zip(MS, C)})
    print('圈住一成，每条边', {d: round(side(.1, d), 3) for d in (1, 2, 3, 5, 10, 20, 50, 100)}, '撒 100 个点，圈住', [[inside(q, .1) for q in dots(s)] for s in range(1, 8)])
