"""第11层 少留几个方向 的参考实现（需要 NumPy）。页面 layer11-shadow.html 里的数都和这里对得上。
python layer11.py         # 十几秒"""
import math, os
import numpy as np
from common import rng, gauss, penguins

P = penguins(); V = np.array([p['v'] for p in P]); SP = np.array([p['sp'] for p in P]); N = len(P)          # 嘴长、嘴厚、鳍长、体重；0 阿德利 1 帽带 2 金图
Z = (V - V.mean(0)) / V.std(0)                  # 统一单位：比平均多几个标准差
BL, BD, FL, BM = 0, 1, 2, 3
TWO, TRI = [FL, BM], [FL, BL, BD]               # 先看两个尺寸，再看三个，最后四个一起

# ---------- 找方向 ----------
def axes(S):                                    # 对称的 S：每个方向铺得多开（大的在前）、方向本身。每个方向里绝对值最大的那个数取正
    w, U = np.linalg.eigh(S); w, U = w[::-1], U[:, ::-1]
    return w, U * np.sign(U[np.abs(U).argmax(0), range(len(w))])
def cov(X): C = X - X.mean(0); return C.T @ C / len(X)
def keep2(a): r = cov(Z[:, TWO])[0, 1]; return (1 + r * math.sin(2 * a)) / 2                     # 两个尺寸，线的角度是 a（弧度），铺开的留住几成
def pull(S, v, n):                              # 大家一起拉：每只的影子乘上它站的地方，加起来，就是 S @ v
    H = [np.array(v, float) / np.linalg.norm(v)]
    for _ in range(n): u = S @ H[-1]; H.append(u / np.linalg.norm(u))
    return H
def off(v, u): return math.degrees(math.acos(min(1, abs(float(np.dot(v, u))))))                      # 还差几度

# ---------- 认不认得出：问最近的 5 只，轮流留一只来考；平票时，谁的人离得最近就听谁的 ----------
def near(T, y=SP, k=5):                         # 返回认错的那几只。远近只算到小数后 9 位，一样远的听编号小的
    D = np.round(((T[:, None] - T) ** 2).sum(-1), 9); np.fill_diagonal(D, np.inf); R = np.argsort(D, 1, kind='stable')[:, :k]; bad = []
    for i in range(len(y)):
        c = np.bincount(y[R[i]], minlength=y.max() + 1)
        if next(y[j] for j in R[i] if c[y[j]] == c.max()) != y[i]: bad.append(i)
    return bad
def first(T, y):                                # 只问最近的 1 个，错几个（数字用）
    G = (T ** 2).sum(1); D = G[:, None] + G - 2 * T @ T.T; np.fill_diagonal(D, np.inf); return int((y[D.argmin(1)] != y).sum())

# ---------- 转灯：p 是翻多少，q 是绕自己转多少，返回灯照过去的方向（在三个尺寸里） ----------
def lamp(p, q): p, q = math.radians(p), math.radians(q); return np.array([math.sin(p) * math.sin(q), math.sin(p) * math.cos(q), math.cos(p)])
def shade(l): a = np.cross(l, [0, 0, 1.]); a = a / np.linalg.norm(a); return np.c_[a, np.cross(l, a)]                    # 影子落在石板上的两个方向

# ---------- 手写数字：1,797 张，8 × 8 格 ----------
def digits():
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'digits.txt'); L = open(f, encoding='utf-8').read().split()
    return np.array([[int(c, 17) for c in s[1:]] for s in L], float), np.array([int(s[0]) for s in L])

# ---------- 卷起来的路：沿着路走了 s，横着站在 h ----------
RN, RS, PA, PB = 500, 2, 254, 9                  # 500 个点；A 和 B 是第几个
def roll(n=RN, seed=RS):
    r = rng(seed); t, h = np.array([(math.pi * (1 + 2.5 * r()), 20 * r()) for _ in range(n)]).T
    L = lambda t: (t * np.sqrt(1 + t * t) + np.arcsinh(t)) / 2                   # 从卷心走到 t，路有多长
    return np.c_[t * np.cos(t), t * np.sin(t), h], L(t) - L(math.pi), h
def hold(X, k):                                 # 每个点和最近的 k 个牵手，两头有一头牵了就算
    D = np.sqrt(((X[:, None] - X) ** 2).sum(-1)); R = np.argsort(D, 1, kind='stable')[:, 1:k + 1]; W = np.full(D.shape, np.inf); i = np.arange(len(X))[:, None]
    W[i, R] = D[i, R]; W = np.minimum(W, W.T); np.fill_diagonal(W, 0); return D, W
def walk(W):                                    # 两两之间，牵着手走，最近的路有多长
    G = W.copy()
    for m in range(len(G)): G = np.minimum(G, G[:, m:m + 1] + G[m])
    return G
def lay(G):                                     # 照着两两之间的远近，摆到一张平面上
    J = -G ** 2 / 2; J = J - J.mean(0) - J.mean(1)[:, None] + J.mean(); w, U = np.linalg.eigh(J); return U[:, [-1, -2]] * np.sqrt(w[[-1, -2]])
def same(a, b): return abs(float(np.corrcoef(a, b)[0, 1]))

# ---------- 只管邻居（t-SNE） ----------
def friends(X, perp):                           # 每张图把谁当邻居：钟形，宽窄自己调，调到差不多有 perp 个邻居
    n = len(X); D = ((X[:, None] - X) ** 2).sum(-1); Q = np.zeros((n, n)); H = math.log(perp)
    for i in range(n):
        d = np.delete(D[i], i); lo, hi, b = 0., math.inf, 1 / d.mean()
        for _ in range(50):
            p = np.exp(-d * b); s = p.sum()
            if math.log(s) + b * (d * p).sum() / s > H: lo = b; b = b * 2 if hi == math.inf else (b + hi) / 2
            else: hi = b; b = (b + lo) / 2
        p = np.exp(-d * b); Q[i, np.arange(n) != i] = p / p.sum()
    return (Q + Q.T) / (2 * n)
def start(X, seed=0):                           # 从哪摆起：0 是照主成分摆，别的是随便撒
    if not seed: T = (X - X.mean(0)) @ axes(cov(X))[1][:, :2]; return T / T.std() * .01
    r = rng(seed); return np.array([[gauss(r), gauss(r)] for _ in X]) * .01
def tsne(P, Y, T, lr=100):
    M = np.zeros_like(Y)
    for _ in range(T):
        W = 1 / (1 + ((Y[:, None] - Y) ** 2).sum(-1)); np.fill_diagonal(W, 0); F = (P - W / W.sum()) * W
        M = .8 * M - lr * 4 * (F.sum(1)[:, None] * Y - F @ Y); Y = Y + M; Y = Y - Y.mean(0)
    return Y

# ---------- 一张会贴上去的网（自组织映射） ----------
GN = 8
def net(X, T, pull=True, seed=1):
    r = rng(seed); g = np.array([(i % GN, i // GN) for i in range(GN * GN)], float); W = (g - (GN - 1) / 2) * .12
    for t in range(T):
        u = t / 3000; R, a = 4 * .15 ** u, .5 * .06 ** u; x = X[int(r() * len(X))]; w = int(((W - x) ** 2).sum(1).argmin()); d = ((g - g[w]) ** 2).sum(1)
        W = W + (a * (np.exp(-d / (2 * R * R)) if pull else (d == 0)))[:, None] * (x - W)
    return W
def idle(X, W): return GN * GN - len(set(((X[:, None] - W) ** 2).sum(-1).argmin(1)))                      # 几个结没人管
def gap(X, W): return float(np.sqrt(((X[:, None] - W) ** 2).sum(-1)).min(1).mean())                    # 每只离最近的结多远，取平均
def cross(W):                                   # 网线打了几个叉
    E = [(i, i + 1) for i in range(GN * GN) if i % GN < GN - 1] + [(i, i + GN) for i in range(GN * GN - GN)]; o = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]); n = 0
    for i, (a, b) in enumerate(E):
        for c, d in E[i + 1:]:
            if len({a, b, c, d}) == 4: A, B, C, D = W[a], W[b], W[c], W[d]; n += o(A, B, C) * o(A, B, D) < 0 and o(C, D, A) * o(C, D, B) < 0
    return n

if __name__ == '__main__':
    np.set_printoptions(precision=4, suppress=True, linewidth=160)
    S2 = cov(Z[:, TWO]); w2, U2 = axes(S2); print('两个尺寸：一起长的程度', S2[0, 1], '最好的方向', U2[:, 0], '留住', w2[0] / 2)
    for d in (0, 20, 45, 90, 135): print(f'   线斜着 {d} 度，留住 {keep2(math.radians(d)):.4f}')
    a = math.radians(-38); print('大家一起拉，每次还差几度', [round(off(v, U2[:, 0]), 2) for v in pull(S2, [math.cos(a), math.sin(a)], 5)])
    X3 = Z[:, TRI]; S3 = cov(X3); w3, U3 = axes(S3); print('三个尺寸：各铺开', w3 / 3, '留两个', w3[:2].sum() / 3, '错', len(near(X3 @ U3[:, :2])), '三个都留 错', len(near(X3))); print(U3.T)
    for n, p, q in (('铺得最开', 65.6, 124.4), ('缩成一团', 59.2, -129.9), ('认得最清', 50, 55)): l = lamp(p, q); print('   ', n, l, '留住', 1 - l @ S3 @ l / 3, '错', len(near(X3 @ shade(l))))
    S4 = cov(Z); w4, U4 = axes(S4); T4 = Z @ U4; print('四个尺寸：各铺开', w4 / 4, '累计', np.cumsum(w4) / 4); print(U4)
    print('留下哪几个，342 只错几只', {k: len(near(T4[:, [int(c) - 1 for c in k]])) for k in ('1', '12', '13', '14', '123', '1234')})
    B = T4[:, :2] @ U4[:, :2].T; print('两个数猜回四个尺寸，一般差', np.sqrt((((B - Z) * V.std(0)) ** 2).mean(0)))
    wr, Ur = axes(cov(V)); print('不统一单位', wr / wr.sum(), Ur[:, 0], '留前 1、2、3、4 个 错', [len(near((V - V.mean(0)) @ Ur[:, :m])) for m in (1, 2, 3, 4)])
    X, y = digits(); w, U = axes(cov(X)); T = (X - X.mean(0)) @ U; print('手写数字', X.shape, '留住', {k: round(float(w[:k].sum() / w.sum() * 100), 1) for k in (1, 2, 3, 5, 10, 20, 30)})
    print('   只问最像的一张，1,797 张错几张', {k: first(T[:, :k], y) for k in (1, 2, 3, 5, 8, 10, 15, 20, 30, 64)})
    R, s, h = roll(); c = R - R.mean(0); wq, Uq = axes(cov(R)); print('卷起来的路，长', s.max(), '拍扁留住', wq[:2].sum() / wq.sum(), 'A 到 B 直着', float(np.linalg.norm(R[PA] - R[PB])), '真的路', math.hypot(s[PB] - s[PA], h[PB] - h[PA]))
    for k in (4, 5, 6, 8, 10, 12, 15, 20, 30):
        D, W = hold(R, k); G = walk(W); i, j = np.nonzero(np.triu(np.isfinite(W), 1)); bad = int((np.abs(s[i] - s[j]) > 2.5 * D[i, j]).sum()); print(f'   {k} 个邻居：{len(i)} 双手，{bad} 双伸过了夹层，A 到 B 走 {G[PA, PB]:.2f}', end='')
        if np.isfinite(G).all(): A = lay(G); print(f'，摊开以后和真的路对得上 {same(A[:, 0], s):.3f}、{same(A[:, 1], h):.3f}')
        else: print(f'，路断了，从 A 能走到 {np.isfinite(G[PA]).sum()} 个点')
    X, y = X[:500], y[:500]; print('前 500 张：全部 64 个数 错', first(X, y), '主成分两个数 错', first((X - X.mean(0)) @ axes(cov(X))[1][:, :2], y), '只和 10 个邻居牵手再摊平，两个数 错', first(lay(walk(hold(X, 10)[1])), y))
    for perp in (5, 30, 100):
        F = friends(X, perp); print(f'   只管 {perp} 个邻居，走 200 步 错', [first(tsne(F, start(X, sd), 200), y) for sd in (0, 1, 2)])
    XS = Z[:, [FL, BL]]
    for pl in (True, False): W = net(XS, 3000, pl); print('网', '拉着邻居' if pl else '只动自己', '每只离最近的结', round(gap(XS, W), 3), '打叉', cross(W), '没人管的结', idle(XS, W))
