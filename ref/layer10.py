"""第10层 一群人投票 的参考实现（需要 NumPy）。页面 layer10-forest.html 里的数都和这里对得上。
python layer10.py         # 十几秒
python layer10.py all     # 轮流留一只来考的那几条线也重新算一遍，要几分钟"""
import json, math, os, sys
import numpy as np
from common import rng, pick, penguins

P = penguins(); V = np.array([p['v'] for p in P]); SP = np.array([p['sp'] for p in P]); N = len(P); ALL = np.arange(N); BM = V[:, 3]                    # 嘴长、嘴厚、鳍长、体重；0 阿德利 1 帽带 2 金图
BL, BD, FL = 0, 1, 2; ONE = np.eye(3)[SP]; W1 = BM[:, None]; A, C = [FL, BL], [FL, BD]          # 认品种用鳍长、嘴长，猜体重后半段用鳍长、嘴厚
SEED, B = 5, 100

# ---------- 一棵树：每刀两边各猜自己的平均，误差平方加起来最小；认品种就是猜三个 0 和 1 ----------
def cut(x, Y):                                  # 一个尺寸上，切在哪最好
    o = np.argsort(x, kind='stable'); x, c = x[o], np.cumsum(Y[o], 0); n = np.arange(1, len(x))[:, None]
    g = (c[:-1] ** 2 / n + (c[-1] - c[:-1]) ** 2 / (len(x) - n)).sum(1); g[x[1:] == x[:-1]] = -1
    if not len(g) or g.max() < 0: return -1., None
    k = int(g.argmax()); return float(g[k]), float((x[k] + x[k + 1]) / 2)
def full(X, Y, I, dims, r=None, mode=0):        # 切到底，左边先长。mode：0 每个尺寸都看，1 每一刀随便给一个，2 整棵树只给一个
    T, st, one = [], [(I, -1, 0)], [dims[int(r() * len(dims))]] if mode == 2 else None
    while st:
        J, up, s = st.pop(); i, y, b = len(T), Y[J], (-1., None, None); T.append([-1, -1, -1, 0., y.mean(0), J])               # 左枝、右枝、切哪个尺寸、切在哪、这一块的平均、这一块有谁
        if up >= 0: T[up][s] = i
        if (y == y[0]).all(): continue
        D = one or list(dims)
        if mode == 1: a = int(r() * len(D)); D = [D[a]] + D[:a] + D[a + 1:]                  # 给到的这个尺寸切不动，才看别的
        for j in D:
            g, t = cut(X[J, j], y)
            if t is not None and g > b[0]: b = (g, j, t)
            if mode == 1 and b[2] is not None: break
        if b[2] is None: continue
        T[i][2], T[i][3] = b[1], b[2]; m = X[J, b[1]] <= b[2]; st += [(J[~m], i, 1), (J[m], i, 0)]
    return T
def drop(T, x):
    i = 0
    while T[i][0] >= 0: i = T[i][0] if x[T[i][2]] <= T[i][3] else T[i][1]
    return i
ask = lambda T, X: np.array([T[drop(T, x)][4] for x in X])

# ---------- 并着来：每棵树发一份不一样的企鹅 ----------
def boot(b, s=SEED): r = rng(1000 * s + b); return np.array(sorted(int(r() * N) for _ in range(N))), r            # 放回去再抽，抽 342 次
def wood(Y, dims, mode=0, s=SEED):              # 一百棵树；G 是没学过它的树各猜多少，学过的空着
    O, G = [], np.full((B, N, Y.shape[1]), np.nan)
    for b in range(B): I, r = boot(b, s); T = full(V, Y, I, dims, r, mode); o = np.setdiff1d(ALL, I); G[b, o] = ask(T, V[o]); O.append(T)
    return O, G
most = lambda v: int(np.argmax(v))                                          # 一样多就听编号小的
def polls(G): ok = ~np.isnan(G[:, :, 0]); return np.where(ok, np.nan_to_num(G).argmax(2), -1)                   # 每棵树投给谁，-1 是学过它，不算
def alone(H): return float(np.mean([(h[h >= 0] != SP[h >= 0]).mean() for h in H]) * N)      # 平均一棵树错几只，折合成 342 只
def together(H): v = np.array([[(H[:, i] == c).sum() for c in range(3)] for i in range(N)]); return int((v.argmax(1) != SP).sum())
def voters(H, n):                               # 从没学过它的树里，随便请 n 棵来投票，342 只里平均错几只（一种一种得票数算过去，不靠抽样）
    a, b = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing='ij'); q = a + b <= n; a, b = a[q], b[q]; c = n - a - b; win = np.argmax([a, b, c], 0); f = np.cumsum([0.] + [math.log(k) for k in range(1, n + 1)]); w, e = f[n] - f[a] - f[b] - f[c], 0.
    for i in range(N):
        v = np.array([(H[:, i] == k).sum() for k in range(3)]); p = v / v.sum(); ok = (a * (p[0] == 0) + b * (p[1] == 0) + c * (p[2] == 0)) == 0; l = np.log(np.maximum(p, 1e-300)); e += float((np.exp(w + a * l[0] + b * l[1] + c * l[2]) * ok * (win != SP[i])).sum())
    return e
NS = [1, 3, 5, 7, 11, 15, 21, 31, 45, 65, 100]
def quarrel(O, m=40):                           # 随便两棵树，石板上有多少地方说法不一样
    X = np.zeros((64 * 57, 4)); X[:, FL] = np.repeat(np.linspace(170, 233, 64), 57); X[:, BL] = np.tile(np.linspace(32, 60, 57), 64); M = np.array([ask(T, X).argmax(1) for T in O[:m]]); return float(np.mean([(M[a] != M[b]).mean() for a in range(m) for b in range(a)]))
def tri(G):                                     # 勾股：单棵² = 平均以后² + 分歧²。每只企鹅的 (平均的偏差²，去掉凑巧的那点；各棵之间的方差)
    F = G[:, :, 0]; m = (~np.isnan(F)).sum(0); s = np.nanvar(F, 0, ddof=1); return (np.nanmean(F, 0) - BM) ** 2 - s / m, s
def legs(a, s, n): a, s = float(np.mean(a)), float(np.mean(s)); return math.sqrt(a + s), math.sqrt(max(0, a + s / n)), math.sqrt(s * (1 - 1 / n))                # n 棵平均：单棵、平均以后、分歧

# ---------- 串着来：后一棵专门补前面剩下的 ----------
def small(X, y, dims, cuts=3):                  # 只切几刀的小树，每次先切最划算的那块；返回 [左, 右, 尺寸, 切在哪, 平均, 有谁]
    def best(J):
        b = (0., None, None)
        for j in dims:
            g, t = cut(X[J, j], y[J][:, None])
            if t is not None: s = float(np.cumsum(y[J])[-1]); g -= s * s / len(J)
            if t is not None and g > b[0]: b = (g, j, t)
        return b
    T = [[-1, -1, -1, 0., 0., ALL[:len(y)]]]; Q = [best(T[0][5])]
    for _ in range(cuts):
        i, g = -1, 0.
        for q, t in enumerate(Q):
            if T[q][0] < 0 and t[1] is not None and t[0] > g: i, g = q, t[0]
        if i < 0: break
        J, (_, j, t) = T[i][5], Q[i]; m = X[J, j] <= t; T[i][:4] = [len(T), len(T) + 1, j, t]
        for K in (J[m], J[~m]): T.append([-1, -1, -1, 0., 0., K]); Q.append(best(K))
    for t in T: t[4] = float(np.cumsum(y[t[5]])[-1]) / len(t[5])
    return T
def boost(R, step, cuts=3, dims=C, X=V, y=BM, Xt=None):                 # 返回每一轮的树、每只还差多少、Xt 猜多少
    m = float(np.cumsum(y)[-1]) / len(y); f = np.full(len(y), m); O, E = [], [y - f]; g = None if Xt is None else np.full(len(Xt), m); H = []
    for _ in range(R):
        T = small(X, y - f, dims, cuts); O.append(T)
        for t in T:
            if t[0] < 0: f[t[5]] += step * t[4]
        E.append(y - f)
        if Xt is not None: g = g + step * np.array([T[drop(T, x)][4] for x in Xt]); H.append(g)
    return O, E, H
rms = lambda e: math.sqrt(float(np.mean(np.asarray(e) ** 2)))
def loo_boost(R, step, cuts=3): Q = np.array([[h[0] for h in boost(R, step, cuts, X=V[ALL != i], y=BM[ALL != i], Xt=V[[i]])[2]] for i in range(N)]); return [rms(q - BM) for q in Q.T]
ROUNDS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30, 40, 50, 70, 100, 140, 200, 300, 400, 600, 1000]; STEPS = (1, .3, .1)

# ---------- 盯着错的补：每棵只切一刀，判错的下一轮说话更响 ----------
Y2 = np.where(SP == 1, 1, -1)                   # 帽带对另外两种
def shrubs(cuts=1):                              # 只切一刀的树，并着种一百棵：没学过的各猜多少
    G = np.full((B, N, 1), np.nan)
    for b in range(B): I, _ = boot(b); T = small(V[I], BM[I], C, cuts); o = np.setdiff1d(ALL, I); G[b, o, 0] = [T[drop(T, V[q])][4] for q in o]
    return G
def loo_deep(): return rms([ask(full(V, W1, ALL[ALL != i], C), V[[i]])[0, 0] - BM[i] for i in range(N)])                  # 切到底的一棵，轮流留一只来考
def stump(X, y, w, dims=A):                     # 照着每只的分量，找错得最少的一刀：错多少、哪个尺寸、切在哪、哪边是帽带
    b = (9., None, None, 0)
    for j in dims:
        o = np.argsort(X[:, j], kind='stable'); x = X[o, j]; c = np.cumsum((w * (y > 0))[o]); d = np.cumsum((w * (y < 0))[o]); k = np.flatnonzero(x[1:] != x[:-1])
        for q in k:
            for s, e in ((1, c[q] + d[-1] - d[q]), (-1, d[q] + c[-1] - c[q])):                # s 是 1：超过的那边算帽带
                if e < b[0] - 1e-12: b = (float(e), j, float((x[q] + x[q + 1]) / 2), s)
    return b
say = lambda b, X: b[3] * np.where(X[:, b[1]] > b[2], 1, -1)
def ada(R, X=V, y=Y2, dims=A):                  # 每一轮：(错多少, 尺寸, 切在哪, 哪边, 说话多响)，和这一轮之前每只的分量
    w = np.full(len(y), 1 / len(y)); O, K = [], []
    for _ in range(R):
        b = stump(X, y, w, dims); a = .5 * math.log((1 - b[0]) / b[0]); O.append((*b, a)); K.append(w); w = w * np.exp(-a * y * say(b, X)); w = w / np.cumsum(w)[-1]
    return O, K + [w]
def total(O, X): return np.cumsum([b[4] * say(b, X) for b in O], 0)          # 前 1、2、3… 棵加起来的分
D = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'layer10_loo.json'), encoding='utf-8'))          # 轮流留一只来考，算好存着的：python layer10.py all 会重算
def loo_ada(R):
    E = np.zeros(R, int)
    for i in range(N): O, _ = ada(R, V[ALL != i], Y2[ALL != i]); E += (total(O, V[[i]])[:, 0] > 0) != (Y2[i] > 0)
    return E.tolist()

# ---------- 小实验 ----------
def jury(n, p, c=0.):                           # n 个人各答一遍，每人答对的机会 p，过半算数；c 是有几成的人照抄头一个人的
    def tail(q, k): return sum(math.comb(n - 1, i) * q ** i * (1 - q) ** (n - 1 - i) for i in range(max(0, k), n))             # 另外 n − 1 个人里至少 k 个对
    k = n // 2 + 1; return p * tail(c + (1 - c) * p, k - 1) + (1 - p) * tail((1 - c) * p, k)
def lines(b): I, _ = boot(b); x, y = V[I, FL], BM[I]; X = np.column_stack([np.ones(N), x - 200]); return np.linalg.solve(X.T @ X, X.T @ y), I          # 只用鳍长：抽一份，画一条直线
def fans():                                     # 一百条直线、一百棵只看鳍长的树：没学过的各猜多少
    L, T = np.full((B, N, 1), np.nan), []
    for b in range(B): w, I = lines(b); o = np.setdiff1d(ALL, I); L[b, o, 0] = w[0] + w[1] * (V[o, FL] - 200)
    return L, wood(W1, [FL])[1]

if __name__ == '__main__':
    I, _ = boot(0); n = np.bincount(I, minlength=N); T = full(V, ONE, I, A); o = np.flatnonzero(n == 0); print('第 1 份：抽到 0、1、2… 次的各几只', np.bincount(n).tolist(), f'一次没抽到的机会 {(1 - 1 / N) ** N:.4f}，平均 {N * (1 - 1 / N) ** N:.1f} 只；这棵树 {sum(t[0] < 0 for t in T)} 片叶子，没抽到的 {len(o)} 只错 {(ask(T, V[o]).argmax(1) != SP[o]).sum()} 只；一百份平均没抽到', np.mean([N - len(set(boot(b)[0])) for b in range(B)]))
    for m, s in enumerate(('两个尺寸都看', '每一刀随便给一个', '整棵树只给一个')): O, G = wood(ONE, A, m); H = polls(G); print(f'{s}：单棵错 {alone(H):.1f}，投票错 {together(H)}，两棵说法不一样的地方 {quarrel(O):.1%}，请几棵来投票', {k: round(voters(H, k), 1) for k in NS})
    for m in (0, 1): R = [(alone(polls(G)), together(polls(G))) for _, G in (wood(ONE, A, m, s) for s in range(1, 21))]; print('  换 20 组签，单棵、投票平均错', np.mean(R, 0).round(1), '投票最少最多', min(r[1] for r in R), max(r[1] for r in R))
    H = polls(wood(ONE, [BL, BD, FL, 3], 1)[1]); print('四个尺寸，每刀随便给一个：单棵', round(alone(H), 1), '投票', together(H))
    O, G = wood(W1, A); a, s = tri(G); print('猜体重，鳍长和嘴长：', {n: [round(v, 1) for v in legs(a, s, n)] for n in (1, 2, 4, 10, 100, 10 ** 9)}, '平均叶子', np.mean([sum(t[0] < 0 for t in T) for T in O]))
    O, E, _ = boost(1000, .3); print('串着补，鳍长和嘴厚，步子 0.3，学过的差', {k: round(rms(E[k])) for k in (0, 1, 2, 3, 5, 10, 18, 30, 100, 1000)}, '第一棵的刀', [(t[2], t[3]) for t in O[0] if t[0] >= 0], '各补多少', [round(t[4]) for t in O[0] if t[0] < 0])
    O, K = ada(200); F = total(O, V); print('盯着错的补：', [(('嘴长', '嘴厚', '鳍长')[j], t, s, round(e, 3), round(a, 2)) for e, j, t, s, a in O[:6]], '错几只', {k: int(((F[k - 1] > 0) != (Y2 > 0)).sum()) for k in (1, 2, 3, 4, 5, 10, 20, 30, 50, 100, 200)}, '指数罚款', {k: round(float(np.mean(np.exp(-Y2 * F[k - 1]))), 3) for k in (1, 3, 10, 30)})
    print('鳍长和嘴厚，单棵、平均以后、分歧：切到底', [round(v, 1) for v in legs(*tri(wood(W1, C)[1]), 100)], '每刀随便给一个', [round(v, 1) for v in legs(*tri(wood(W1, C, 1)[1]), 100)], '只切一刀', [round(v, 1) for v in legs(*tri(shrubs()), 100)], '切到底的一棵，留一只来考', round(loo_deep(), 1))
    print('轮流留一只来考，串着补：', {k: [round(v) for v in D[k]] for k in ('1', '0.3', '0.1')}, '只切一刀的', [round(v) for v in D['stump']], '盯着错的补，错几只', D['ada'])
    print('评审团', {(n, p, c): round(jury(n, p, c), 3) for n, p, c in ((1, .6, 0), (3, .6, 0), (11, .6, 0), (101, .6, 0), (101, .51, 0), (101, .4, 0), (101, .6, .5), (101, .6, 1))}); L, G = fans(); print('一百条直线', [round(v, 1) for v in legs(*tri(L), 100)], '一百棵只看鳍长的树', [round(v, 1) for v in legs(*tri(G), 100)])
    if sys.argv[1:] == ['all']:
        E = {}
        for s in STEPS: q = loo_boost(1000, s); E[str(s)] = [round(q[k - 1], 3) for k in ROUNDS]
        q = loo_boost(200, .3, 1); E['stump'] = [round(q[k - 1], 3) for k in ROUNDS if k <= 200]; E['ada'] = loo_ada(50); print('重新算的和存着的一样吗：', {k: E[k] == D[k] for k in D})
