"""第15层 分母算不动 的参考实现（需要 NumPy）。页面 layer15-walk.html 里的数都和这里对得上。
python layer15.py         # 二十来秒
python layer15.py --big   # 24 × 24 每块石板是白的机会，硬算一遍（两三分钟，3 GB 内存），和 layer15_exact.txt 对一对"""
import math, os, sys
import numpy as np
from common import rng
import layer14 as F14

# ---------- 一座只量得出高低、量不出总和的山 ----------
INF = float('inf')
def lone(t): return 32 * math.log(t) + 42 * math.log(1 - t) if 0 < t < 1 else -INF       # 第0层的硬币：信它公平（好比看过 12 正 12 反），又抛出 20 正 30 反
def ltwo(t):                                                                             # 抛了 100 次，80 次是同一面，忘了那一面是正是反
    if not 0 < t < 1: return -INF
    a = 80 * math.log(t) + 20 * math.log(1 - t); b = 20 * math.log(t) + 80 * math.log(1 - t); m = max(a, b); return m + math.log(math.exp(a - m) + math.exp(b - m))
HILL = {'one': lone, 'two': ltwo}

# ---------- 摸黑走：往旁边随便挑一处，高就去，低就按几成高掷骰子 ----------
def walk(kind, s, seed, t, n):                                                           # 返回每一步站在哪（第 0 个是出发点）、想去哪、去的机会、骰子
    L = HILL[kind]; r = rng(seed); l = L(t); X = [t]; U = []; A = []; V = []
    for _ in range(n):
        u = t + s * (2 * r() - 1); v = r(); q = L(u); a = 1. if q >= l else math.exp(q - l)
        if v < a: t, l = u, q
        X.append(t); U.append(u); A.append(a); V.append(v)
    return X, U, A, V
def went(X): return sum(a != b for a, b in zip(X, X[1:])) / (len(X) - 1)                   # 走成的比例
def sums(x): m = sum(x) / len(x); return m, math.sqrt(sum((v - m) ** 2 for v in x) / len(x))
def ess(x):                                                                              # 一步挨着一步的脚印，顶多少个各管各的样本
    x = np.asarray(x) - np.mean(x); n = len(x); f = np.fft.rfft(x, 2 * n); a = np.fft.irfft(f * np.conj(f))[:n]; a = a / a[0]; s = 1.
    for k in range(1, n // 2):
        g = a[2 * k - 1] + a[2 * k]
        if g < 0: break
        s += 2 * g
    return n / s
SEED, FROM, STEP = 346, .7, .2                                                           # 出发点、步子
SS = [.01, .02, .05, .1, .2, .3, .5, 1.]                                                  # 能挑的步子

# ---------- 拿一座简单的山去贴：m 在哪，w 多宽；分数用不着分母 ----------
TH = np.arange(1, 400) / 400
LB = {k: np.array([f(t) for t in TH]) for k, f in HILL.items()}
def bell(m, w): z = -.5 * ((TH - m) / w) ** 2; return z - math.log(np.exp(z).sum())        # 简单的山，取过对数，自己的总和好算
def score(kind, m, w): l = bell(m, w); return float((np.exp(l) * (LB[kind] - l)).sum()) / math.log(2)      # 比特
def total(kind): b = LB[kind]; return float(b.max() + math.log(np.exp(b - b.max()).sum())) / math.log(2)   # 分母的对数，比特：分数的顶
def back(kind, m, w): b = LB[kind] / math.log(2) - total(kind); return float((2. ** b * (b - bell(m, w) / math.log(2))).sum())      # 反过来的 KL：按真山站，用贴的山猜，多花几比特
def moment(kind): p = 2. ** (LB[kind] / math.log(2) - total(kind)); m = float((p * TH).sum()); return m, math.sqrt(float((p * (TH - m) ** 2).sum()))
def climb(kind, m, w):                                                                   # 左挪、右挪、变宽、变窄，哪样分数涨得多就走哪样；都不涨，步子减半
    out = [(m, w)]; s = score(kind, m, w); d = .08
    while d > .0004:
        c = [(score(kind, a, b), a, b) for a, b in ((m - d, w), (m + d, w), (m, w * math.exp(2 * d)), (m, w * math.exp(-2 * d))) if 0 < a < 1 and .008 < b < 1]; g = max(c, key=lambda q: q[0])
        if g[0] > s + 1e-12: s, m, w = g; out.append((m, w))
        else: d /= 2
    return out

# ---------- 脏企鹅：第14层那张 24 × 24 ----------
N = 24; Y = F14.dirty().ravel().tolist(); T = F14.BIG.ravel().tolist(); LW, LH = math.log(4), math.log(9)
NB = [[j for j, ok in ((i - N, i >= N), (i + N, i < N * N - N), (i - 1, i % N), (i + 1, i % N < N - 1)) if ok] for i in range(N * N)]
def odds(k, y): return 1 / (1 + math.exp(-(LW * k + LH * (2 * y - 1))))                    # 隔壁净多几票说白，相机拍到什么：它是白的机会
def gibbs(n, seed=SEED):                                                                 # 从拍到的那张出发，一块一块掷骰子，扫 n 遍；返回每遍扫完的样子
    r = rng(seed); x = Y[:]; out = [x[:]]
    for _ in range(n):
        for i in range(N * N): x[i] = 1 if r() < odds(sum(2 * x[j] - 1 for j in NB[i]), Y[i]) else 0
        out.append(x[:])
    return out
def wrong(p): return sum((v > .5) != (t == 1) for v, t in zip(p, T))
def unsure(p): return sum(.1 < v < .9 for v in p)                                         # 心里没底的：一成到九成
def far(p, q): return sum(abs(a - b) for a, b in zip(p, q)) / len(p)                       # 平均每块差多少
def share(X, a, b): return [sum(x[i] for x in X[a + 1:b + 1]) / (b - a) for i in range(N * N)]      # 第 a+1 到 b 遍里，每块有几成是白的
def field(m=None, tol=1e-6):                                                             # 平均场：每块只记几成白，按住别的调一块，扫到不动
    m = [odds(0, y) for y in Y] if m is None else list(m); out = [m[:]]
    while True:
        d = 0
        for i in range(N * N): v = odds(sum(2 * m[j] - 1 for j in NB[i]), Y[i]); d = max(d, abs(v - m[i])); m[i] = v
        out.append(m[:])
        if d < tol: return out
def bound(m):                                                                            # 平均场的分数：不超过分母的对数（自然对数）
    h = lambda p: 0. if p <= 0 or p >= 1 else -(p * math.log(p) + (1 - p) * math.log(1 - p))
    return LW * sum(m[i] * m[j] + (1 - m[i]) * (1 - m[j]) for i in range(N * N) for j in NB[i] if j > i) + LH * sum(p if y else 1 - p for p, y in zip(m, Y)) + sum(h(p) for p in m)
def tally(x): return LW * sum(x[i] == x[j] for i in range(N * N) for j in NB[i] if j > i) + LH * sum(a == b for a, b in zip(x, Y))
def cool(n, seed, cold=.15):                                                             # 慢慢降温：骰子越掷越硬，停在最像的那张附近
    r = rng(seed); x = Y[:]; out = [x[:]]
    for s in range(n):
        b = 1 / (1 - s / (n - 1) * (1 - cold))
        for i in range(N * N): x[i] = 1 if r() < 1 / (1 + math.exp(-b * (LW * sum(2 * x[j] - 1 for j in NB[i]) + LH * (2 * Y[i] - 1)))) else 0
        out.append(x[:])
    return out
LOGZ = 2525.337725560846                                                                 # 分母的自然对数，第14层一块一块消出来的
HERE = os.path.dirname(os.path.abspath(__file__))
def truth(): s = open(os.path.join(HERE, 'layer15_exact.txt'), encoding='utf-8').read().split(); return [int(v) / 10000 for v in s]       # 每块是白的机会，硬算的，四位小数

def exact(y, W=4., H=9.):                                                                # 硬算：从上往下消一遍，从下往上消一遍，每一行碰头
    n = len(y); keep = [None] * n; P = np.zeros((n, n))
    def down(y, hook):
        t = np.ones(1 << n); s = 0.
        for r in range(n):
            for c in range(n):
                v = t.reshape(1 << c, 2, -1); a, b = v[:, 0, :], v[:, 1, :]; o0, o1 = (1., H) if y[r, c] else (H, 1.)
                if r == 0: a *= o0; b *= o1
                else: d = (a * W + b) * o0; b *= W; b += a; b *= o1; v[:, 0, :] = d
                if c: q = t.reshape(1 << c - 1, 2, 2, -1); q[:, 0, 0, :] *= W; q[:, 1, 1, :] *= W
            m = t.max(); t /= m; s += math.log(m); hook(r, t)
        return s + math.log(t.sum())
    def own(r):
        e = np.ones(1)
        for c in range(n):
            e = (e[:, None] * np.array([1., H] if y[r, c] else [H, 1.]))
            if c: e = e.reshape(-1, 2, 2); e[:, 0, 0] *= W; e[:, 1, 1] *= W
            e = e.reshape(-1)
        return e
    def a(r, t): keep[r] = t.astype(np.float32)
    def b(r, t):
        q = n - 1 - r; w = keep[q] * t / own(q); z = w.sum(); keep[q] = None
        for c in range(n): P[q, c] = w.reshape(1 << c, 2, -1)[:, 1, :].sum() / z
    l = down(y, a); down(y[::-1], b); return P, l

# ---------- 撒点 ----------
def rain(n, d, seed=SEED):                                                               # 往边长 2 的方盒子里撒 n 滴，落在半径 1 的球里的是哪些
    r = rng(seed); return [sum((2 * r() - 1) ** 2 for _ in range(d)) <= 1 for _ in range(n)]
def ball(d): return math.pi ** (d / 2) / math.gamma(d / 2 + 1) / 2 ** d                    # 球占盒子几成

if __name__ == '__main__':
    f = lambda a, d=3: [round(float(v), d) for v in a]
    if '--big' in sys.argv:
        k = 0xC8CC; P, l = exact(np.array([int(c) for c in f'{k:016b}']).reshape(4, 4)); Q = F14.pic(k, 4); print('4 × 4 和全列一遍差', abs(P.ravel() - np.array(Q['one'])).max(), l - Q['logz'])
        P, l = exact(F14.dirty()); s = [int(round(v * 10000)) for v in P.ravel()]; print('分母的对数', l, LOGZ); p = os.path.join(HERE, 'layer15_exact.txt')
        if not os.path.exists(p): open(p, 'w', encoding='utf-8').write('\n'.join(' '.join(map(str, s[i:i + 24])) for i in range(0, 576, 24)) + '\n')
        print('和存着的差', max(abs(a / 10000 - b) for a, b in zip(s, truth()))); sys.exit()
    X, U, A, V = walk('one', STEP, SEED, FROM, 100000); print('头几步', [(round(X[i], 3), round(U[i], 3), round(A[i], 3), round(V[i], 3), '去' if X[i + 1] != X[i] else '不去') for i in range(9)])
    for n in (100, 1000, 10000, 100000): print('  走', n, '步，扔掉头 50 步：平均、散开', f(sums(X[51:n + 1]), 4))
    print('  直接算', 33 / 76, math.sqrt(33 * 43 / 76 ** 2 / 77), '走成', went(X), '到过的格子', len({int(v * 100) for v in X})); D = [b for a, b in zip(X, X[1:]) if a != b]; print('  不记原地的脚印：平均、散开', f(sums(D), 4))
    for s in SS: W = [walk('one', s, SEED + k, FROM, 100000)[0] for k in range(5)]; print('步子', s, '走成', f([went(w) for w in W]), '顶几个', [round(ess(w[1001:])) for w in W], '平均', round(np.mean([ess(w[1001:]) for w in W])))
    for s in (.1, .3, .7):
        for k, t in ((SEED, .2), (SEED + 1, .8)): W = walk('two', s, k, t, 100000)[0]; side = [v > .5 for v in W]; print('两座山，步子', s, '从', t, '出发：翻过去', sum(a != b for a, b in zip(side, side[1:])), '次，右边占', round(sum(side[1:]) / 100000, 4), '走成', round(went(W), 3), '平均散开', f(sums(W[51:]), 4))
    for k, m, w in (('one', .6, .12), ('two', .4, .12)): P = climb(k, m, w); s = score(k, *P[-1]); print(k, '爬了', len(P) - 1, '步，停在', f(P[-1], 4), '分数', round(s, 4), '顶', round(total(k), 4), '还差', round(total(k) - s, 4), '比特')
    a, b = moment('two'); print('反过来贴，配平均和散开', f((a, b), 4), '多花', round(back('two', a, b), 4), '比特；钻进一座的反着算', round(back('two', *climb('two', .4, .12)[-1]), 2), '横跨的正着算', round(total('two') - score('two', a, b), 3))
    G = gibbs(1100); E = truth(); print('每遍扫完错几格', [wrong(G[k]) for k in range(11)], '后 1,000 遍平均错', round(sum(wrong(g) for g in G[101:]) / 1000, 1)); print('真的：没底的', unsure(E), '错', wrong(E))
    for n in (10, 30, 100, 300, 1000): p = share(G, 100, 100 + n); print('  数', n, '遍：平均差', round(far(p, E), 4), '错', wrong(p), '没底的', unsure(p))
    H = field(); print('平均场扫了', len(H) - 1, '遍，每遍的分数', f([bound(m) for m in H[:9]], 2), '最后', round(bound(H[-1]), 4), '顶', LOGZ, '差几比特', round((LOGZ - bound(H[-1])) / math.log(2), 2)); print('  错', wrong(H[-1]), '没底的', unsure(H[-1]), '平均差', round(far(H[-1], E), 4), '第几遍的差', f([far(m, E) for m in H[:12]], 4), '差得最远的', max(abs(a - b) for a, b in zip(H[-1], E)))
    W = field([.999] * 576); print('  从全白出发：扫了', len(W) - 1, '遍，分数', round(bound(W[-1]), 2), '错', wrong(W[-1])); C = cool(100, SEED); print('降温 100 遍：得分', round(tally(C[-1]), 3), '错', wrong(C[-1]), '最小割的得分', round(tally(F14.cut(np.array(Y).reshape(24, 24), 4).ravel().tolist()), 3))
    for d in (2, 3, 5, 10): h = rain(30000, d); print(d, '维，三万滴落进', sum(h), '真的占', ball(d), '头 100、1,000、10,000 滴', [sum(h[:n]) for n in (100, 1000, 10000)])
    h = rain(30000, 2); print('π 约', [round(4 * sum(h[:n]) / n, 4) for n in (100, 1000, 10000, 30000)], '误差一般（百分之几）', [round(100 * math.sqrt((4 / math.pi - 1) / n), 2) for n in (100, 1000, 10000, 30000)])
