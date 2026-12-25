"""第17层 一整条曲线 的参考实现（需要 NumPy）。页面 layer17-curve.html 里的数都和这里对得上。
python layer17.py    # 半分钟左右"""
import math
import numpy as np
from common import rng, gauss, pick
from layer2 import X as FLIP, Y as MASS, N, draw, BATCH, RUNS, errs
from layer3 import curve

# ---------- 两处有多像：四种说法，都在 0 到 1 上下 ----------
def like(a, b, kind='bell', w=8.):                       # 钟形；尖顶；每 28 米转一圈；点积
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float); d = a - b
    if kind == 'bell': return np.exp(-d * d / (2 * w * w))
    if kind == 'sharp': return np.exp(-abs(d) / (2 * w))
    if kind == 'cycle': return np.exp(-2 * np.sin(math.pi * d / 28) ** 2 / 1.44)
    return (1 + (a - 30) / 18 * ((b - 30) / 18)) / 2

# ---------- 第一行：每只企鹅一个分量 a，一步解出来 ----------
def solve(X, y, x, lam, high, kind='bell', w=8.):        # X、y：企鹅站在哪、看见多少；lam：看得多不准；high：一般偏多远。返回 a、每处的均值、每处上下多少、分母的对数
    X = np.asarray(X, float); y = np.asarray(y, float); n = len(X); d = np.array([like([v], [v], kind, w)[0, 0] for v in x])
    if not n: return np.zeros(0), np.zeros(len(x)), high * np.sqrt(d), 0.
    A = like(X, X, kind, w) + lam * np.eye(n); k = like(x, X, kind, w); a = np.linalg.solve(A, y)
    L = np.linalg.cholesky(A); u = np.linalg.solve(L, k.T); v = d - (u * u).sum(0)
    return a, k @ a, high * np.sqrt(np.maximum(v, 0)), float(-(y @ a) / (2 * high ** 2) - np.log(np.diag(L)).sum() - n * math.log(high) - n / 2 * math.log(2 * math.pi))

# ---------- 雪地里的一条路：六十一处，每处一个数 ----------
G = np.arange(61.); HIGH, WIDE, OFF = 4., 8., .3; LAM = (OFF / HIGH) ** 2; ROAD, POUR = 1636, 20
FOUR = [20, 52, 31, 8]; EIGHT = FOUR + [5, 23, 35, 48]
def tenth(v): return math.floor(v * 10 + .5) / 10         # 看到的只记到小数点后一位
def root(w=WIDE, kind='bell'): return np.linalg.cholesky(like(G, G, kind, w) + 1e-6 * np.eye(61))        # 一排数一起晃，就靠它：4 * root() @ 六十一个骰子
def road(seed=ROAD):                                     # 真的路；企鹅在每一处会看见多少
    r = rng(seed); p = HIGH * root() @ [gauss(r) for _ in G]; return p, np.array([tenth(v + OFF * gauss(r)) for v in p])
P, Y = road()
def see(X, kind='bell', w=WIDE, lam=LAM, y=None, x=G): return solve(X, Y[X] if y is None else y, x, lam, HIGH, kind, w)
def inside(m, s): return float((abs(P - m) < 1.96 * s).mean())        # 真的路有几成在带子里
def rms(a): return math.sqrt(float(np.mean(np.square(a))))
BLUR = np.linspace(-24, 24, 241)
def two(d, y=None, at=8):                                # 两处隔 d 米，看了第一处，第二处多半在哪、上下多少：第二行在格子上乘一遍，第一行直接解
    y = Y[at] if y is None else y; c = math.exp(-d * d / 128); a, b = BLUR[:, None], BLUR; q = np.exp(-(a * a - 2 * c * a * b + b * b) / (2 * HIGH ** 2 * (1 - c * c))) * np.exp(-(a - y) ** 2 / (2 * OFF ** 2)); q = q / q.sum()
    m = float((q * b).sum()); s = math.sqrt(float((q * b * b).sum()) - m * m); f = c / (1 + LAM); return m, s, f * y, HIGH * math.sqrt(1 - c * f), c

# ---------- 三个数：传话，还是两只都告诉中间那只 ----------
def trio(kind, c):                                       # 两两一起变的程度；倒过来
    g = c / math.sqrt(2); S = np.array([[1, c, c * c], [c, 1, c], [c * c, c, 1]] if kind == 'chain' else [[1, g, 0], [g, 1, g], [0, g, 1]]); return S, np.linalg.inv(S)
def left(J, i=0, k=2): return -J[i, k] / math.sqrt(J[i, i] * J[k, k])       # 别的都知道了，这两个还剩多少牵连
def drops(kind, c, n, seed):                              # 传 n 回话，每回三个数
    r = rng(seed); g = c / math.sqrt(2); t = HIGH * math.sqrt(1 - c * c); o = []
    for _ in range(n):
        a = HIGH * gauss(r)
        if kind == 'chain': b = c * a + t * gauss(r); o.append((a, b, c * b + t * gauss(r)))
        else: q = HIGH * gauss(r); o.append((a, g * (a + q) + t * gauss(r), q))
    return np.array(o)
def tie(D): return float(np.corrcoef(D[:, 0], D[:, 2])[0, 1])
def slab(D, v, h=.8): return D[abs(D[:, 1] - v) < h]
DROP, DOTS = 65, 500

# ---------- 第二行：撒两万条曲线，不从企鹅脚下过的就信得轻 ----------
def pour(X=FOUR, n=20000, seed=POUR):                     # 每来一只：还剩几条（都差不到半米），信得最重的顶几条，平均出来的曲线、宽度
    r = rng(seed); F = HIGH * np.array([[gauss(r) for _ in range(61)] for _ in range(n)]) @ root().T; ok = np.ones(n, bool); l = np.zeros(n); o = []
    for x in X: e = F[:, x] - Y[x]; ok &= abs(e) < .5; l = l - e * e / (2 * OFF ** 2); b = np.exp(l - l.max()); b = b / b.sum(); m = b @ F; o.append((np.flatnonzero(ok), 1 / float((b * b).sum()), m, np.sqrt(b @ (F - m) ** 2)))
    return o, F

# ---------- 钟多宽，也当成一个没把握的数；下一只派去哪 ----------
WS = list(range(1, 31))
def vote(X=EIGHT): l = np.array([see(X, w=w)[3] for w in WS]); b = np.exp(l - l.max()); return b / b.sum(), l
def widest(n, X=()):                                     # 每次都去最宽的地方；一样宽就去靠前的，一只都没有就去中间
    X = list(X)
    while len(X) < n: X.append(int(np.argmax(see(X)[2].round(9))) if X else 30)
    return X
def random_send(n, seed): return pick(rng(seed), 61, n)

# ---------- 真企鹅：鳍长猜体重，还是第2层那 12 只 ----------
MM = np.arange(168., 237.); SELF = 400.                    # 一只企鹅自己胖瘦差多少，当作已知
TW = sorted(draw(rng(BATCH), 12), key=lambda j: (FLIP[j], j)); PW, PH = [3, 5, 8, 12, 18, 27, 40, 60, 90], [300, 500, 800, 1200, 2000, 3000]
def fat(i, w, high, self=SELF, x=MM): i = list(i); m = float(MASS[i].mean()); a, f, s, l = solve(FLIP[i], MASS[i] - m, x, (self / high) ** 2, high, 'bell', w); return m + f, s, l, a, m
def exam(i, w, high, self=SELF):                          # 没见过的一般差多少；浅带子盖住几成；分母；学过的差多少
    m, s, l, _, _ = fat(i, w, high, self, FLIP); o = np.ones(N, bool); o[list(i)] = False; e = MASS - m; return rms(e[o]), float((abs(e[o]) < 1.96 * np.sqrt(s[o] ** 2 + self ** 2)).mean()), l, rms(e[~o])
def pickone(i): return max(((exam(i, w, h)[2], w, h) for w in PW for h in PH), key=lambda q: q[0])[1:]

if __name__ == '__main__':
    f = lambda a, d=2: [round(float(v), d) for v in np.ravel(a)]
    print('路，每隔 4 米', f(P[::4], 1)); print('  企鹅看见', {x: float(Y[x]) for x in EIGHT}, '真的', {x: round(float(P[x]), 1) for x in EIGHT})
    for d in (1, 2, 4, 8, 12, 16, 20, 30): m, s, m1, s1, c = two(d); print(f'  8 米处看见 {Y[8]}，隔 {d} 米：像 {c:.3f}；第二行 {m:.4f} 上下 {s:.4f}；第一行 {m1:.4f} 上下 {s1:.4f}；真的 {P[8 + d]:.1f}')
    for k in ('chain', 'meet'): S, J = trio(k, .8); D = drops(k, .8, DOTS, DROP); q = slab(D, 3); print(k, '一起变', f(S[0]), '倒过来', f(J), '角上', J[0, 2], '还剩', round(left(J), 3), '点：全部', round(tie(D), 3), f'切片 {len(q)} 个', round(tie(q), 3))
    for k, w in (('bell', 8.), ('sharp', 8.), ('cycle', 8.), ('line', 8.)): a, m, s, l = see(FOUR, k, w); print(f'四只，{k}：a', f(a), f'盖住 {inside(m, s):.3f}，差 {rms(m - P):.2f}，最宽 {1.96 * s.max():.2f}，平均宽 {1.96 * s.mean():.2f}，分母 {l:.2f}，40 米处 {m[40]:.2f} 上下 {1.96 * s[40]:.2f}')
    J = np.linalg.inv(like(G[::3], G[::3], 'sharp')); print('  尖顶的墙倒过来，三条斜线以外最大', abs(J - np.triu(np.tril(J, 1), -1)).max())
    O, F = pour(); print('撒两万条，离每只都不到半米的', [len(o[0]) for o in O], '顶几条', f([o[1] for o in O], 1), '平均那条和解出来的差', f([rms(o[2] - see(FOUR[:k + 1])[1]) for k, o in enumerate(O)]), '宽度差', f([rms(o[3] - see(FOUR[:k + 1])[2]) for k, o in enumerate(O)]))
    b, l = vote(); print('钟多宽：把握', {w: round(float(v), 4) for w, v in zip(WS, b) if v > 5e-4}, '最高', WS[int(b.argmax())]); print('  盖住、差、最宽', {w: (round(inside(*see(EIGHT, w=w)[1:3]), 3), round(rms(see(EIGHT, w=w)[1] - P), 2), round(1.96 * float(see(EIGHT, w=w)[2].max()), 2)) for w in (1, 1.5, 2, 4, 6, 8, 10, 12, 15, 20, 30)}, '分母 1.5、8、30：', f([see(EIGHT, w=w)[3] for w in (1.5, 8, 30)]))
    Q = widest(12); print('每次去最宽的：', Q); print('  最宽、平均宽、盖住、差', [f([1.96 * see(Q[:n])[2].max(), 1.96 * see(Q[:n])[2].mean(), inside(*see(Q[:n])[1:3]), rms(see(Q[:n])[1] - P)]) for n in range(1, 13)])
    R = np.array([[[1.96 * s.max(), 1.96 * s.mean()] for s in (see(random_send(12, 500 + k)[:n])[2] for n in range(1, 13))] for k in range(500)]).mean(0); print('  随便派 500 回，最宽', f(R[:, 0]), '平均宽', f(R[:, 1]))
    w, h = pickone(TW); print('真企鹅', [(int(FLIP[j]), int(MASS[j])) for j in TW], '平均', round(float(MASS[TW].mean()), 1), '分母挑中', w, h, '没见过的差、盖住、分母、学过的差', f(exam(TW, w, h), 3)); print('  直线', f(errs(TW, 1)[:2]), '九次拴住', f(curve(TW, 1)[2:]))
    m, s, _, _, _ = fat(TW, w, h); print('  平均多重：', {int(x): (round(float(m[int(x - 168)])), round(1.96 * float(s[int(x - 168)]))) for x in (170, 180, 190, 200, 205, 215, 225, 235)})
    for e in (400, 200, 100, 50, 20, 10, 5, 2): print('  钟宽 12、起伏 800，自己差', e, f(exam(TW, 12, 800, e), 3))
    r = rng(RUNS); T = [draw(r, 12) for _ in range(300)]; q = np.array([(lambda j, c: (*exam(j, *c)[:2], errs(j, 1)[1], *c))(j, pickone(j)) for j in T]); print('  换 300 批，中间那批：不挑形状', round(float(np.median(q[:, 0]))), '直线', round(float(np.median(q[:, 2]))), '浅带子平均盖住', round(float(q[:, 1].mean()), 3))
