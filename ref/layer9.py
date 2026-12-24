"""第9层 一刀一刀切 的参考实现（需要 NumPy）。页面 layer9-tree.html 里的数都和这里对得上。
python layer9.py"""
import csv, math, os
import numpy as np
from common import rng, pick, penguins

P = penguins(); V = np.array([p['v'] for p in P]); SP = np.array([p['sp'] for p in P]); N = len(P); ALL = np.arange(N)       # 嘴长、嘴厚、鳍长、体重；0 阿德利 1 帽带 2 金图
BL, BD, FL, BM = 0, 1, 2, 3; NAMES = ['嘴长', '嘴厚', '鳍长', '体重']; TWO, FOUR = [FL, BL], [BL, BD, FL, BM]
_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'penguins.csv')
ISL = np.array([dict(Torgersen=0, Biscoe=1, Dream=2)[r['island']] for r in csv.DictReader(open(_f, encoding='utf-8')) if r['body_mass_g'] != 'NA'])       # 0 托格森岛 1 比斯科岛 2 梦岛

def mess(n):                                    # 有多乱：平均要问几个是非题，单位是比特
    s = sum(n); h = 0.
    for c in n:
        if c: h -= c / s * math.log2(c / s)
    return h
count = lambda y, k=3: [int((y == c).sum()) for c in range(k)]

# ---------- 找刀：每个尺寸、每两只中间都试一刀 ----------
def cuts(x, y, k=3):                            # 切在哪，这一块一共省几比特
    o = np.argsort(x, kind='stable'); x, y = x[o], y[o]; n, L, T, G = count(y, k), [0] * k, [], []; tot = len(y) * mess(n)
    for i in range(len(x) - 1):
        L[y[i]] += 1
        if x[i] == x[i + 1]: continue
        T.append((x[i] + x[i + 1]) / 2); G.append(tot - (i + 1) * mess(L) - (len(x) - i - 1) * mess([a - b for a, b in zip(n, L)]))
    return T, G
def drops(x, y):                                # 猜数字的时候：误差平方的总和少多少
    o = np.argsort(x, kind='stable'); x, y = x[o], y[o]; s, a, n, T, G = 0., 0., len(y), [], []
    for v in y: s += float(v)
    for i in range(n - 1):
        a += float(y[i])
        if x[i] == x[i + 1]: continue
        T.append((x[i] + x[i + 1]) / 2); G.append(a * a / (i + 1) + (s - a) ** 2 / (n - i - 1) - s * s / n)
    return T, G
def best(X, y, I, dims, k=3):                   # 这一块里最省的一刀：省多少、切哪个尺寸、切在哪；k 是 0 就是猜数字
    b = (-1., None, None)
    if (len(set(y[I].tolist())) < 2): return b
    for j in dims:
        for t, g in zip(*(cuts(X[I, j], y[I], k) if k else drops(X[I, j], y[I]))):
            if g > b[0] + 1e-7: b = (float(g), j, float(t))
    return b
def grow(X, y, I, dims, n=999, k=3, first=None):               # 每次挑省得最多的那一块，切一刀，一共切 n 刀；first 是人硬要切的第一刀
    T = [dict(I=I, kid=None, b=best(X, y, I, dims, k), d=0)]; order = []
    if first: T[0]['b'] = (0., *first)
    while len(order) < n:
        i, g = -1, -1.
        for q, t in enumerate(T):
            if t['kid'] is None and t['b'][1] is not None and (t['b'][0] > g + 1e-7 or first and not q): i, g = q, t['b'][0]
        if i < 0: break
        _, j, t = T[i]['b']; a = X[T[i]['I'], j] <= t; T[i]['kid'] = (len(T), len(T) + 1); order.append(i)
        for q in (T[i]['I'][a], T[i]['I'][~a]): T.append(dict(I=q, kid=None, b=best(X, y, q, dims, k), d=T[i]['d'] + 1))
    return T, order
def drop(T, on, x):                             # 顺着树往下走，走到哪片叶子；on 是还留着的刀
    i = 0
    while T[i]['kid'] and i in on: _, j, t = T[i]['b']; i = T[i]['kid'][0 if x[j] <= t else 1]
    return i
def most(y, k=3): n = count(y, k); return n.index(max(n))                       # 叶子里哪种最多；一样多就听编号小的
def leaves(T, on):
    s, o = [0], []
    while s:
        i = s.pop()
        if T[i]['kid'] and i in on: s += T[i]['kid'][::-1]
        else: o.append(i)
    return o
wrong = lambda T, on, y, k=3: sum(len(T[i]['I']) - max(count(y[T[i]['I']], k)) for i in leaves(T, on))
rms = lambda T, on, y: math.sqrt(sum(float(((y[T[i]['I']] - y[T[i]['I']].mean()) ** 2).sum()) for i in leaves(T, on)) / len(T[0]['I']))
def loo(dims, n=999, y=SP, k=3):                # 轮流留一只来考：切 0、1、2… 刀，各错几只（猜数字就是一般差多少）
    T, o = grow(V, y, ALL, dims, n, k); E = np.zeros(len(o) + 1)
    for q in range(N):
        t, r = grow(V, y, ALL[ALL != q], dims, n, k); p = [0]; i = 0
        for c in range(len(o) + 1):
            i = drop(t, set(r[:c]), V[q]); w = y[t[i]['I']]; E[c] += (most(w) != y[q]) if k else (y[q] - w.mean()) ** 2
    return E.astype(int).tolist() if k else np.sqrt(E / N).tolist()

def prune(T, y, fee, k=3):                      # 每片叶子收 fee 比特：从底下往上算，划不来的枝剪掉，返回留下的刀
    C, on = [0.] * len(T), set()
    for i in range(len(T) - 1, -1, -1):
        I = T[i]['I']; own = len(I) * mess(count(y[I], k)) + fee; C[i] = own
        if T[i]['kid']:
            c = C[T[i]['kid'][0]] + C[T[i]['kid'][1]]
            if c < own - 1e-9: C[i] = c; on.add(i)
    return on
def loo_fee(dims, fees):
    TT = [grow(V, SP, ALL[ALL != q], dims)[0] for q in range(N)]; return [sum(most(SP[t[drop(t, prune(t, SP, f), V[q])]['I']]) != SP[q] for q, t in enumerate(TT)) for f in fees]
FEES = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 50]

# ---------- 换一批就变样 ----------
def batch(r, m=100): return np.array(sorted(pick(r, N, m)))
def batches(runs=200, m=100, seed=1, n=7):      # 第一刀切哪个尺寸、切在哪；没见过的错几成
    r = rng(seed); F, E = [], []
    for _ in range(runs):
        i = batch(r, m); T, o = grow(V, SP, i, TWO, n); F.append(T[0]['b'][1:]); q = np.setdiff1d(ALL, i); s = set(o); E.append(np.mean([most(SP[T[drop(T, s, V[a])]['I']]) != SP[a] for a in q]))
    return F, E
def quarrel(runs=30, m=100, seed=1, n=7):       # 两棵树在石板上有多少地方说法不一样
    r = rng(seed); M = []
    for _ in range(runs):
        T, o = grow(V, SP, batch(r, m), TWO, n); s = set(o); w = {i: most(SP[T[i]['I']]) for i in leaves(T, s)}; M.append([w[drop(T, s, (b, 0, a, 0))] for a in np.linspace(170, 233, 64) for b in np.linspace(32, 60, 57)])
    M = np.array(M); return float(np.mean([(M[a] != M[b]).mean() for a in range(runs) for b in range(a)]))

# ---------- 小实验 ----------
def dots(seed, n, f): r = rng(seed); X = np.array([[r(), r()] for _ in range(n)]); return X, np.array([int(f(a, b)) for a, b in X])
SLANT = dots(3, 400, lambda a, b: a > b); CROSS = dots(6, 200, lambda a, b: (a > .5) != (b > .5))
turn = lambda X: np.column_stack([(X[:, 0] - X[:, 1] + 1) / 2, (X[:, 0] + X[:, 1]) / 2])                 # 石板转 45 度再看
def ratio(G):                                   # 分成几堆：省几比特、切得多碎、两个的比
    n = [len(g) for g in G]; a = mess(count(SP)) - sum(len(g) / N * mess(count(SP[g])) for g in G); b = mess(n); return a, b, a / b
SPLIT = dict(id=[ALL[[i]] for i in range(N)], fl=[ALL[V[:, FL] <= 206.5], ALL[V[:, FL] > 206.5]], isl=[ALL[ISL == s] for s in range(3)])

if __name__ == '__main__':
    print(f'{N} 只 {count(SP)}：{mess(count(SP)):.4f} 比特，一共 {N * mess(count(SP)):.1f}；三种一样多是 {math.log2(3):.3f}；各岛', {n: (count(SP[ISL == s]), round(mess(count(SP[ISL == s])), 3)) for s, n in enumerate(('托格森岛', '比斯科岛', '梦岛'))})
    for j in FOUR: T, G = cuts(V[:, j], SP); g = int(np.argmax(G)); print(f'  第一刀切{NAMES[j]}，最好切在 {T[g]:.2f}，每只省 {G[g] / N:.3f} 比特')
    a = V[:, FL] <= 206.5; print('  鳍长 206.5 两边', [(count(SP[q]), round(mess(count(SP[q])), 3)) for q in (a, ~a)])
    for D in (TWO, FOUR):
        T, o = grow(V, SP, ALL, D); print(f'只许问{"、".join(NAMES[j] for j in D)}：切到底 {len(o)} 刀，最深 {max(t["d"] for t in T)} 层')
        for c, i in enumerate(o[:8]): g, j, t = T[i]['b']; print(f'    第 {c + 1} 刀 {NAMES[j]} {t:.2f}，在 {count(SP[T[i]["I"]])} 里，省 {g:.1f} 比特；还剩 {sum(len(T[q]["I"]) * mess(count(SP[T[q]["I"]])) for q in leaves(T, set(o[:c + 1]))):.1f}，错 {wrong(T, set(o[:c + 1]), SP)}')
        print('  切几刀，学过的错', [wrong(T, set(o[:c]), SP) for c in range(len(o) + 1)]); print('  留一只来考，错', loo(D)); print('  每片叶子收几比特 → 叶子、学过的错、留一只来考错', list(zip(FEES, [len(leaves(T, prune(T, SP, f))) for f in FEES], [wrong(T, prune(T, SP, f), SP) for f in FEES], loo_fee(D, FEES))))
    T, o = grow(V, SP, ALL, FOUR, 3); print('三个问题，四片叶子', [count(SP[T[i]['I']]) for i in leaves(T, set(o))])
    Y = V[:, BM]; T, o = grow(V, Y, ALL, TWO, 60, 0); E = loo(TWO, 60, Y, 0); print('猜体重：', [(NAMES[T[i]['b'][1]], round(T[i]['b'][2], 2), [round(Y[T[q]['I']].mean()) for q in T[i]['kid']]) for i in o[:4]]); print('  切几刀 → 学过的差、没见过的差（克）', {c: (round(rms(T, set(o[:c]), Y)), round(E[c])) for c in (0, 1, 2, 4, 7, 10, 15, 20, 30, 40, 60)})
    B = np.column_stack([np.ones(N), V[:, TWO]]); h = B @ np.linalg.solve(B.T @ B, B.T); e = (Y - h @ Y) / (1 - np.diag(h)); print(f'  直线留一只来考，差 {math.sqrt((e ** 2).mean()):.0f}')
    F, E = batches(); print('换 200 批，每批 100 只，第一刀', {NAMES[j]: (sum(f[0] == j for f in F), min(f[1] for f in F if f[0] == j), max(f[1] for f in F if f[0] == j)) for j in TWO}, f'没见过的错 {np.mean(E):.1%}，两棵树说法不一样的地方 {quarrel():.1%}')
    X, y = SLANT; T, o = grow(X, y, np.arange(400), [0, 1], k=2); Q, z = dots(103, 4000, lambda a, b: a > b); s = set(o); u = [most(y[T[drop(T, s, q)]['I']], 2) for q in Q]; print('斜线：切干净要', len(o), '刀，没见过的错', round(float((np.array(u) != z).mean()), 4), '切几刀错', {c: wrong(T, set(o[:c]), y, 2) for c in (0, 1, 3, 7, 15, 22)}, end='；')
    T, o = grow(turn(X), y, np.arange(400), [0, 1], k=2); print('转 45 度以后', len(o), '刀，切在', T[0]['b'][1:], '没见过的错', float(np.mean([most(y[T[drop(T, set(o), q)]['I']], 2) for q in turn(Q)] != z)))
    X, y = CROSS; T, o = grow(X, y, np.arange(200), [0, 1], k=2); print('四角：它自己切，第一刀', T[0]['b'], '每只省', round(T[0]['b'][0] / 200, 3), '切干净要', len(o), '刀，切几刀错', [wrong(T, set(o[:c]), y, 2) for c in range(len(o) + 1)]); T, o = grow(X, y, np.arange(200), [0, 1], k=2, first=(0, .5)); a = X[:, 0] <= .5
    print('  先从正中间切，每只省', round(mess(count(y, 2)) - a.mean() * mess(count(y[a], 2)) - (~a).mean() * mess(count(y[~a], 2)), 4), '一共', len(o), '刀，切几刀错', [wrong(T, set(o[:c]), y, 2) for c in range(len(o) + 1)], [T[i]['b'][1:] for i in o]); print('分堆：省几比特、切得多碎、比', {k: [round(v, 3) for v in ratio(G)] for k, G in SPLIT.items()})
