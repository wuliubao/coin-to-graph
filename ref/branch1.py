"""支线1 下山的几种走法 的参考实现（需要 NumPy）。页面 branch1-descent.html 里的数都和这里对得上。
python branch1.py         # 加上 net 会把八层网络的 150 回重新练一遍，要一两分钟"""
import sys
import numpy as np
from common import rng, pick, gauss, penguins

P = penguins(); V = np.array([p['v'] for p in P]); SP = np.array([p['sp'] for p in P]); N = len(V)
X = (V[:, [1, 2]] - V[:, [1, 2]].mean(0)) / 10                     # 嘴厚、鳍长，都按厘米量，减掉平均
Y = (V[:, 3] - V[:, 3].mean()) / 1000                              # 体重，按公斤，减掉平均
RULER = V[:, [1, 2]].std(0) / 10                                   # 一只和另一只一般差几厘米
START = np.array([-3.2, 1.0]); LAKE = .01                          # 出发的地方；比谷底只多错 10 克，就算到湖边

def valley(A=X, b=Y): return A.T @ A / N, A.T @ b / N              # 坡 = H w − c：H 是谷弯得多厉害
H, C = valley(); W = np.linalg.solve(H, C); S0 = ((Y - X @ W) ** 2).mean()
Z = X / RULER; HZ, CZ = valley(Z); WZ = np.linalg.solve(HZ, CZ)     # 换成同一把尺子

def off(w, h=H, m=W): d = np.asarray(w, float) - m; return .5 * ((d @ h) * d).sum(-1)      # 比谷底高多少：误差平方平均的一半
def rms(w, h=H, m=W): return np.sqrt(S0 + 2 * off(w, h, m))        # 一般猜错几公斤

def walk(kind, w, T, eta=.5, beta=.9, slope=None, h=H, c=C):        # 走 T 步，记下每一步站在哪
    g = slope or (lambda q: h @ q - c); w = np.array(w, float); v = np.zeros(2); m = np.zeros(2); s = np.zeros(2); R = [w]
    for t in range(1, T + 1):
        if kind == 'gd': w = w - eta * g(w)                         # 顺着坡
        elif kind == 'mom': v = beta * v - eta * g(w); w = w + v    # 上一步的劲留几成，再加上脚下的坡
        elif kind == 'nes': v = beta * v - eta * g(w + beta * v); w = w + v        # 先滑到前面，在那儿看坡
        elif kind == 'adam': q = g(w); m = .9 * m + .1 * q; s = .999 * s + .001 * q * q; w = w - eta * (m / (1 - .9 ** t)) / (np.sqrt(s / (1 - .999 ** t)) + 1e-8)
        R.append(w)
    return np.array(R)

def first(R, h=H, m=W, tol=LAKE):                                   # 第几步到湖边，以后再没出去；没到就是 0
    k = np.where(rms(R, h, m) - np.sqrt(S0) > tol)[0]; return 0 if len(k) and k[-1] + 1 >= len(R) else int(k[-1]) + 1 if len(k) else 0

FAR = np.array([-1.1, -.4])                                        # 换好尺子以后，从远一点的地方出发
RACE = (('newton', 0, 0), ('nes', .5, .9), ('adam', .2, 0), ('mom', .5, .9), ('gd', .9, 0))

def turn(deg):                                                     # 绕着谷底把谷转 deg 度，出发点跟着转
    a = np.radians(deg); U = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); h = U @ H @ U.T; return h, h @ W, W + U @ (START - W)

def narrow(k):                                                     # 鳍长那把尺子缩小 k 倍（10 就是换成毫米）：谷更窄
    h, c = valley(X * [1, k]); return h, c, np.linalg.solve(h, c), START / [1, k]
def race2(k):                                                      # 弯得差几倍；顺着坡几步（步子还是上限的九成）；带惯性几步（步子是上限的一半，劲留几成挑到正好）
    h, c, m, w = narrow(k); l, L = np.linalg.eigvalsh(h); q = L / l; e = .5 / k ** 2; b = (1 - np.sqrt(e * l)) ** 2
    return q, first(walk('gd', w, int(q * 3) + 60, .9 / k ** 2, h=h, c=c), h, m), first(walk('mom', w, int(np.sqrt(q) * 8) + 60, e, b, h=h, c=c), h, m), e, b

def crew(w, n, eta, T, seed, slow=0.):                              # 一次只看 n 只；slow 让步子越走越小
    r = rng(seed); w = np.array(w, float); R = [w]; I = []
    for t in range(T): i = pick(r, N, n); I.append(i); w = w - eta / (1 + slow * t) * Z[i].T @ (Z[i] @ w - Y[i]) / n; R.append(w)
    return np.array(R), I

# 两层的小网络：先乘 a，再乘 b，猜体重 = a × b × 鳍长（都用标准差当单位）
XF, YM = (V[:, 2] - V[:, 2].mean()) / V[:, 2].std(), (V[:, 3] - V[:, 3].mean()) / V[:, 3].std(); RHO = float((XF * YM).mean())
def pass_(w): a, b = np.moveaxis(np.asarray(w, float), -1, 0); return .5 * (1 - 2 * a * b * RHO + (a * b) ** 2)
def dpass(w): a, b = w; return (a * b - RHO) * np.array([b, a])
def bend(w): a, b = w; return np.array([[b * b, 2 * a * b - RHO], [2 * a * b - RHO, a * a]])
def jump(w, T):                                                    # 牛顿：照着坡和弯度画一只碗，跳到碗底
    R = [np.array(w, float)]
    for _ in range(T): R.append(R[-1] - np.linalg.solve(bend(R[-1]), dpass(R[-1])))
    return np.array(R)
PASS = np.array([-1.3, 1.31]); LOW = (1 - RHO ** 2) / 2
def down(R, tol=.01): k = np.where(pass_(R) - LOW > tol)[0]; return 0 if len(k) and k[-1] + 1 >= len(R) else int(k[-1]) + 1      # 第几步走到谷里

# 三个坑：站在 w 这儿（嘴长、嘴厚），离 342 只企鹅有多远
B = (V[:, [0, 1]] - V[:, [0, 1]].mean(0)) / V[:, [0, 1]].std(0); WIDE = .4
def pit(w): return -np.log(np.exp(-((B - w) ** 2).sum(1) / 2 / WIDE ** 2).mean())
def dpit(w): d = ((B - w) ** 2).sum(1); k = np.exp(-(d - d.min()) / 2 / WIDE ** 2); return (w - k @ B / k.sum()) / WIDE ** 2
def drops(n=60, seed=6, push=False):                               # 天上撒 n 只，各走各的；push 是带上惯性
    r = rng(seed); W0 = [np.array([-2.1 + 4.6 * r(), -2. + 4 * r()]) for _ in range(n)]; return np.array([walk('mom', w, 90, .05, .9, slope=dpit) if push else walk('gd', w, 60, .12, slope=dpit) for w in W0])
PITS = np.array([[-.88, .54], [1.19, .89], [.55, -1.23]])           # 三个坑底：阿德利、帽带、金图
def into(R): t = [int(((PITS - q[-1]) ** 2).sum(1).argmin()) for q in R]; return [t.count(i) for i in range(3)]      # 各掉进几只

def net(depth, own, gain, eta, seed, T=300, wide=16):               # 认品种的网络，一层叠一层；own 是每层门口当场换尺子。返回第几步起认错不超过 5 只，没有就是 0
    A0 = (V - V.mean(0)) / V.std(0); r = rng(seed); D = [4] + [wide] * depth + [3]; K = [np.array([[gauss(r) * gain / np.sqrt(a) for _ in range(b)] for _ in range(a)]) for a, b in zip(D, D[1:])]; K[-1] *= .5
    S = [np.zeros(b) for b in D[1:]]; G = [np.ones(b) for b in D[1:]]; bad = []
    for t in range(T + 1):
        A = [A0]; M = []
        for l in range(depth + 1):
            u = A[-1] @ K[l]
            if l < depth:
                if own: s = np.sqrt(u.var(0) + 1e-5); n = (u - u.mean(0)) / s; M.append((n, s)); u = n * G[l]
                A.append(np.maximum(u + S[l], 0))
            else: A.append(u + S[l])
        p = np.exp(A[-1] - A[-1].max(1, keepdims=True)); p /= p.sum(1, keepdims=True); bad.append(int((p.argmax(1) != SP).sum()))
        if not np.isfinite(p).all(): return 0
        d = p / N; d[np.arange(N), SP] -= 1 / N
        for l in range(depth, -1, -1):
            if l < depth:
                d = d * (A[l + 1] > 0); gs = d.sum(0)
                if own: n, s = M[l]; gg = (d * n).sum(0); d = d * G[l]; d = (d - d.mean(0) - n * (d * n).mean(0)) / s; G[l] = G[l] - eta * gg
            else: gs = d.sum(0)
            gk = A[l].T @ d; d = d @ K[l].T; K[l] = K[l] - eta * gk; S[l] = S[l] - eta * gs
    k = [i for i, v in enumerate(bad) if v > 5]; return 0 if k and k[-1] + 1 >= len(bad) else k[-1] + 1
GAIN, ETA = (.7, 1, 1.4, 2, 3), (.1, .3, 1.)
TRY = [[[3, 8, 4], [9, 10, 1], [10, 10, 2], [10, 0, 0], [0, 0, 0]], [[10] * 3] * 5]       # 每格 10 回，成了几回：不换尺子，每层都换

if __name__ == '__main__':
    f = lambda a, d=3: ' '.join(f'{v:.{d}f}' for v in np.ravel(a)); e = np.linalg.eigvalsh(H)
    print(f'谷底：嘴每厚 1 厘米重 {W[0]:.3f} 公斤，鳍每长 1 厘米重 {W[1]:.3f} 公斤，一般猜错 {np.sqrt(S0) * 1000:.1f} 克；出发时错 {rms(START) * 1000:.0f} 克')
    print(f'一只和另一只差：嘴厚 {RULER[0]:.3f} 厘米，鳍长 {RULER[1]:.3f} 厘米；弯得多厉害：最平 {e[0]:.4f}，最陡 {e[1]:.4f}，差 {e[1] / e[0]:.1f} 倍；步子超过 {2 / e[1]:.4f} 就飞出去')
    print('顺着坡走，步子和步数：', {q: first(walk('gd', START, 1500, q)) for q in (.05, .1, .3, .5, .7, .9, 1., 1.02)}, '；沿着谷底每步走剩下的', f'{.9 * e[0]:.2%}')
    print('带惯性：', {q: first(walk('mom', START, 400, *q)) for q in ((.5, .5), (.5, .7), (.5, .8), (.5, .9), (.5, .95))}); print('先探头：', {q: first(walk('nes', START, 400, *q)) for q in ((.5, .5), (.5, .8), (.5, .9), (.5, .95))}); print('Adam：', {q: first(walk('adam', START, 2000, q)) for q in (.02, .05, .1, .2, .3, .5)})
    print('一场比赛：', [(k, 1 if k == 'newton' else first(walk(k, START, 400, a, b))) for k, a, b in RACE])
    g = X.T @ (X @ START - Y) / N; print('出发时的坡', f(g), '｜Adam 第一步各走', f(walk('adam', START, 1, .2)[1] - START))
    ez = np.linalg.eigvalsh(HZ); q = START * RULER; print(f'换成同一把尺子：弯得差 {ez[1] / ez[0]:.2f} 倍，谷底 {f(WZ)}，出发 {f(q)}，步数', {a: first(walk('gd', q, 400, a, h=HZ, c=CZ), HZ, WZ) for a in (.1, .3, .5, .8, 1., 1.2)})
    print('从远处出发，看全部的', first(walk('gd', FAR, 400, .5, h=HZ, c=CZ), HZ, WZ), '步。一次看几只（步子 0.5，400 回，中间那回）：')
    for n in (1, 8, 32):
        R = [rms(crew(FAR, n, .5, 120, s)[0], HZ, WZ) - np.sqrt(S0) for s in range(400)]; k = [int(np.argmax(r < LAKE)) if (r < LAKE).any() else 999 for r in R]
        print(f'  {n} 只：第 {np.median(k):.0f} 步碰到湖边，看过 {np.median(k) * n:.0f} 只，后来一般还多错 {np.mean([r[-60:].mean() for r in R]) * 1000:.1f} 克')
    R = [rms(crew(FAR, 8, .5, 120, s, .1)[0], HZ, WZ) - np.sqrt(S0) for s in range(400)]; print(f'  8 只，步子越走越小：第 {np.median([int(np.argmax(r < LAKE)) for r in R]):.0f} 步碰到湖边，后来多错 {np.mean([r[-60:].mean() for r in R]) * 1000:.1f} 克')
    print('转多少度，Adam 几步，顺着坡几步：', [(d, first(walk('adam', w, 1500, .2, h=h, c=c), h), first(walk('gd', w, 1500, .9, h=h, c=c), h)) for d in (0, 15, 30, 45, 60, 75, 90) for h, c, w in [turn(d)]])
    print('谷再窄（弯得差几倍，顺着坡，带惯性）：', [(k, *[round(float(v), 1) for v in race2(k)[:3]]) for k in (.5, 1, 2, 3, 5, 10)])
    l = pass_(walk('gd', PASS, 200, .1, slope=dpass)); print(f'山口：r = {RHO:.4f}，山口高 .5，谷底高 {LOW:.4f}；顺着坡的在山口磨蹭 {int(((l > .45) & (l < .55)).sum())} 步；几步到谷里', {k: down(R) for k, R in (('顺着坡', walk('gd', PASS, 400, .1, slope=dpass)), ('带惯性', walk('mom', PASS, 400, .1, .8, slope=dpass)), ('先探头', walk('nes', PASS, 400, .1, .8, slope=dpass)))}, '牛顿停在', f(jump(PASS, 12)[-1]))
    print('三个坑（阿德利、帽带、金图）：', '坑底高', f([pit(p) for p in PITS]), '；60 只各掉进', into(drops()), '，带上惯性', into(drops(push=True)), '；换 10 批，帽带坑', [into(drops(60, k))[1] for k in range(1, 11)], '变成', [into(drops(60, k, True))[1] for k in range(1, 11)])
    if 'net' in sys.argv:
        T = [[[[net(8, own, g, a, s) for s in range(1, 11)] for a in ETA] for g in GAIN] for own in (0, 1)]; M = [[[sum(v > 0 for v in c) for c in r] for r in t] for t in T]
        print('八层网络，每格 10 回成了几回：不换', M[0], sum(map(sum, M[0])), '｜每层都换', M[1], sum(map(sum, M[1])), '｜对不对得上：', M == TRY)
        print('  每层都换的，几步就成（中间那回）', [[int(np.median([v for v in c if v])) for c in r] for r in T[1]])
