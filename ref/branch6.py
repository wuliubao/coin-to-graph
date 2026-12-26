"""支线6 打开黑箱 的参考实现（需要 NumPy）。页面 branch6-glass.html 里的数都和这里对得上。
python branch6.py         # 后面加 save：两张认照片的网络重新练一遍，写进 data/glass.txt 和 glass.js，要八九分钟；加 many：四种问法各指对几成、骗它要动多少、森林教小树 100 回，要三分钟"""
import functools, itertools, math, os, sys
import numpy as np
from branch3 import Dice
from common import rng, gauss, pick
from layer10 import V, SP, N, ONE, full

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data', ''); H = 24; M = 616

# ---------- 照片：24 × 24 格，自己画的四样东西、五样杂物、三种地面。一个字母一种颜色，. 是空的 ----------
PAL = dict(K=(.13, .17, .27), W=(.95, .97, 1.), O=(.98, .60, .18), R=(.94, .36, .36), r=(.72, .20, .26), L=(.62, .83, .98), l=(.42, .64, .88), D=(.16, .28, .46), Y=(.99, .80, .25), B=(.60, .36, .18), b=(.42, .24, .13), G=(.47, .50, .56), g=(.33, .36, .42), E=(.05, .07, .12))
ART = ('..KKK.. .KKKKK. .KEWEK. .KWOWK. KKWWWKK KKWWWKK KKWWWKK .KWWWK. ..O.O..', '...RR.... ..RRRR..R .RERRRRRR .RRRrRRRR ..RRRR..R ...RR....', '...LLL... ..LlLlL.. .LLLLLLL. .LlLDDlL. LLLLDDLLL LlLlDDlLl', '....Y.... ....YY... ....YYY.. ....YYYY. ....b.... BBBBBBBBB .BBBBBBB. ..bbbbb..',      # 企鹅、鱼、冰屋、船
       '.GG. GGGG gGGg', '.O. OOO O.O', 'gYY gYY g.. g..', '.R. RWR .R.', 'LLL Lll lll')                                                                                                                          # 石头、海星、黄旗、浮标、冰块
ART = [a.split() for a in ART]; KIND = ('企鹅', '鱼', '冰屋', '船'); FLOOR = np.array([(.80, .87, .95), (.40, .38, .40), (.13, .30, .48)]); HI, WI = (np.array([f(a) for a in ART]) for f in (len, lambda a: len(a[0])))      # 雪地、石滩、海
def plan(seed, n, skip=0, snow=False):                              # 每张照片用 616 个随机数：什么地面、摆几样、摆哪。snow：有企鹅的一定在雪地上，没有的一定不在
    U = Dice((seed + skip * M * 0x6D2B79F5) & 0xffffffff).u(n, M); I = lambda j, m: (U[:, j] * m).astype(int); cnt = np.where(U[:, 1] < .1, 0, np.where(U[:, 1] < .6, 1, 2)); a, b = I(3, 4), I(7, 4); ya, xa = I(5, H + 1 - HI[a]), I(6, H + 1 - WI[a]); yb = xb = np.zeros(n, int); ok = np.zeros(n, bool)
    for t in range(6): y, x = I(9 + 2 * t, H + 1 - HI[b]), I(10 + 2 * t, H + 1 - WI[b]); free = (y > ya + HI[a]) | (ya > y + HI[b]) | (x > xa + WI[a]) | (xa > x + WI[b]); new = free & ~ok; yb, xb, ok = np.where(new, y, yb), np.where(new, x, xb), ok | free      # 第二样不挨着第一样，试六回
    one, two = cnt > 0, (cnt == 2) & ok; bird = (one & (a == 0)) | (two & (b == 0)); fl = np.where(bird, 0, 1 + I(0, 2)) if snow else I(0, 3); it = []
    for j in range(21, 33, 4): k = 4 + I(j + 1, 5); it.append((U[:, j] < .55, k, I(j + 2, H + 1 - HI[k]), I(j + 3, H + 1 - WI[k]), np.zeros(n, bool)))      # 先摆杂物
    return fl, (U[:, 2] - .5) * .16, it + [(one, a, ya, xa, U[:, 4] < .5), (two, b, yb, xb, U[:, 8] < .5)], (U[:, 40:] - .5) * .12      # 地面、亮一点暗一点、六样东西（在不在、是什么、上边、左边、翻不翻）、每格的雪花
def paint(fl, tint, it, dust):
    n = len(fl); X = np.repeat(np.repeat(FLOOR[fl][:, :, None, None], H, 2), H, 3)
    for on, k, y, x, f in it:
        for q in range(9):
            i = np.flatnonzero(on & (k == q))
            for r, l in enumerate(ART[q]):
                for c, ch in enumerate(l):
                    if ch != '.' and len(i): X[i, :, y[i] + r, np.where(f[i], x[i] + len(l) - 1 - c, x[i] + c)] = PAL[ch]
    return np.clip(X * (1 + tint)[:, None, None, None] + dust.reshape(n, 1, H, H), 0, 1)
def truth(it): Y = np.zeros((len(it[0][0]), 4)); [Y.__setitem__((np.flatnonzero(on), k[on]), 1) for on, k, *_ in it[3:]]; return Y      # 四样各有没有
def shoot(seed, n, skip=0, snow=False): p = plan(seed, n, skip, snow); return paint(*p), truth(p[2]), p

# ---------- 认照片的网络：三层图章，头一层盖完 2 × 2 格里留最大的；最后一层 16 张图各取平均，乘一乘加一加，四个分数 ----------
WIDE = (3, 8, 16, 16); sig = lambda z: 1 / (1 + np.exp(-z))
def fresh(D): return [q for a, b in zip(WIDE, WIDE[1:]) for q in (D.g(a * 9, b) * math.sqrt(2 / (a * 9)), np.zeros(b))] + [D.g(16, 4) * .3, np.zeros(4)]
def look(P, x):                                                     # 四个分数；第二个是最后一层的 16 张图；第三个是回去的路上要用的
    T = []
    for l in range(3):
        n, c, h = x.shape[:3]; q = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1))); A = np.lib.stride_tricks.sliding_window_view(q, (3, 3), axis=(2, 3)).transpose(0, 2, 3, 1, 4, 5).reshape(n, h, h, c * 9); z = A @ P[2 * l] + P[2 * l + 1]; on = z > 1e-12; x = (z * on).transpose(0, 3, 1, 2); at = None
        if not l: v = x.reshape(n, 8, 12, 2, 12, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, 8, 12, 12, 4); at = (v > v.max(4, keepdims=True) - 1e-12).argmax(4); x = np.take_along_axis(v, at[..., None], 4)[..., 0]
        T.append((A, on, at, (n, c, h)))
    return x.mean((2, 3)) @ P[6] + P[7], x, T
def back(P, f, T, e):                                               # e：每张照片的四个分数，各往哪边动。返回每个数的坡，和照片上每一格的坡
    G = [None] * 6 + [f.mean((2, 3)).T @ e, e.sum(0)]; d = np.repeat(np.repeat((e @ P[6].T)[:, :, None, None] / 144, 12, 2), 12, 3)
    for l in (2, 1, 0):
        A, on, at, (n, c, h) = T[l]; k = on.shape[3]
        if at is not None: v = np.zeros((n, 8, 12, 12, 4)); np.put_along_axis(v, at[..., None], d[..., None], 4); d = v.reshape(n, 8, 12, 12, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, 8, 24, 24)
        d = d.transpose(0, 2, 3, 1) * on; G[2 * l] = A.reshape(-1, c * 9).T @ d.reshape(-1, k); G[2 * l + 1] = d.sum((0, 1, 2)); s = (d @ P[2 * l].T).reshape(n, h, h, c, 3, 3); q = np.zeros((n, c, h + 2, h + 2))
        for a, b in itertools.product(range(3), range(3)): q[:, :, a:a + h, b:b + h] += s[:, :, :, :, a, b].transpose(0, 3, 1, 2)
        d = q[:, :, 1:-1, 1:-1]
    return G, d
def cloth(X, D):                                                    # 练的时候也常随手糊一两块灰布，免得它见了灰布就慌
    u = D.u(len(X), 8); r = np.arange(H)
    for j in (0, 4): s, y, x = 3 + (u[:, j + 1] * 6).astype(int), (u[:, j + 2] * H).astype(int), (u[:, j + 3] * H).astype(int); a = (r >= y[:, None]) & (r < (y + s)[:, None]); b = (r >= x[:, None]) & (r < (x + s)[:, None]); m = a[:, :, None] & b[:, None] & (u[:, j] < .4)[:, None, None]; X = np.where(m[:, None], .5, X)
    return X
def train(turns, snow=False, n=64, lr=3e-3, seed=1):                # 每步 64 张新照片，四个问题各罚各的
    P = fresh(Dice(seed)); m = [0 * p for p in P]; v = [0 * p for p in P]; D = Dice(seed + 7000)
    for t in range(turns):
        X, Y, _ = shoot(1000 + seed, n, t * n, snow); z, f, T = look(P, cloth(X, D)); G, _ = back(P, f, T, (sig(z) - Y) / n); e = lr * (1 - .95 * t / turns) * math.sqrt(1 - .999 ** (t + 1)) / (1 - .9 ** (t + 1))
        for i, g in enumerate(G): m[i] = .9 * m[i] + .1 * g; v[i] = .999 * v[i] + .001 * g * g; P[i] = P[i] - e * m[i] / (np.sqrt(v[i]) + 1e-8)
    return P
def test(P, seed=6000, n=2000, snow=False): X, Y, p = shoot(seed, n, 0, snow); z = np.concatenate([look(P, X[i:i + 200])[0] for i in range(0, n, 200)]); return (z > 0) == (Y > .5), z, Y, p

def save(P=None):
    P = P or [train(6000), train(3000, True)]; s = [f'{v:.3f}' for p in P for a in p for v in a.ravel()]; open(DATA + 'glass.txt', 'w').write('\n'.join(s) + '\n'); open(DATA + 'glass.js', 'w').write('/* 支线6 练好的 ' + f'{len(s):,}' + ' 个数，和 glass.txt 是同一份：正常练的 3,780 个，企鹅只在雪地上出现过的 3,780 个。 */\nwindow.GLASS=[' + ','.join(v.replace('0.', '.', 1) if v.startswith(('0.', '-0.')) else v for v in s) + '];\n')
def load():
    a = np.loadtxt(DATA + 'glass.txt').reshape(2, -1); O = []
    for r in a:
        P = []
        for sh in [q for c, k in zip(WIDE, WIDE[1:]) for q in ((c * 9, k), (k,))] + [(16, 4), (4,)]: n = int(np.prod(sh)); P.append(r[:n].reshape(sh)); r = r[n:]
        O.append(P)
    return O

# ---------- 四种问法：问的都是“第 c 个分数，是照片上哪儿给的” ----------
SPOT = [(y, x) for y in range(0, 20, 2) for x in range(0, 20, 2)]    # 灰布 5 × 5，挪 10 × 10 个地方
def cover(P, x, c):                                                 # 遮一遮：盖在每个地方，各掉几分；一格的数，是盖着它的那几回的平均
    B = np.repeat(x[None], 101, 0)
    for i, (r, k) in enumerate(SPOT): B[i + 1, :, r:r + 5, k:k + 5] = .5
    z = look(P, B)[0][:, c]; D = z[0] - z[1:]; S = np.zeros((H, H)); W = np.zeros((H, H))
    for d, (r, k) in zip(D, SPOT): S[r:r + 5, k:k + 5] += d; W[r:r + 5, k:k + 5] += 1
    return S / np.maximum(W, 1), D
def slope(P, X, c): z, f, T = look(P, X); return back(P, f, T, np.eye(4)[[c] * len(X)])[1], z[:, c]
def bright(P, x, c): return abs(slope(P, x[None], c)[0][0]).max(0)    # 显著图：每一格动一点点，分数动多少，三个颜色里挑最大的
def lime(P, x, c, n=200, seed=5):                                   # 切成 36 块，随手盖住一半左右，试 n 张；离原样近的说话响，画一条线
    Φ = (Dice(seed).u(n, 36) < .5).astype(float); Φ[0] = 1; A = np.kron(Φ.reshape(n, 6, 6), np.ones((4, 4)))[:, None]; y = np.concatenate([look(P, q)[0][:, c] for q in np.array_split(x * A + .5 * (1 - A), max(1, n // 200))]); K = np.exp(-((1 - Φ.mean(1)) / .35) ** 2); F = np.c_[np.ones(n), Φ]
    w = np.linalg.solve(F.T @ (F * K[:, None]) + .5 * np.eye(37), F.T @ (K * y)); m = (K * y).sum() / K.sum(); return w, y, K, Φ, 1 - (K * (y - F @ w) ** 2).sum() / (K * (y - m) ** 2).sum()
def cam(P, x, c): z, f, _ = look(P, x[None]); return np.tensordot(P[6][:, c], f[0], 1) / 144, z[0, c]      # 类激活：16 张图照最后那几个数加起来，144 格，加上 b 正好是分数
def peak(k, P, x, c):                                               # 每种问法指的是哪一格
    q = np.unravel_index
    if k == 'cover': return q(cover(P, x, c)[0].argmax(), (H, H))
    if k == 'slope': return q(bright(P, x, c).argmax(), (H, H))
    if k == 'lime': r, i = divmod(int(lime(P, x, c)[0][1:].argmax()), 6); return 4 * r + 1.5, 4 * i + 1.5
    r, i = divmod(int(cam(P, x, c)[0].argmax()), 12); return 2 * r + .5, 2 * i + .5
def frames(it, i, c): return [(y[i], x[i], HI[c], WI[c]) for on, k, y, x, _ in it[3:] if on[i] and k[i] == c]
def points(P, n=600, seed=6000):                                    # 照片里真有、它也说有的，问它在哪儿：指到东西身上（外面一圈也算）的占几成
    X, Y, p = shoot(seed, n); z = np.concatenate([look(P, X[i:i + 200])[0] for i in range(0, n, 200)]); S = {}
    for i in range(n):
        for c in range(4):
            if not Y[i, c] or z[i, c] <= 0: continue
            B = frames(p[2], i, c); hit = lambda q: any(y - 1 <= q[0] <= y + h and x - 1 <= q[1] <= x + w for y, x, h, w in B); S.setdefault('blind', []).append(np.mean([hit(q) for q in itertools.product(range(H), range(H))]))
            for k in ('cover', 'slope', 'lime', 'cam'): S.setdefault(k, []).append(hit(peak(k, P, X[i], c)))
    return {k: round(float(np.mean(v)), 4) for k, v in S.items()}, len(S['cam'])
def inside(P, n=600, seed=6000):                                    # 坡有几成落在东西身上那一框里；后面是这一框占整张照片几成
    X, Y, p = shoot(seed, n); R = []
    for i in range(n):
        for c in range(4):
            if not Y[i, c]: continue
            m, g = bright(P, X[i], c), np.zeros((H, H), bool)
            for y, x, h, w in frames(p[2], i, c): g[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1] = 1
            R.append((m[g].sum() / m.sum(), g.mean()))
    return [round(float(v), 3) for v in np.mean(R, 0)]
def shaky(P, n, m=100):                                             # 同一张照片换两批随手盖的，指的是不是同一块
    X, Y, p = shoot(6000, m); return round(float(np.mean([lime(P, X[i], c, n, 11)[0][1:].argmax() == lime(P, X[i], c, n, 12)[0][1:].argmax() for i in range(m) for c in range(4) if Y[i, c]])), 3)
def fool(P, x, c, most=30):                                         # 顺着坡涂：每次挑最划算的一格，三个颜色各推到头；改口了就停。返回每一步涂了哪格、现在几分
    x = x.copy(); L = []; z = look(P, x[None])[0][0, c]; up = z < 0
    while len(L) < most and (z > 0) != up:
        g = slope(P, x[None], c)[0][0]; to = ((g > 0) == up).astype(float); s = (g * (to - x)).sum(0) * (1 if up else -1); s[[q[0] for q in L], [q[1] for q in L]] = -1; r, k = np.unravel_index(s.argmax(), s.shape); x[:, r, k] = to[:, r, k]; z = look(P, x[None])[0][0, c]; L.append((int(r), int(k), float(z)))
    return L, x

# ---------- 大的教小的：第10层的森林，教一棵只切几刀的树 ----------
def halves(s, n=100): p = pick(rng(400 + s), N, N); return np.array(p[:n]), np.array(p[n:])      # 100 只来学，242 只来考
def forest(I, s, B=100):                                            # 只拿这 100 只种，每棵发一份放回去再抽的；四个尺寸，每刀随便给一个
    O = []
    for b in range(B): r = rng(1000 * (50 + s) + b); K = np.array(sorted(I[int(r() * len(I))] for _ in I)); O.append(full(V, ONE, K, [0, 1, 2, 3], r, 1))
    return O
def ask(T, X):                                                      # 一棵树，一批一起问：每只落在哪片叶子，那儿三种各几成
    out = np.zeros((len(X), 3)); leaf = np.zeros(len(X), int); st = [(0, np.arange(len(X)))]
    while st:
        i, J = st.pop(); t = T[i]
        if t[0] < 0: out[J] = t[4]; leaf[J] = i
        else: m = X[J, t[2]] <= t[3]; st += [(t[0], J[m]), (t[1], J[~m])]
    return out, leaf
def vote(O, X): return np.mean([ask(T, X)[0] for T in O], 0)
def fake(I, s, n=1000): r = rng(900 + s); d = V[I].std(0) * .35; return np.array([V[I[int(r() * len(I))]] + d * [gauss(r) for _ in range(4)] for _ in range(n)])      # 造一批企鹅拿去问老师：随手抓一只学过的，四个尺寸各抖一抖
def cut(x, Y):                                                      # 一个尺寸上切在哪最好：两边各猜自己的平均，误差平方加起来最小
    o = np.argsort(x, kind='stable'); x, c = x[o], np.cumsum(Y[o], 0); n = np.arange(1, len(x))[:, None]; g = (c[:-1] ** 2 / n + (c[-1] - c[:-1]) ** 2 / (len(x) - n)).sum(1); g[x[1:] == x[:-1]] = -1
    k = int(g.argmax()); return (float(g[k]), float((x[k] + x[k + 1]) / 2)) if g[k] > 0 else (-1., None)
def small(X, Y, cuts):                                              # 只切几刀的树，每次切最划算的那一块；Y 是三种各几成，自己学就是 0 和 1，跟老师学就是老师说的
    def best(J):
        s = (np.cumsum(Y[J], 0)[-1] ** 2).sum() / len(J); b = (0., None, None)
        for j in range(4):
            g, t = cut(X[J, j], Y[J]) if len(J) > 1 else (-1., None)
            if t is not None and g - s > b[0] + 1e-9: b = (g - s, j, t)
        return b
    T = [[-1, -1, -1, 0., np.cumsum(Y, 0)[-1] / len(Y), np.arange(len(X))]]; Q = [best(T[0][5])]
    for _ in range(cuts):
        i = max((q for q in range(len(T)) if T[q][0] < 0), key=lambda q: Q[q][0])
        if Q[i][1] is None: break
        J, (_, j, t) = T[i][5], Q[i]; m = X[J, j] <= t; T[i][:4] = [len(T), len(T) + 1, j, t]
        for K in (J[m], J[~m]): T.append([-1, -1, -1, 0., np.cumsum(Y[K], 0)[-1] / len(K), K]); Q.append(best(K))
    return T
def lesson(s, cuts):                                                # 一回：老师、自己学、跟老师学，各错几只；学生和老师说法一样的几只
    I, J = halves(s); O = forest(I, s); q = vote(O, V[J]).argmax(1); Z = fake(I, s); a = ask(small(V[I], ONE[I], cuts), V[J])[0].argmax(1); b = ask(small(Z, vote(O, Z), cuts), V[J])[0].argmax(1); return [int((v != SP[J]).sum()) for v in (q, a, b)] + [int((a == q).sum()), int((b == q).sum())]

# ---------- 分账：四个尺寸排着队进场，24 种排法，每来一个，把握变多少就记在它头上 ----------
def share(O, I, x, c):                                              # 没进场的尺寸，挨个换成学过的那 100 只的，取平均
    v = {}
    for S in range(16): X = V[I].copy(); m = [j for j in range(4) if S >> j & 1]; X[:, m] = x[m]; v[S] = float(vote(O, X)[:, c].mean())
    R = []
    for o in itertools.permutations(range(4)):
        S, r = 0, [0.] * 4
        for j in o: r[j] = v[S | 1 << j] - v[S]; S |= 1 << j
        R.append(r)
    return v, R, np.mean(R, 0)

# ---------- 每枚图章最爱看什么：600 张照片里，哪一处最让它响 ----------
SEES = (3, 8, 12)                                                    # 三层图章，一次各看几格宽
def maps(P, X):                                                     # 三层各盖出来的图（头一层是留最大的以前）
    O = []
    for l in range(3):
        n, c, h = X.shape[:3]; q = np.pad(X, ((0, 0), (0, 0), (1, 1), (1, 1))); z = np.lib.stride_tricks.sliding_window_view(q, (3, 3), axis=(2, 3)).transpose(0, 2, 3, 1, 4, 5).reshape(n, h, h, c * 9) @ P[2 * l] + P[2 * l + 1]; X = (z * (z > 1e-12)).transpose(0, 3, 1, 2); O.append(X)
        if not l: X = X.reshape(n, 8, 12, 2, 12, 2).max((3, 5))
    return O
def window(l, r, k): return [(r - 1, k - 1), (2 * r - 3, 2 * k - 3), (2 * r - 5, 2 * k - 5)][l]      # 这一处看的是照片上哪一块：左上角是第几行、第几列
def likes(P, n=600, seed=6000, m=4):                                # 每枚图章最响的 m 张：第几张照片、在图上第几行第几列、多响；一张照片只算一回
    O = None
    for i in range(0, n, 100): q = [(a.reshape(100, a.shape[1], -1).max(2), a.reshape(100, a.shape[1], -1).argmax(2)) for a in maps(P, shoot(seed, 100, i)[0])]; O = q if O is None else [(np.r_[a, c], np.r_[b, d]) for (a, b), (c, d) in zip(O, q)]
    R = []
    for l, (v, at) in enumerate(O):
        for f in range(v.shape[1]): o = np.argsort(-v[:, f], kind='stable')[:m]; R.append([(int(i), *divmod(int(at[i, f]), 24 if not l else 12), float(v[i, f])) for i in o])
    return R

# ---------- 两种骗法：涂几格（fool）；每一格都只许动一点点 ----------
def nudge(P, x, c, eps, turns=20):                                  # 每格每种颜色最多动 eps，顺着坡挪 20 小步，往改口那边推
    up = look(P, x[None])[0][0, c] < 0; b = x.copy()
    for _ in range(turns): g = slope(P, b[None], c)[0][0]; b = np.clip(np.clip(b + (1 if up else -1) * eps / 5 * np.where(abs(g) > 1e-12, np.sign(g), 0), x - eps, x + eps), 0, 1)
    return b
def fooled(P, c=0, n=300, seed=6000, eps=(.02, .04, .06, .08, .1)):  # 改口的占几成：没说成有、有说成没；最后一列是同样大小、随手乱动的
    X = shoot(seed, n)[0]; z = np.concatenate([look(P, q)[0] for q in np.array_split(X, max(1, n // 100))])[:, c]; no, yes = np.flatnonzero(z < 0)[:60], np.flatnonzero(z > 0)[:60]; R = []
    for e in eps:
        turn = lambda I: np.mean([(look(P, nudge(P, X[i], c, e)[None])[0][0, c] > 0) != (z[i] > 0) for i in I]); D = Dice(9); wild = np.mean([(look(P, np.clip(X[i] + e * np.sign(D.u(3, H, H) - .5), 0, 1)[None])[0][0, c] > 0) != (z[i] > 0) for i in np.r_[no, yes]]); R.append((e, round(float(turn(no)), 3), round(float(turn(yes)), 3), round(float(wild), 3)))
    return R
def spots(P, n=300, seed=6000):                                     # 涂几格就改口：没说成有（最多 30 格）平均几格、几成骗成了；有说成没（最多 60 格）也一样
    X = shoot(seed, n)[0]; z = np.concatenate([look(P, q)[0] for q in np.array_split(X, max(1, n // 100))]); R = []
    for c in range(4): A = [fool(P, X[i], c)[0] for i in np.flatnonzero(z[:, c] < 0)[:100]]; B = [fool(P, X[i], c, 60)[0] for i in np.flatnonzero(z[:, c] > 0)[:100]]; R.append((round(float(np.mean([len(a) for a in A])), 2), round(float(np.median([len(a) for a in A])), 1), round(float(np.mean([a[-1][2] > 0 for a in A])), 3), round(float(np.mean([len(b) for b in B])), 2), round(float(np.mean([b[-1][2] < 0 for b in B])), 3)))
    return R

# ---------- 雪地网络：考得好，理由不对 ----------
def snowy(P, n=2000, seed=6000):                                    # 三种地面上，有企鹅的、没企鹅的各几张，它说有的各几张
    _, z, Y, p = test(P, seed, n); s, y = z[:, 0] > 0, Y[:, 0] > .5; return [[int(v.sum()) for v in (y & (p[0] == f), s & y & (p[0] == f), ~y & (p[0] == f), s & ~y & (p[0] == f))] for f in range(3)]
def credit(P, n=400, seed=6001):                                    # 雪地上的企鹅，它说有：加的分有几成来自企鹅身上那一框；这一框占整张照片几成
    X, Y, p = shoot(seed, n, 0, True); z, f, _ = look(P, X); R, S = [], []
    for i in np.flatnonzero((Y[:, 0] > .5) & (z[:, 0] > 0)): m = np.kron(np.maximum(np.tensordot(P[6][:, 0], f[i], 1), 0), np.ones((2, 2))); y, x, h, w = frames(p[2], i, 0)[0]; a = (slice(max(0, y - 1), y + h + 1), slice(max(0, x - 1), x + w + 1)); R.append(m[a].sum() / m.sum()); S.append(m[a].size / 576)
    return round(float(np.mean(R)), 3), round(float(np.mean(S)), 3), len(R)
def shares(s=1):                                                    # 242 只没学过的，照森林说的是哪种分三堆：四个尺寸的功劳（不管正负）各平均多少
    I, J = halves(s); O = forest(I, s); q = vote(O, V[J]).argmax(1); m = np.array([share(O, I, V[j], int(c))[2] for j, c in zip(J, q)]); return [abs(m[q == c]).mean(0).round(3).tolist() for c in range(3)]

NAME = ('嘴长', '嘴厚', '鳍长', '体重'); SHOT, FOX, SNOW, WHO, BIG = 514, 185, 233, 274, 260      # 页面上先放的：第几张照片（第 5 到 7 步、涂格子、雪地），跟着走的帽带，分账的金图
def rules(T, i=0): return [] if T[i][0] < 0 else [(NAME[T[i][2]], round(T[i][3], 2))] + rules(T, T[i][0]) + rules(T, T[i][1])      # 树上的几道题，从上到下、先左后右
def hops(O, x):                                                     # 一只企鹅，在每棵树上各要答几道题
    R = []
    for T in O:
        i = d = 0
        while T[i][0] >= 0: i, d = T[i][0] if x[T[i][2]] <= T[i][3] else T[i][1], d + 1
        R.append(d)
    return R

def many():
    A, B = load(); R0 = fresh(Dice(1)); print('四种问法，600 张照片，指到东西身上（外面一圈也算）的占几成，瞎指占几成；一共问了几回：', *points(A)); print('坡有几成落在东西身上，那一框占整张几成：练好的', inside(A), '；一步没练的', inside(R0))
    print('同一张照片换两批随手盖的，最要紧的是不是同一块：20、50、100、200 张', [shaky(A, n) for n in (20, 50, 100, 200)]); print('涂几格就改口（四样各：没有说成有，平均几格、中间那张几格、几成骗成；有说成没有，平均几格、几成骗成）', spots(A)); print('每格最多动多少，没说成有、有说成没、随手乱动，各几成改口', fooled(A))
    for k, P in (('正常练的', A), ('只在雪地上见过企鹅的', B)): h = test(P)[0]; g = test(P, 6001, 2000, True)[0]; print(k, '打乱了考：四问全对', round(float(h.all(1).mean()), 4), '企鹅这一问', round(float(h[:, 0].mean()), 4), '；照练的那样考', round(float(g.all(1).mean()), 4), round(float(g[:, 0].mean()), 4), '；雪地、石滩、海：有企鹅的几张、它说有、没有的几张、它说有', snowy(P), '；加的分有几成来自企鹅身上、那一框占几成', credit(P))
    print('四个尺寸的功劳，照森林说的是阿德利、帽带、金图分三堆', shares())
    for c in (1, 2, 3, 4): r = np.array([lesson(s, c) for s in range(100)]); print(f'100 种分法，切 {c} 刀：老师、自己学、跟老师学，各错几成', (r[:, :3].mean(0) / 242).round(3).tolist(), '；和老师说法一样的几成', (r[:, 3:].mean(0) / 242).round(3).tolist(), '；跟老师学更好、更差的几回', int((r[:, 2] < r[:, 1]).sum()), int((r[:, 2] > r[:, 1]).sum()))

if __name__ == '__main__':
    if 'save' in sys.argv: save()
    A, B = load(); x, Y, p = shoot(6000, 1, SHOT); x = x[0]; z = look(A, x[None])[0][0]; print('认照片的网络', sum(q.size for q in A), '个数；2,000 张没见过的照片，四问全对', round(float(test(A)[0].all(1).mean()), 4)); print(f'第 {SHOT} 张：四个分数', z.round(2), '，有几成把握', sig(z).round(4))
    for c in (0, 1): _, D = cover(A, x, c); w, *_, fit = lime(A, x, c); m, s = cam(A, x, c); g = bright(A, x, c); print(KIND[c], '：灰布盖在', SPOT[int(D.argmax())], '掉得最多', round(float(D.max()), 2), '剩', round(float(s - D.max()), 2), '；坡最陡', [int(v) for v in peak('slope', A, x, c)], round(float(g.max()), 2), '；画线最要紧的三块', [int(v) for v in np.argsort(-w[1:])[:3]], np.sort(w[1:])[::-1][:3].round(2), '说得通', round(float(fit), 3), '；账：加', round(float(m[m > 0].sum()), 2), '减', round(float(m[m < 0].sum()), 2), '底', A[7][c], '合计', round(float(s), 2))
    x = shoot(6000, 1, FOX)[0][0]; L, _ = fool(A, x, 0); print('只有一条鱼的照片，问有没有企鹅', round(float(look(A, x[None])[0][0, 0]), 2), '；一格一格涂', L, '；每格最多动 .06', round(float(look(A, nudge(A, x, 0, .06)[None])[0][0, 0]), 2))
    f, t, it, d = plan(6000, 1, SNOW)
    for k, a in (('雪地上的企鹅', (f, it)), ('搬到石滩上', (f * 0 + 1, it)), ('雪地，没有企鹅', (f, [(o & (q != 0), q, *v) for o, q, *v in it]))): x = paint(a[0], t, a[1], d); print(k, '：正常练的给', round(float(look(A, x)[0][0, 0]), 2), '，只在雪地上见过的给', round(float(look(B, x)[0][0, 0]), 2))
    I, J = halves(1); O = forest(I, 1); Z = fake(I, 1); a, b = small(V[I], ONE[I], 3), small(Z, vote(O, Z), 3); print('学 100 只考 242 只：老师、自己学、跟老师学各错', lesson(1, 3), '；100 棵树一共几片叶子', sum(t[0] < 0 for T in O for t in T), f'，第 {WHO} 只要答几道题', sum(hops(O, V[WHO])), '；自己挑的三道', rules(a), '；跟老师学的三道', rules(b))
    v, R, m = share(O, I, V[BIG], 2); R = np.array(R); print(f'第 {BIG} 只，森林说金图', round(v[15], 3), '，谁都没进场', round(v[0], 3), '；四个尺寸分账', m.round(3), '，换个排法，最少最多', R.min(0).round(2), R.max(0).round(2))
    if 'many' in sys.argv: many()
