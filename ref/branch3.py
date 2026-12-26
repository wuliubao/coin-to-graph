"""支线3 会造样本的网络 的参考实现（需要 NumPy）。页面 branch3-forger.html 里的数都和这里对得上。
python branch3.py         # 后面加 save：六张网络重新练一遍（半分钟），把练好的数写进 data/forger.txt 和 forger.js；加 many：换几个开头再练，看这些数稳不稳"""
import math, os, sys
import numpy as np
from common import penguins
from branch2 import X, Y, LEARN, EXAM, board, look, soft, load as strokes

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data', ''); NE = len(EXAM)
sig = lambda z: 1 / (1 + np.exp(-z)); rms = lambda a, b: float(np.sqrt(((a - b) ** 2).mean()))

class Dice:                                                         # 和 NV.rng、NV.gauss 同一串随机数，一次吐一把，练起来快
    def __init__(s, seed): s.s = int(seed) & 0xffffffff
    def u(s, *n):
        m = int(np.prod(n)); F = np.uint64(0xffffffff); t = (s.s + np.arange(1, m + 1, dtype=np.uint64) * 0x6D2B79F5) & 0xffffffff; s.s = (s.s + m * 0x6D2B79F5) & 0xffffffff
        t = ((t ^ (t >> np.uint64(15))) * (t | np.uint64(1))) & F; t = ((t + (((t ^ (t >> np.uint64(7))) * (t | np.uint64(61))) & F)) & F) ^ t; return ((t ^ (t >> np.uint64(14))) & F).reshape(n) / 4294967296
    def g(s, *n): q = s.u(int(np.prod(n)), 2); return (np.sqrt(-2 * np.log(q[:, 0])) * np.cos(2 * np.pi * q[:, 1])).reshape(n)
    def deal(s, n):
        q = s.u(n); a = list(range(n))
        for i in range(n): j = i + int(q[i] * (n - i)); a[i], a[j] = a[j], a[i]
        return np.array(a)

# ---------- 会拐弯的网络：一层一层乘过去，中间每层拐一下，最后一层不拐 ----------
def fresh(sz, d): return [[d.g(a, b) / math.sqrt(a), np.zeros(b)] for a, b in zip(sz, sz[1:])]
def go(P, x, bend=np.tanh):                                         # 每一层拐弯前、拐弯后的数
    A, Z = [x], []
    for i, (W, b) in enumerate(P): z = A[-1] @ W + b; Z.append(z); A.append(bend(z) if i < len(P) - 1 else z)
    return A, Z
def back(P, A, Z, d, tan=lambda z, a: 1 - a ** 2):                  # 从最后一层的坡往回传：每层的坡，和对输入的坡
    G = []
    for i in range(len(P) - 1, -1, -1):
        if i < len(P) - 1: d = d * tan(Z[i], A[i + 1])
        G.append([A[i].T @ d, d.sum(0)]); d = d @ P[i][0].T
    return G[::-1], d
class Adam:                                                         # 支线1 那只橙色的
    def __init__(s, P, a=.9, b=.999): s.P, s.a, s.b, s.t = P, a, b, 0; s.m = [[0 * w for w in l] for l in P]; s.v = [[0 * w for w in l] for l in P]
    def step(s, G, lr):
        s.t += 1; e = lr * math.sqrt(1 - s.b ** s.t) / (1 - s.a ** s.t)
        for l, g, m, v in zip(s.P, G, s.m, s.v):
            for j in (0, 1): m[j] = s.a * m[j] + (1 - s.a) * g[j]; v[j] = s.b * v[j] + (1 - s.b) * g[j] ** 2; l[j] = l[j] - e * m[j] / (np.sqrt(v[j]) + 1e-8)

# ---------- 先压小，再猜回去。pull 是绳子拉多紧：0 是普通的自编码器，1 是变分的 ----------
def squeeze(k=2, pull=0, seed=1, mid=(48, 24), turns=600, lr=.003):
    x = X[LEARN]; d = Dice(seed); n = len(x); e = len(mid) + 1; P = fresh([64, *mid, k * (2 if pull else 1)], d) + fresh([k, *mid[::-1], 64], d); O = Adam(P); T = turns * (n // 100); t = 0
    for _ in range(turns):
        o = d.deal(n)
        for s in range(0, n, 100):
            b = x[o[s:s + 100]]; m = len(b); A, Z = go(P[:e], b); z = A[-1]
            if pull: mu, lv = z[:, :k], z[:, k:]; q = d.g(m, k); sd = np.exp(lv / 2); c = mu + sd * q          # 在小山里随手挑一点
            else: c = z
            B, R = go(P[e:], c); g, u = back(P[e:], B, R, (sig(B[-1]) - b) / m); f, _ = back(P[:e], A, Z, np.concatenate([u + pull * mu / m, u * q * sd / 2 + pull * (np.exp(lv) - 1) / 2 / m], 1) if pull else u); O.step(f + g, lr * (1 - .9 * t / T)); t += 1
    return P[:e], P[e:]
def code(E, x, k): z = go(E, x)[0][-1]; return z[:, :k], (np.exp(z[:, k:] / 2) if z.shape[1] > k else None)      # 山顶在哪、多宽；普通的没有宽
def paint(D, c): return sig(go(D, c)[0][-1])
def far(c, w): return float(((w ** 2 + c ** 2 - 1) / 2 - np.log(w)).sum(1).mean() / math.log(2))                  # 每座小山离标准的山多远（KL），比特
def cost(p, x): p = np.clip(p, 1e-12, 1 - 1e-12); return float(-(x * np.log2(p) + (1 - x) * np.log2(1 - p)).sum(1).mean())      # 画得有多不像，比特
def flat(x=X[LEARN]): m = x.mean(0); _, _, V = np.linalg.svd(x - m, full_matrices=False); return m, lambda k: V[:k].T * np.sign(V[:k].T.sum(0))      # 第11层那样直着压

STAMP = strokes()[0]
def read(v): p = soft(look(STAMP, board(np.clip(v, 0, 1)))[3]); return p.argmax(1), p.max(1)                         # 请支线2的图章网络来认
def sure(v): k, p = read(v); return float((p >= .9).mean()), np.bincount(k, minlength=10) / len(k)                    # 九成以上把握的占几成；各数字占几成
def near(c, q): return int((Y[LEARN][((q[:, None] - c[None]) ** 2).sum(2).argmin(1)] != Y[EXAM]).sum())
def gap(v): return float(np.sqrt(((v[:, None] - X[LEARN][None]) ** 2).mean(2)).min(1).mean())                         # 离最近的真图，每格差多少
def make(name, n, seed=50):                                         # 随手造 n 张：变分的照标准的山撒，普通的照它自己的平均和宽窄撒
    N = load(); E, D = N[name]; k = D[0][0].shape[0]; q = Dice(seed).g(n, k)
    if name[0] == 'v': return paint(D, q)
    c = code(E, X[LEARN], k)[0]; return paint(D, c.mean(0) + q @ np.linalg.cholesky(np.cov(c.T)).T)

# ---------- 涂花了，也能猜回来 ----------
def dirty(b, d, q=.2): m = d.u(*b.shape) < q; v = d.u(*b.shape) < .5; return np.where(m, v.astype(float), b)      # 每格两成机会，换成随手的黑或白
def mend(seed=1, h=32, turns=600, lr=.003):
    x = X[LEARN]; d = Dice(seed); P = fresh([64, h, 64], d); O = Adam(P); n = len(x); T = turns * (n // 100); t = 0
    for _ in range(turns):
        o = d.deal(n)
        for s in range(0, n, 100): b = x[o[s:s + 100]]; A, Z = go(P, dirty(b, d)); O.step(back(P, A, Z, (sig(A[-1]) - b) / len(b))[0], lr * (1 - .9 * t / T)); t += 1
    return P

# ---------- 两排灯：下排 64 盏是图，上排 32 盏藏着，同一排里不连线 ----------
def lamps(seed=2, nh=32, turns=200, lr=.05):
    d = Dice(seed); V = (X[LEARN] > .45).astype(float); n = len(V); W = .05 * d.g(64, nh); a = np.log((V.mean(0) + .01) / (1.01 - V.mean(0))); b = np.zeros(nh); m = [0 * W, 0 * a, 0 * b]; T = turns * (n // 50); t = 0
    for _ in range(turns):
        o = d.deal(n)
        for s in range(0, n, 50):
            v = V[o[s:s + 50]]; h = sig(v @ W + b); u = (d.u(*v.shape) < sig((d.u(*h.shape) < h) @ W.T + a)).astype(float); g = sig(u @ W + b); l = lr * (1 - .9 * t / T); t += 1                 # 只来回一趟
            m = [.5 * m[0] + l * ((v.T @ h - u.T @ g) / 50 - 2e-4 * W), .5 * m[1] + l * (v - u).mean(0), .5 * m[2] + l * (h - g).mean(0)]; W, a, b = W + m[0], a + m[1], b + m[2]
    return W, a, b
def dream(n, turns, seed=70, keep=()):                              # 从一团雪花开始，上下来回点
    W, a, b = load()['lamps']; d = Dice(seed); v = (d.u(n, 64) < .5).astype(float); o = {0: v}
    for t in range(1, turns + 1):
        h = (d.u(n, len(b)) < sig(v @ W + b)).astype(float); p = sig(h @ W.T + a); v = (d.u(n, 64) < p).astype(float)
        if t in keep: o[t] = p
    return o if keep else p

# ---------- 企鹅的嘴：三种，三座山（第5层） ----------
PG = penguins(); RAW = np.array([p['v'][:2] for p in PG]); SP = np.array([p['sp'] for p in PG]); M0, S0 = RAW.mean(0), RAW.std(0); Z = (RAW - M0) / S0
PI = np.bincount(SP) / len(SP); MU = np.array([Z[SP == k].mean(0) for k in range(3)]); CV = np.array([np.cov(Z[SP == k].T, bias=True) for k in range(3)])
def hill(x, m, c): d = x - m; return np.exp(-.5 * np.einsum('ni,ij,nj->n', d, np.linalg.inv(c), d)) / (2 * math.pi * math.sqrt(np.linalg.det(c)))
def real(x): return sum(PI[k] * hill(x, MU[k], CV[k]) for k in range(3))
def which(x): d = np.stack([np.einsum('ni,ij,nj->n', x - MU[k], np.linalg.inv(CV[k]), x - MU[k]) for k in range(3)], 1); return np.where(d.min(1) < 2 * math.log(100), d.argmin(1), 3)      # 像哪种；三个 99% 的圈都不沾，算四不像
def tally(x): return np.bincount(which(x), minlength=4)
GRID = np.stack(np.meshgrid(np.linspace(-4, 4, 161), np.linspace(-4, 4, 161)), 2).reshape(-1, 2); CELL = .05 ** 2
def best(m, s):                                                     # 假的是一座圆山：最好的鉴定师，对几成、罚几比特、对真的和假的平均说几成
    p, f = real(GRID), hill(GRID, np.asarray(m, float), s * s * np.eye(2)); q = p / (p + f); l = lambda v: np.log2(np.maximum(v, 1e-300)); return [float(v * CELL) for v in (np.maximum(p, f).sum() / 2, -(p * l(q) + f * l(1 - q)).sum() / 2, (p * q).sum(), (f * q).sum())]

# ---------- 两边轮着练：造假的 2 → 16 → 16 → 2，鉴定师 2 → 16 → 16 → 1 ----------
lean = lambda z: np.where(z > 0, z, .2 * z); lt = lambda z, a: np.where(z > 0, 1, .2)
def duel(turns, nd=5, ng=1, seed=1, lr=.005, n=64, at=()):          # nd、ng：每一轮鉴定师练几次，造假的练几次。一开始造出来的全挤在左下角
    d = Dice(seed); G, D = fresh([2, 16, 16, 2], d), fresh([2, 16, 16, 1], d); G[2][1] = G[2][1] - 1.9; og, od = Adam(G, .5, .9), Adam(D, .5, .9); T = Dice(99).g(200, 2); H = {}
    def see(t): f = go(G, T, lean)[0][-1]; H[t] = (f, tally(f), float(sig(go(D, Z, lean)[0][-1]).mean()), float(sig(go(D, f, lean)[0][-1]).mean()), [[w.copy() for w in l] for l in D])
    if 0 in at: see(0)
    for t in range(1, turns + 1):
        for _ in range(nd): i = (d.u(n) * len(Z)).astype(int); f = go(G, d.g(n, 2), lean)[0][-1]; A, R = go(D, np.concatenate([Z[i], f]), lean); od.step(back(D, A, R, (sig(A[-1]) - np.repeat([1., 0.], n)[:, None]) / n, lt)[0], lr)      # 真的说 1，假的说 0
        for _ in range(ng): A, R = go(G, d.g(n, 2), lean); B, Q = go(D, A[-1], lean); og.step(back(G, A, R, back(D, B, Q, (sig(B[-1]) - 1) / n, lt)[1], lt)[0], lr)      # 往鉴定师更信的那边挪
        if t in at: see(t)
    return H if at else (G, D)

# ---------- 先弄糊，再一步一步擦干净 ----------
def guess(x, a, s):                                                 # 糊成 a × 原来 + s × 雪花 的时候，猜它原来站在哪
    C = [a * a * CV[k] + s * s * np.eye(2) for k in range(3)]; w = np.stack([PI[k] * hill(x, a * MU[k], C[k]) for k in range(3)], 1); w = w / w.sum(1, keepdims=True); return sum(w[:, [k]] * (MU[k] + (x - a * MU[k]) @ np.linalg.solve(C[k], a * CV[k])) for k in range(3))
def blur(t, T=40): u = t / T * math.pi / 2; return math.cos(u), math.sin(u)                                          # 第 t 步：原来的留几成，雪花掺几成
def wipe(x, T=40):                                                  # 从第 T 步擦回第 0 步，每一步都记下来
    o = [x]
    for t in range(T, 0, -1): (a, s), (b, r) = blur(t, T), blur(t - 1, T); g = guess(x, a, s); x = b * g + r * (x - a * g) / s; o.append(x)
    return np.array(o)

# ---------- 练好的数 ----------
SIZE = [('ae2', [64, 48, 24, 2], [2, 24, 48, 64]), ('vae2', [64, 48, 24, 4], [2, 24, 48, 64]), ('ae10', [64, 48, 24, 10], [10, 24, 48, 64]), ('vae10', None, [10, 24, 48, 64]), ('mend', None, [64, 32, 64])]
def save():
    m, V = flat(); N = [m, V(2)]; T = squeeze(2, 3, 1); L = lambda P: [w for l in P for w in l]
    for (k, e, _), P in zip(SIZE, (squeeze(2, 0, 2), squeeze(2, 1, 5), squeeze(10, 0, 4), squeeze(10, 1, 3), ([], mend()))): N += (L(P[0]) if e else []) + L(P[1])
    W, a, b = lamps(); N += [W, a, b, paint(T[1], np.zeros((1, 2)))]; s = [f'{v:.3f}' for v in np.concatenate([np.ravel(v) for v in N])]; s = [v[1:] if v == '-0.000' else v for v in s]; print('绳子拉太紧：重画差', round(rms(paint(T[1], code(T[0], X[EXAM], 2)[0]), X[EXAM]), 3), '离标准的山', round(far(*code(T[0], X[LEARN], 2)), 4), '比特')
    open(DATA + 'forger.txt', 'w').write('\n'.join(s) + '\n'); open(DATA + 'forger.js', 'w').write('/* 支线3 练好的 ' + f'{len(s):,}' + ' 个数，和 forger.txt 是同一份，顺序见 ref/branch3.py 的 load。 */\nwindow.FORGER=[' + ','.join(v.replace('0.', '.', 1) if v.startswith(('0.', '-0.')) else v for v in s) + '];\n')
_N = {}
def load():                                                         # 直着压的平均和两个方向；普通 2、变分 2、普通 10、变分 10（只要后半截）；擦噪点的；两排灯；拉太紧时画的那张
    if _N: return _N
    a = np.loadtxt(DATA + 'forger.txt'); i = 0
    def t(*s): nonlocal i; n = int(np.prod(s)); v = a[i:i + n].reshape(s); i += n; return v
    P = lambda z: [[t(p, q), t(q)] for p, q in zip(z, z[1:])] if z else None
    _N['flat'] = (t(64), t(64, 2))
    for k, e, d in SIZE: _N[k] = (P(e), P(d))
    _N['lamps'] = (t(64, 32), t(64), t(32)); _N['tight'] = t(64); assert i == len(a); return _N

if __name__ == '__main__':
    if 'save' in sys.argv: save()
    N = load(); x, q = X[LEARN], X[EXAM]; m, V = flat(); pct = lambda v: ' '.join(f'{p:.1%}' for p in v)
    for k in (2, 10): U = V(k); print(f'直着压成 {k} 个数：没见过的每格差 {rms((q - m) @ U @ U.T + m, q):.3f}，认最近的错 {near((x - m) @ U, (q - m) @ U)}')
    for k, n in (('ae2', 2), ('vae2', 2), ('ae10', 10)): E, D = N[k]; c, w = code(E, x, n); e, r = code(E, q, n); print(f'{k}：没见过的每格差 {rms(paint(D, e), q):.3f}，认最近的错 {near(c, e)}', '' if w is None else f'，离标准的山 {far(c, w):.2f} 比特，山的平均宽 {w.mean():.3f}，一千座叠起来 平均 {c.mean(0).round(2)} 宽 {np.sqrt((w ** 2).mean(0) + c.var(0)).round(2)}')
    print('真的 797 张', f'{sure(q)[0]:.1%}', pct(sure(q)[1]), '离最近的学过的', round(gap(q), 3))
    for k in ('ae2', 'ae10', 'vae2', 'vae10'): v = make(k, 2000); s, h = sure(v); print(f'随手造 2,000 张 {k}：认得准的 {s:.1%}，各数字 {pct(h)}，离最近的真图 {gap(v):.3f}')
    v = paint(N['ae2'][1], Dice(50).g(2000, 2)); print('普通的照标准的山撒', f'{sure(v)[0]:.1%}', pct(sure(v)[1])); d = dirty(q, Dice(60)); f = paint(N['mend'][1], d); print('涂花：每格差', round(rms(d, q), 3), '擦完', round(rms(f, q), 3), '认错', [int((read(v)[0] != Y[EXAM]).sum()) for v in (q, d, f)])
    o = dream(1000, 100, keep=(1, 2, 5, 10, 20, 50, 100)); print('两排灯来回几趟，认得准几成', {t: f'{sure(v)[0]:.0%}' for t, v in o.items()})
    for a, s in (((3, 3), .4), ((1, 1), .5), ((0, 0), .5), ((0, 0), 1)): print('假山在', a, '宽', s, '最好的鉴定师', [round(v, 3) for v in best(a, s)])
    print('真的份额', pct(PI), '四不像', int(tally(Z)[3])); at = (0, 10, 25, 50, 100, 150, 200, 250, 300, 400, 500, 600)
    for w in ((5, 1, 1), (1, 5, 1)): print('鉴定师练', w[0], '次，造假的练', w[1], '次'); H = duel(600, *w, at=at); print('  ', {t: (h[1].tolist(), round(h[2], 2), round(h[3], 2)) for t, h in H.items()})
    f = wipe(Dice(80).g(300, 2)); print('擦 40 步', tally(f[-1]).tolist(), '每十步像三种的几只', [int(300 - tally(f[i])[3]) for i in (0, 10, 20, 30, 40)])
    if 'many' in sys.argv:
        for k, p in ((2, 0), (2, 1), (10, 0), (10, 1)):
            for s in range(1, 7): E, D = squeeze(k, p, s); c = code(E, x, k)[0]; z = Dice(50).g(2000, k); v = paint(D, z if p else c.mean(0) + z @ np.linalg.cholesky(np.cov(c.T)).T); print(k, '变分' if p else '普通', s, f'每格差 {rms(paint(D, code(E, q, k)[0]), q):.3f}，认得准 {sure(v)[0]:.1%}', flush=True)
        for s in range(1, 9): print('对着练', s, tally(duel(600, seed=s, at=(600,))[600][0]).tolist(), '反过来', tally(duel(600, 1, 5, seed=s, at=(600,))[600][0]).tolist())
