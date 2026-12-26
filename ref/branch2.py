"""支线2 会看图的网络 的参考实现（需要 NumPy）。页面 branch2-stamp.html 里的数都和这里对得上。
python branch2.py         # 后面加 save：重新练一遍，把练好的数写进 data/strokes.txt 和 strokes.js；加 deep：把 2 到 40 层的 150 回重新练一遍，要十来分钟"""
import json, math, os, sys
import numpy as np
from common import rng, pick, gauss
from layer14 import BIG

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data', '')
ROWS = open(DATA + 'digits.txt').read().split(); Y = np.array([int(s[0]) for s in ROWS]); X = np.array([[int(c, 17) for c in s[1:]] for s in ROWS], float) / 16      # 1,797 张，8 × 8，每格 0 到 1
def split(seed=1): i = pick(rng(seed), len(Y), 1000); m = np.ones(len(Y), bool); m[i] = False; return np.array(i), np.where(m)[0]            # 1,000 张来学，797 张来考
LEARN, EXAM = split()

# ---------- 一枚小图章：九个数，盖在哪儿就和哪儿的九格乘一乘、加起来 ----------
STAMP = dict(left=[-1, 0, 1] * 3, top=[-1] * 3 + [0] * 3 + [1] * 3, slant=[0, 1, 1, -1, 0, 1, -1, -1, 0], edge=[-1] * 4 + [8] + [-1] * 4, blur=[1] * 9)
def patches(n, k=3): return np.array([[(r + a) * n + c + b for a in range(k) for b in range(k)] for r in range(n - k + 1) for c in range(n - k + 1)])      # 切成小纸片：一行一片，是哪几格
def press(img, w): n = int(round(len(img) ** .5)); return img[patches(n, 3)] @ np.asarray(w, float)                                        # Φ @ w：每一片一个数
PENG = BIG.ravel().astype(float)
def move(img, dr, dc): n = int(round(len(img) ** .5)); q = img.reshape(n, n); o = np.zeros_like(q); r = np.arange(n); a = r[(r - dr >= 0) & (r - dr < n)]; b = r[(r - dc >= 0) & (r - dc < n)]; o[np.ix_(a, b)] = q[np.ix_(a - dr, b - dc)]; return o.ravel()

# ---------- 识字：12 × 12 的板子，24 枚 5 × 5 的图章，每枚只留最像的那一格，再合成 10 个答案 ----------
H, K = 12, 24
def board(x, dr=0, dc=0): q = np.zeros((len(x), H, H)); q[:, 2 + dr:10 + dr, 2 + dc:10 + dc] = x.reshape(-1, 8, 8); return q.reshape(len(x), -1)      # 数字放在正中，挪几格
def spin(x, deg):                                                  # 绕着正中转 deg 度，格子之间按远近匀一匀
    q = np.zeros((len(x), 14, 14)); q[:, 3:11, 3:11] = x.reshape(-1, 8, 8); a = math.radians(deg); c, s = math.cos(a), math.sin(a); R = np.zeros((len(x), H, H))
    for r in range(H):
        for k in range(H):
            u, v = r - 5.5, k - 5.5; i, j = c * u - s * v + 6.5, s * u + c * v + 6.5
            if 0 <= i <= 13 and 0 <= j <= 13: m, n = min(12, int(i)), min(12, int(j)); f, g = i - m, j - n; R[:, r, k] = (1 - f) * (1 - g) * q[:, m, n] + (1 - f) * g * q[:, m, n + 1] + f * (1 - g) * q[:, m + 1, n] + f * g * q[:, m + 1, n + 1]
    return R.reshape(len(x), -1)
MIX = np.array(pick(rng(77), H * H, H * H))                         # 打乱：每张图都按同一个法子换格子
SEE = np.array([[(r + a - 2) * H + c + b - 2 if 0 <= r + a - 2 < H and 0 <= c + b - 2 < H else H * H for a in range(5) for b in range(5)] for r in range(H) for c in range(H)])      # 每个地方盖住哪 25 格，盖到外面的算 0

def fresh(seed=1): r = rng(seed); return dict(w=np.array([[gauss(r) * .3 / 5 for _ in range(K)] for _ in range(25)]), b=np.zeros(K), W=np.array([[gauss(r) * .3 / np.sqrt(K) * .5 for _ in range(10)] for _ in range(K)]), B=np.zeros(10))
def look(p, x):                                                     # 每枚图章：最像的地方有多像，在哪；十个答案各几分
    A = np.concatenate([x, np.zeros((len(x), 1))], 1)[:, SEE]; h = np.maximum(A @ p['w'] + p['b'], 0); at = h.argmax(1); m = np.take_along_axis(h, at[:, None], 1)[:, 0]; return A, at, m, m @ p['W'] + p['B']
def soft(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def slope(p, x, y, wd=.001):
    n = len(x); A, at, m, z = look(p, x); g = soft(z); g[np.arange(n), y] -= 1; g /= n; d = (g @ p['W'].T) * (m > 0); return dict(w=np.einsum('nk,nkp->pk', d, A[np.arange(n)[:, None], at]) + wd * p['w'], b=d.sum(0), W=m.T @ g + wd * p['W'], B=g.sum(0))
def lslope(p, x, y): g = soft(x @ p['V'] + p['c']); g[np.arange(len(x)), y] -= 1; g /= len(x); return dict(V=x.T @ g, c=g.sum(0))
def wrong(p, x, y): return int(((look(p, x)[3] if 'w' in p else x @ p['V'] + p['c']).argmax(1) != y).sum())
def train(p, how, x, y, eta, turns=20, seed=5, test=None):          # 一次看 20 张，带着九成的惯性走；每看完一轮考一次
    r = rng(seed); v = {k: 0 * a for k, a in p.items()}; log = []
    for _ in range(turns):
        o = pick(r, len(x), len(x))
        for s in range(0, len(x), 20):
            g = how(p, x[o[s:s + 20]], y[o[s:s + 20]])
            for k in p: v[k] = .9 * v[k] - eta * g[k]; p[k] = p[k] + v[k]
        if test: log.append(wrong(p, *test))
    return p, log
def learn(seed=1, i=LEARN, t=EXAM, mix=None): x, e = board(X[i]), board(X[t]); x, e = (x, e) if mix is None else (x[:, mix], e[:, mix]); return train(fresh(seed), slope, x, Y[i], .05, test=(e, Y[t]))
def line(i=LEARN, mix=None): x = board(X[i]); return train(dict(V=np.zeros((H * H, 10)), c=np.zeros(10)), lslope, x if mix is None else x[:, mix], Y[i], .1)[0]
SHAPE = (('w', (25, K)), ('b', (K,)), ('W', (K, 10)), ('B', (10,)), ('V', (H * H, 10)), ('c', (10,)), ('w2', (25, K)), ('b2', (K,)), ('W2', (K, 10)), ('B2', (10,)))
def load():                                                         # 练好的数：图章网络、直接画线、打乱以后重新练的图章网络
    a = np.loadtxt(DATA + 'strokes.txt'); o = {}; i = 0
    for k, s in SHAPE: n = int(np.prod(s)); o[k] = a[i:i + n].reshape(s); i += n
    return {k: o[k] for k in 'wbWB'}, {k: o[k] for k in 'Vc'}, {k: o[k + '2'] for k in 'wbWB'}
NEAR, FAR = [(0, 1), (0, -1), (1, 0), (-1, 0)], [(0, 2), (0, -2), (2, 0), (-2, 0)]; TURN = list(range(0, 181, 15))
def shifts(p): return [wrong(p, board(X[EXAM], a, b), Y[EXAM]) for a in range(-2, 3) for b in range(-2, 3)]      # 上下左右各挪 −2 到 2 格，797 张错几张

# ---------- 叠起来：最上面一格，看得见底下多大一块 ----------
def view(steps):                                                    # c 是 3 × 3 的图章，p 是 2 × 2 留最大；从上往下倒着数
    n = 1
    for s in reversed(steps): n = n + 2 if s == 'c' else n * 2
    return n

# ---------- 叠太深：一层 32 个数，一层接一层；near 是抄近路，输出 = 输入 + 改动 ----------
def stack(L, near, seed, wide=32):
    r = rng(seed); D = [64] + [wide] * L; return [np.array([[gauss(r) for _ in range(D[l + 1])] for _ in range(D[l])]) * math.sqrt(2 / D[l]) / (L if near and l else 1) for l in range(L)], np.array([[gauss(r) for _ in range(10)] for _ in range(wide)]) * .5 / math.sqrt(wide)
def flow(x, W, near, b=None):
    A = [x]
    for l, w in enumerate(W): u = np.maximum(A[-1] @ w + (b[l] if b else 0), 0); A.append(u + A[-1] if near and l else u)
    return A
def tell(L, near, seed=1):                                          # 还没开始练：传到每一层，拿“离哪个数字的平均最近”来认，1,000 张错几张
    x, y = X[LEARN], Y[LEARN]; o = []
    for h in flow(x, stack(L, near, seed)[0], near): M = np.array([h[y == k].mean(0) for k in range(10)]); o.append(int((((h[:, None] - M) ** 2).sum(2).argmin(1) != y).sum()))
    return o
def deep(L, near, eta, seed, turns=20):                             # 真的练：1,000 张，一次 50 张，步子慢慢变小。返回学过的、没见过的各错几张
    W, O = stack(L, near, seed); b = [np.zeros(32) for _ in W]; c = np.zeros(10); V = [0 * w for w in W]; U = [0 * q for q in b]; VO, Vc = 0 * O, 0 * c; r = rng(seed + 100); x, y = X[LEARN], Y[LEARN]; T = turns * 20; k = 0
    for _ in range(turns):
        o = pick(r, 1000, 1000)
        for s in range(0, 1000, 50):
            i = o[s:s + 50]; A = flow(x[i], W, near, b); d = soft(A[-1] @ O + c); d[np.arange(50), y[i]] -= 1; d /= 50; e = eta * (1 - k / T); k += 1; gO, gc = A[-1].T @ d, d.sum(0); d = d @ O.T
            for l in range(L - 1, -1, -1): q = d * (A[l] @ W[l] + b[l] > 0); g = A[l].T @ q; d = q @ W[l].T + (d if near and l else 0); V[l] = .9 * V[l] - e * g; U[l] = .9 * U[l] - e * q.sum(0); W[l] = W[l] + V[l]; b[l] = b[l] + U[l]
            VO = .9 * VO - e * gO; Vc = .9 * Vc - e * gc; O = O + VO; c = c + Vc
    f = lambda x, y: int(((flow(x, W, near, b)[-1] @ O + c).argmax(1) != y).sum()); return f(x, y), f(X[EXAM], Y[EXAM])
DEPTH = (2, 5, 10, 20, 40); DEEP = ((2, .02, .02), (5, .1, .02), (10, 2.32, .04), (20, 22.44, .04), (40, 67.2, .02))      # 练完，学过的错百分之几：几层、一层接一层、抄近路（后面加 deep 跑出来的）

# 一百多万张照片、一千类，猜五个都没中的比例（ILSVRC 每年第一名；人是练过以后看 1,500 张）
YEAR = ((2010, 28.2, 0), (2011, 25.8, 0), (2012, 16.4, 8), (2013, 11.7, 8), (2014, 6.7, 22), (2015, 3.57, 152)); HUMAN = 5.1

def save():
    p, log = learn(); q = line(); m, _ = learn(mix=MIX); a = np.concatenate([p[k].ravel() for k in 'wbWB'] + [q[k].ravel() for k in 'Vc'] + [m[k].ravel() for k in 'wbWB']); s = [f'{v:.4f}' for v in a]
    open(DATA + 'strokes.txt', 'w').write('\n'.join(s) + '\n'); open(DATA + 'strokes.js', 'w').write('/* 支线2 练好的 ' + f'{len(s):,}' + ' 个数，和 strokes.txt 是同一份：图章网络 874 个，直接画线 1,450 个，打乱格子以后重新练的图章网络 874 个。怎么练的在 ref/branch2.py */\nwindow.STROKES=[' + ','.join(v.replace('0.', '.', 1) if v.startswith(('0.', '-0.')) else v for v in s) + '];\n'); return log

if __name__ == '__main__':
    if 'save' in sys.argv: print('重新练了一遍，每一轮没见过的错几张', save())
    f = lambda a, d=3: ' '.join(f'{v:.{d}f}' for v in np.ravel(a)); p, q, m = load(); x, y, n = X[EXAM], Y[EXAM], len(EXAM)
    print('企鹅', int(PENG.sum()), '格是亮的；切成', len(patches(24)), '片；一枚图章 10 个数，全连上要', len(patches(24)) * 577, '个')
    for k, w in STAMP.items(): v = press(PENG, w); print(f'  {k}：最大 {v.max():.0f}，最小 {v.min():.0f}，亮的 {int((v > 0).sum())} 格，暗的 {int((v < 0).sum())} 格')
    w = STAMP['left']; print('  挪两格再盖，和盖完再挪两格，差', abs(press(move(PENG, 0, -2), w).reshape(22, 22)[:, :20] - press(PENG, w).reshape(22, 22)[:, 2:]).max())
    print('没见过的', n, '张：图章网络错', wrong(p, board(x), y), f'{wrong(p, board(x), y) / n:.1%}', '直接画线错', wrong(q, board(x), y), f'{wrong(q, board(x), y) / n:.1%}', '；学过的各错', wrong(p, board(X[LEARN]), Y[LEARN]), wrong(q, board(X[LEARN]), Y[LEARN]))
    for t, S in (('挪一格', NEAR), ('挪两格', FAR)): print(f'  {t}：', [(s, wrong(p, board(x, *s), y), wrong(q, board(x, *s), y)) for s in S], [f'{np.mean([wrong(z, board(x, *s), y) for s in S]) / n:.1%}' for z in (p, q)])
    print('  上下左右各挪 −2 到 2 格：图章网络', shifts(p), '直接画线', shifts(q))
    print('  转几度：', [(d, wrong(p, spin(x, d), y), wrong(q, spin(x, d), y)) for d in TURN]); r = line(mix=MIX); print('  打乱格子，重新练：图章网络错', wrong(m, board(x)[:, MIX], y), '直接画线错', wrong(r, board(x)[:, MIX], y))
    print('一格看得见多大：', {s: view(s) for s in ('c', 'cc', 'ccc', 'cpc', 'cpcpc', 'ccpccpcc', 'cpcpcpc')})
    for L in (20, 40): print(f'{L} 层，还没练，传到每一层错几张：一层接一层', tell(L, 0)[::5], '抄近路', tell(L, 1)[::5])
    if 'many' in sys.argv:
        R = []
        for s in range(1, 11): i, t = split(s); a, _ = learn(s, i, t); b = line(i); c, _ = learn(s, i, t, MIX); R.append([[wrong(z, board(X[t]), Y[t]), np.mean([wrong(z, board(X[t], *u), Y[t]) for u in NEAR]), np.mean([wrong(z, board(X[t], *u), Y[t]) for u in FAR])] for z in (a, b)] + [[wrong(c, board(X[t])[:, MIX], Y[t]), wrong(a, spin(X[t], 15), Y[t]), wrong(a, spin(X[t], 30), Y[t])]])
        print('换 10 种分法，平均错：', (np.mean(R, 0) / n * 100).round(1).tolist())
    if 'deep' in sys.argv:
        for L in DEPTH:
            for near in (0, 1):
                E = {e: [deep(L, near, e, s) for s in range(1, 6)] for e in (.01, .03, .1)}; b = min(E, key=lambda e: sum(v[0] for v in E[e])); print(f'{L} 层', '抄近路' if near else '一层接一层', '步子', b, '学过的错', [v[0] for v in E[b]], '没见过的错', [v[1] for v in E[b]], f'平均 {np.mean([v[0] for v in E[b]]) / 10:.1f}% 和 {np.mean([v[1] for v in E[b]]) / 7.97:.1f}%', flush=True)
