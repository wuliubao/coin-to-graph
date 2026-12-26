"""支线4 有记性的网络 的参考实现（需要 NumPy）。页面 branch4-memory.html 里的数都和这里对得上。
python branch4.py         # 后面加 save：八张小网络重新练一遍（一分钟），把练好的数写进 data/memory.txt 和 memory.js；加 many：把“头一枚记不记得住”那张表重新练一遍，要几分钟"""
import math, os, sys
import numpy as np
from branch3 import Dice, sig
from layer16 import deal as deal16, DEAL, NC

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data', '')
OH = lambda i, k: np.eye(k)[i]

# ---------- 两种网络，读一串东西。x 是 (第几步, 第几串, 几个数)；m 是遮罩，0 的地方记忆原样往下传 ----------
def fresh(kind, d, h, out, D, scale=1., keep=1.):                   # keep：遗忘门一开始开多大（S 形之前的数）
    k = 1 if kind == 'rnn' else 4; p = dict(W=D.g(d, h * k) * scale / math.sqrt(d), U=D.g(h, h * k) * scale / math.sqrt(h), b=np.zeros(h * k), V=D.g(h, out) * scale / math.sqrt(h), c=np.zeros(out))
    if k == 4: p['b'][:h] = keep
    return p
def run(p, x, s=None, m=None):                                      # 每一步的 (记忆 h, 传送带 C, 遗忘门 f, 写入门 i, 报出门 o, 要写的 g)；普通的只有 h
    n = len(p['V']); lstm = p['b'].size == 4 * n; h, c = s if s else (np.zeros((x.shape[1], n)),) * 2; K = [(h, c)]
    for t in range(len(x)):
        z = x[t] @ p['W'] + h @ p['U'] + p['b']; q = 1 if m is None else m[t][:, None]
        if lstm: f, i, o, g = sig(z[:, :n]), sig(z[:, n:2 * n]), sig(z[:, 2 * n:3 * n]), np.tanh(z[:, 3 * n:]); C = f * c + i * g; H = o * np.tanh(C); K.append((q * H + (1 - q) * h, q * C + (1 - q) * c, f, i, o, g, C))
        else: H = np.tanh(z); K.append((q * H + (1 - q) * h, h, H))
        h, c = K[-1][:2]
    return K
def back(p, x, K, dH, last=None, m=None):                           # 坡从后往前传。dH[t]：第 t 步的记忆往哪边动，罚得更多；last：最后一步的
    n = len(p['V']); lstm = p['b'].size == 4 * n; g = {k: 0 * p[k] for k in 'WUb'}; dh, dc = last if last else (np.zeros_like(K[0][0]),) * 2
    for t in range(len(x) - 1, -1, -1):
        if dH is not None: dh = dh + dH[t]
        h, c, q = K[t][0], K[t][1], 1 if m is None else m[t][:, None]; a = dh * q
        if lstm: _, _, f, i, o, u, C = K[t + 1]; T = np.tanh(C); e = dc * q + a * o * (1 - T * T); z = np.concatenate([e * c * f * (1 - f), e * u * i * (1 - i), a * T * o * (1 - o), e * i * (1 - u * u)], 1); dc = e * f + dc * (1 - q)
        else: z = a * (1 - K[t + 1][2] ** 2)
        g['W'] += x[t].T @ z; g['U'] += h.T @ z; g['b'] += z.sum(0); dh = z @ p['U'].T + dh * (1 - q)
    return g, (dh, dc)
class Adam:
    def __init__(s, p): s.t = 0; s.m = {k: 0 * v for k, v in p.items()}; s.v = {k: 0 * v for k, v in p.items()}
    def step(s, p, g, lr, r=1.):
        s.t += 1; e = lr * math.sqrt(1 - .999 ** s.t) / (1 - .9 ** s.t)
        for k in p: q = g[k] * r; s.m[k] = .9 * s.m[k] + .1 * q; s.v[k] = .999 * s.v[k] + .001 * q * q; p[k] = p[k] - e * s.m[k] / (np.sqrt(s.v[k]) + 1e-8)
def cut(*G, most=1.): n = math.sqrt(sum((v ** 2).sum() for g in G for v in g.values())); return min(1., most / n)      # 坡太大就剪短，方向不变

# ---------- 庄家的硬币（第16层）：5% 的机会偷偷换，作弊的八成出正面 ----------
def dealer(n, T, D):                                                # n 局，每局 T 下：用的是哪枚（1 是作弊）、是不是正面
    u = D.u(T, n, 2); s = (u[0, :, 0] < .5).astype(int); S, O = [], []
    for t in range(T): s = np.where(u[t, :, 0] < .05, 1 - s, s) if t else s; S.append(s); O.append((u[t, :, 1] < np.where(s, .8, .5)).astype(int))
    return np.array(S), np.array(O)
def exact(O):                                                       # 第16层那本账：一路记着
    b = np.full(O.shape[1], .5); B = []
    for t, o in enumerate(O): b = .05 + .9 * b if t else b; l = np.where(o, .8, .2); b = b * l / (b * l + (1 - b) * .5); B.append(b)
    return np.array(B)
def again(B):                                                       # 回头看
    s = B[-1]; S = [s]
    for b in B[-2::-1]: p = .05 + .9 * b; s = b * (.95 * s / p + .05 * (1 - s) / (1 - p)); S.append(s)
    return np.array(S[::-1])
def guess(p, O): return sig((np.array([k[0] for k in run(p, 2. * O[:, :, None] - 1)[1:]]) @ p['V'] + p['c'])[:, :, 0])
def watch(seed=1, turns=2000, n=32, T=60, lr=.01, at=()):           # 一格记忆，一共五个数
    D = Dice(seed); p = fresh('rnn', 1, 1, 1, D, .5); A = Adam(p); L = {}
    if 0 in at: L[0] = {k: v.copy() for k, v in p.items()}
    for k in range(turns):
        S, O = dealer(n, T, D); x = 2. * O[:, :, None] - 1; K = run(p, x); Q = np.array([q[0] for q in K[1:]]); e = ((sig((Q @ p['V'] + p['c'])[:, :, 0]) - S) / (n * T))[:, :, None]; g, _ = back(p, x, K, e @ p['V'].T); g['V'] = np.einsum('tnh,tno->ho', Q, e); g['c'] = e.sum((0, 1)); A.step(p, g, lr * (1 - .9 * k / turns), cut(g))
        if k + 1 in at: L[k + 1] = {a: v.copy() for a, v in p.items()}
    return L if at else p
def both(P, O):                                                     # 从前往后、从后往前各读一遍，两边的记忆合起来猜
    x = 2. * O[:, :, None] - 1; a = np.array([k[0] for k in run(P[0], x)[1:]]); b = np.array([k[0] for k in run(P[1], x[::-1])[1:]])[::-1]; return a, b, sig((a @ P[0]['V'] + b @ P[1]['V'] + P[0]['c'])[:, :, 0])
def ends(seed=3, h=2, turns=2000, n=32, T=60, lr=.01):
    D = Dice(seed); P = [fresh('rnn', 1, h, 1, D, .5) for _ in (0, 1)]; A = [Adam(q) for q in P]
    for k in range(turns):
        S, O = dealer(n, T, D); x = 2. * O[:, :, None] - 1; K = [run(P[0], x), run(P[1], x[::-1])]; a = np.array([q[0] for q in K[0][1:]]); b = np.array([q[0] for q in K[1][1:]])[::-1]; e = ((sig((a @ P[0]['V'] + b @ P[1]['V'] + P[0]['c'])[:, :, 0]) - S) / (n * T))[:, :, None]
        g = back(P[0], x, K[0], e @ P[0]['V'].T)[0]; G = back(P[1], x[::-1], K[1], (e @ P[1]['V'].T)[::-1])[0]; g['V'] = np.einsum('tnh,tno->ho', a, e); G['V'] = np.einsum('tnh,tno->ho', b, e); g['c'] = e.sum((0, 1)); G['c'] = 0 * P[1]['c']; r = cut(g, G); l = lr * (1 - .9 * k / turns); A[0].step(P[0], g, l, r); A[1].step(P[1], G, l, r)
    return P

# ---------- 头一枚，隔了好多下还记不记得 ----------
def first(kind, T, seed=1, h=8, turns=1500, n=64, lr=.01):
    D = Dice(seed); p = fresh(kind, 1, h, 1, D, 1. if kind == 'lstm' else .9, 5.); A = Adam(p)
    for k in range(turns): o = (D.u(T, n) < .5).astype(float); x = (2 * o - 1)[:, :, None]; K = run(p, x); q = K[-1][0]; e = ((sig((q @ p['V'] + p['c'])[:, 0]) - o[0]) / n)[:, None]; d = e @ p['V'].T; g, _ = back(p, x, K, None, (d, 0 * d)); g['V'] = q.T @ e; g['c'] = e.sum(0); A.step(p, g, lr * (1 - .9 * k / turns), cut(g))
    return p
def recall(p, T, seed=777, n=2000): o = (Dice(seed).u(T, n) < .5).astype(float); z = (run(p, (2 * o - 1)[:, :, None])[-1][0] @ p['V'] + p['c'])[:, 0]; return float(((z > 0) == (o[0] > .5)).mean())
def flip(p, T, seed=5, n=200):                                      # 只把头一枚翻个面，后面都不动：每一步的记忆差多少
    o = (Dice(seed).u(T, n) < .5).astype(float); x = (2 * o - 1)[:, :, None]; y = x.copy(); y[0] *= -1; j = 1 if p['b'].size > len(p['V']) else 0; return [float(np.sqrt(((a[j] - b[j]) ** 2).sum(1).mean())) for a, b in zip(run(p, x)[1:], run(p, y)[1:])]
TABLE = dict(rnn={5: 5, 10: 5, 20: 3, 40: 1, 80: 0}, lstm={5: 5, 10: 5, 20: 5, 40: 5, 80: 2})      # 隔几下、五回里几回记住了（后面加 many 跑出来的）

# ---------- 守夜的企鹅：洞里还剩几只。一件事三个数：往里还是往外（±1）、是不是风、是不是清空 ----------
def night(n, T, D, up=.55):
    u = D.u(T, n, 3); c = np.zeros(n); X, C = [], []
    for t in range(T): w = u[t, :, 1] < .3; z = (u[t, :, 2] < .04) & ~w; a = np.where(u[t, :, 0] < up, 1., -1.); a = np.where(~w & (c == 0), 1., a); c = np.where(z, 0, np.where(w, c, c + a)); X.append(np.stack([np.where(z, 0, a), w, z], 1).astype(float)); C.append(c.copy())
    return np.array(X), np.array(C)
def guard(kind='lstm', h=1, seed=3, turns=3000, n=64, T=40, lr=.01):
    D = Dice(seed); p = fresh(kind, 3, h, 1, D, 1. if kind == 'lstm' else .9, 3.); A = Adam(p)
    for k in range(turns): x, C = night(n, T, D); K = run(p, x); Q = np.array([q[0] for q in K[1:]]); e = ((sig((Q @ p['V'] + p['c'])[:, :, 0]) - (C > 0)) / (n * T))[:, :, None]; g, _ = back(p, x, K, e @ p['V'].T); g['V'] = np.einsum('tnh,tno->ho', Q, e); g['c'] = e.sum((0, 1)); A.step(p, g, lr * (1 - .9 * k / turns), cut(g))
    return p
def left(p, x): return (np.array([k[0] for k in run(p, x)[1:]]) @ p['V'] + p['c'])[:, :, 0]      # 大于 0：洞里还有
def inout(p, N): x = np.zeros((2 * N, 1, 3)); x[:N, 0, 0] = 1; x[N:, 0, 0] = -1; z = np.where(left(p, x)[N:, 0] < 0)[0]; return int(z[0]) + 1 if len(z) else 0      # 进 N 只，再一只一只出：第几只出来的时候说空了
ACT = {'进': (1, 0, 0), '出': (-1, 0, 0), '风往里': (1, 1, 0), '风往外': (-1, 1, 0), '清空': (0, 0, 1)}

# ---------- 读完一串，再写一串 ----------
DG = '零一二三四五六七八九'; CH = DG + '十百千'
def say(n):                                                         # 1 到 9999 怎么念
    s, z = '', False
    for u, v in (('千', 1000), ('百', 100), ('十', 10), ('', 1)):
        d = n // v % 10
        if d: s += ('零' if z else '') + DG[d] + u; z = False
        elif s: z = True
    return s[1:] if s.startswith('一十') else s
def pack(P):                                                        # 一对对 (读的, 写的)，补齐成方块；写的时候，上一个写了什么也喂进去
    n = len(P); T, U = max(len(a) for a, _ in P), max(len(b) for _, b in P) + 1; x, y, w, mx, my = np.zeros((T, n, 13)), np.zeros((U, n, 11)), np.zeros((U, n, 11)), np.zeros((T, n)), np.zeros((U, n))
    for j, (a, b) in enumerate(P):
        for t, c in enumerate(a): x[t, j, c] = mx[t, j] = 1
        for t, (c, d) in enumerate(zip(b + [10], [10] + b)): y[t, j, c] = my[t, j] = w[t, j, d] = 1
    return x, mx, w, y, my
def pairs(k): return [([CH.index(c) for c in say(n)], [int(c) for c in str(n)]) for n in k]
def digits(D, n, lo, hi): return [((D.u(int(l)) * 10).astype(int).tolist(),) * 2 for l in lo + (D.u(n) * (hi - lo + 1)).astype(int)]
def relay(more, seed=1, h=16, turns=4000, n=64, lr=.005):           # 一张网络读，一张网络写，中间只递过去 h 格记忆（传送带上的，和报出来的）
    D = Dice(seed); E = fresh('lstm', 13, h, 1, D); W = fresh('lstm', 11, h, 11, D); E = E | {'V': np.zeros((h, 0)), 'c': np.zeros(0)}; A, B = Adam(E), Adam(W); z = np.zeros((n, h)); draw = more(D)
    for k in range(turns):
        x, mx, w, y, my = pack(draw(n)); K = run(E, x, (z, z), mx); R = run(W, w, K[-1][:2], my); Q = np.array([q[0] for q in R[1:]]); s = Q @ W['V'] + W['c']; s = np.exp(s - s.max(2, keepdims=True)); e = (s / s.sum(2, keepdims=True) - y) * my[:, :, None] / n
        g, d = back(W, w, R, e @ W['V'].T, (z, z), my); g['V'] = np.einsum('tnh,tno->ho', Q, e); g['c'] = e.sum((0, 1)); G, _ = back(E, x, K, None, d, mx); G['V'], G['c'] = E['V'], E['c']; r = cut(g, G); l = lr * (1 - .95 * k / turns); A.step(E, G, l, r); B.step(W, g, l, r)
    return E, W
def write(E, W, P, most):                                           # 读完，一个一个往外写，写到“停”为止
    x, mx, *_ = pack(P); n = len(P); h = len(E['b']) // 4; z = np.zeros((n, h)); s = run(E, x, (z, z), mx)[-1][:2]; w = OH(np.full(n, 10), 11); O = []
    for _ in range(most): s = run(W, w[None], s)[-1][:2]; k = (s[0] @ W['V'] + W['c']).argmax(1); O.append(k); w = OH(k, 11)
    return [(o + [10]).index(10) and o[:(o + [10]).index(10)] or [] for o in np.array(O).T.tolist()]
ORDER = Dice(1).deal(9999) + 1; KNOWN, NEW = ORDER[:2000], ORDER[2000:]      # 学 2,000 个数，考剩下的 7,999 个
def numbers(): return relay(lambda D: lambda n: pairs(KNOWN[(D.u(n) * 2000).astype(int)]), seed=2)
def copies(): return relay(lambda D: lambda n: digits(D, n, 1, 12), turns=6000)

# ---------- 剪一刀：一格记忆，记住头一枚。u 是上一格留多少，w 是新来的算多少 ----------
CN, CT = 64, 40; CX = 2. * (Dice(3).u(CT, CN) < .5) - 1
def cliff(u, w, slope=True):                                        # 罚几比特，和两个方向的坡
    h = np.zeros(CN); H = [h]
    for x in CX: h = np.tanh(u * h + w * x); H.append(h)
    z = 4 * h * CX[0]; L = float(np.log2(1 + np.exp(-z)).mean())
    if not slope: return L
    d = -sig(-z) * 4 * CX[0] / CN / math.log(2); a = b = 0.
    for t in range(CT - 1, -1, -1): e = d * (1 - H[t + 1] ** 2); a += float((e * H[t]).sum()); b += float((e * CX[t]).sum()); d = e * u
    return L, a, b
def hike(clip, start=(2.2, 1.2), eta=.2, n=60):                     # 一步一步顺着坡走；clip 是坡最多算多大，0 是不剪
    u, w = start; P = [(u, w)]
    for _ in range(n): _, a, b = cliff(u, w); N = math.hypot(a, b); r = clip / N if clip and N > clip else 1; u, w = u - eta * a * r, w - eta * b * r; P.append((u, w))
    return P

# ---------- 练好的数 ----------
def flat(p, keys='WUbVc'): return [np.ravel(p[k]) for k in keys]
def save():
    E = ends(); Q, R = numbers(), copies(); N = flat(watch()) + flat(E[0]) + flat(E[1], 'WUbV') + flat(first('rnn', 40)) + flat(first('lstm', 40)) + flat(guard()) + flat(guard('rnn', 8, 2)); s = [f'{v:.4f}' for v in np.concatenate(N)] + [f'{v:.3f}' for v in np.concatenate([a for P in (Q, R) for a in flat(P[0], 'WUb') + flat(P[1])])]
    open(DATA + 'memory.txt', 'w').write('\n'.join(s) + '\n'); open(DATA + 'memory.js', 'w').write('/* 支线4 练好的 ' + f'{len(s):,}' + ' 个数，和 memory.txt 是同一份，顺序见 ref/branch4.py 的 load。 */\nwindow.MEMORY=[' + ','.join(v.replace('0.', '.', 1) if v.startswith(('0.', '-0.')) else v for v in s) + '];\n')
_N = {}
def load():                                                         # 庄家；两头各读一遍；记头一枚的普通网络和 LSTM；守夜的 LSTM 和普通网络；念数字；抄数字
    if _N: return _N
    a = np.loadtxt(DATA + 'memory.txt'); i = 0
    def t(*s): nonlocal i; n = int(np.prod(s)); v = a[i:i + n].reshape(s); i += n; return v
    def net(d, h, out, k=1, keys='WUbVc'): return {q: t(*dict(W=(d, h * k), U=(h, h * k), b=(h * k,), V=(h, out), c=(out,))[q]) for q in keys}
    _N['watch'] = net(1, 1, 1); _N['ends'] = [net(1, 2, 1), net(1, 2, 1, keys='WUbV')]; _N['first'] = [net(1, 8, 1), net(1, 8, 1, 4)]; _N['guard'] = [net(3, 1, 1, 4), net(3, 8, 1)]
    for k in ('numbers', 'copies'): E = net(13, 16, 1, 4, 'WUb'); E['V'] = np.zeros((16, 0)); _N[k] = (E, net(11, 16, 11, 4))
    assert i == len(a); return _N

if __name__ == '__main__':
    if 'save' in sys.argv: save()
    N = load(); f = lambda a, d=3: [round(float(v), d) for v in np.ravel(a)]; S, O = dealer(1000, 200, Dice(900)); B = exact(O); G = guess(N['watch'], O); acc = lambda q, S=S: float(((q > .5) == (S > .5)).mean()); fine = lambda q: float(-(S * np.log2(q) + (1 - S) * np.log2(1 - q)).mean())
    print('五个数', {k: f(v, 4) for k, v in N['watch'].items()}, '准的：正面加', round(.5 * math.log(1.6), 4), '反面加', round(.5 * math.log(.4), 4)); print('1,000 局 × 200 下：只看这一下', f'{acc(O):.1%}', '五个数', f'{acc(G):.1%}', '罚', round(fine(G), 4), '第16层的账', f'{acc(B):.1%}', '罚', round(fine(B), 4), '平均差', round(float(abs(G - B).mean()), 4))
    s, o = deal16(NC, DEAL); s, o = np.array(s)[:, None], np.array(o)[:, None]; b, g = exact(o), guess(N['watch'], o); print('第16层那 60 下：只看这一下', int((o == s).sum()), '五个数', int(((g > .5) == s).sum()), '那本账', int(((b > .5) == s).sum()), '最多差', round(float(abs(g - b).max()), 3)); H = watch(at=(0, 50, 100, 200, 400, 800, 1200, 2000)); print('练到第几步，罚几比特', {k: round(fine(guess(p, O)), 3) for k, p in H.items()})
    q = both(N['ends'], O)[2]; r = again(B); print('两头各读一遍', f'{acc(q):.1%}', '第16层回头看', f'{acc(r):.1%}'); q, r = both(N['ends'], o)[2], again(b); print('  那 60 下', int(((q > .5) == s).sum()), int(((r > .5) == s).sum()))
    for k, p in zip(('普通', 'LSTM'), N['first']): e = flip(p, 40); print(f'隔 40 下，{k}：记住头一枚 {recall(p, 40):.1%}，只翻头一枚，第 1、2、3、6、11、20、40 步的记忆差', [round(e[i], 4) for i in (0, 1, 2, 5, 10, 19, 39)])
    for k, p in (('普通', fresh('rnn', 1, 8, 1, Dice(1), .9)), ('LSTM', fresh('lstm', 1, 8, 1, Dice(1), 1., 5.))): e = flip(p, 40); print('  还没练', k, [round(e[i], 4) for i in (0, 1, 2, 5, 10, 19, 39)])
    print('传 50 下，每下留', {r: f'{r ** 50:.4g}' for r in (.8, .9, .95, 1, 1.05, 1.1, 1.2)}); L, R = N['guard']; x, C = night(500, 40, Dice(55)); x2, C2 = night(500, 200, Dice(55), .65)
    print('守夜 40 件事：LSTM', f'{((left(L, x) > 0) == (C > 0)).mean():.2%}', '普通', f'{((left(R, x) > 0) == (C > 0)).mean():.2%}', '最多', int(C.max()), '；200 件事', f'{((left(L, x2) > 0) == (C2 > 0)).mean():.2%}', f'{((left(R, x2) > 0) == (C2 > 0)).mean():.2%}', '最多', int(C2.max())); print('  进 N 只再一只一只出，第几只说空', {n: (inout(L, n), inout(R, n)) for n in (5, 9, 10, 12, 15, 20, 30, 40, 80)})
    c5 = run(L, np.array([[ACT['进']]] * 5, float))[-1][:2]; print('  洞里 5 只的时候', {k: f(run(L, np.array([[v]], float), c5)[1][2:6], 2) for k, v in ACT.items()}, 'C', f(c5[1]))
    E, W = N['numbers']; P = pairs(NEW); A = write(E, W, P, 6); bad = [(int(n), ''.join(map(str, a))) for n, a, (_, b) in zip(NEW, A, P) if a != b]; print('念数字：没学过的', len(NEW), '个，写错', len(bad), f'{len(bad) / len(NEW):.2%}', bad[:12]); print('  学过的错', sum(a != b for a, (_, b) in zip(write(E, W, pairs(KNOWN), 6), pairs(KNOWN))))
    E, W = N['copies']; print('抄数字，几位抄得一点不差', {n: round(float(np.mean([a == b for a, (_, b) in zip(write(E, W, Q, n + 2), Q)])), 3) for n in range(1, 13) for Q in [digits(Dice(500 + n), 1000, n, n)]})
    print('剪一刀：', [(c, [tuple(round(v, 2) for v in P[i]) for i in (1, 2, 5, 20, 60)], round(cliff(*P[-1], False), 3)) for c in (0, .5) for P in [hike(c)]])
    if 'many' in sys.argv:
        for kind in ('rnn', 'lstm'):
            for T in (5, 10, 20, 40, 80): r = [recall(first(kind, T, s), T) for s in range(1, 6)]; print('隔', T, '下', kind, [round(v, 3) for v in r], '记住了', sum(v > .99 for v in r), '回', flush=True)
