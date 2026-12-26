"""支线5 样本少怎么办 的参考实现（需要 NumPy）。页面 branch5-few.html 里的数都和这里对得上。
python branch5.py         # 后面加 save 和 Omniglot 仓库里 python 目录的位置：重新挑字，两套图章、两个开头重新练一遍（五分钟），写进 data/letters 和 data/few；加 many：100 桌字、每桌七种办法各来一遍，要二十来分钟"""
import base64, functools, math, os, sys
import numpy as np
from branch3 import Dice
from common import rng, pick, penguins

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data', '')

# ---------- 字：Omniglot 的手写字，每个 20 个人写，缩成 15 × 15 的黑白格子 ----------
def letters():                                                      # 前 100 个是考的，后 100 个是平时练的；字 × 人 × 15 × 15
    b = np.frombuffer(base64.b64decode(open(DATA + 'letters.txt').read()), np.uint8); return np.unpackbits(b)[:200 * 20 * 225].reshape(200, 20, 15, 15).astype(float)

# ---------- 看字的网络：三层，每层 16 枚 3 × 3 的图章；头两层盖完，2 × 2 格里留最大的 ----------
WIDE = (1, 16, 16, 16)
def fresh(D): return [q for a, b in zip(WIDE, WIDE[1:]) for q in (D.g(a * 9, b) * math.sqrt(2 / (a * 9)), np.zeros(b))]
def look(P, x):                                                     # 一批字，得一批 144 个数；第二个是回去的路上要用的
    x = x[:, None]; T = []
    for l in range(3):
        n, c, h, w = x.shape; q = np.zeros((n, c, h + 2, w + 2)); q[:, :, 1:-1, 1:-1] = x; A = np.lib.stride_tricks.sliding_window_view(q, (3, 3), axis=(2, 3)).transpose(0, 2, 3, 1, 4, 5).reshape(n, h, w, c * 9); z = A @ P[2 * l] + P[2 * l + 1]; on = z > 1e-12; y = (z * on).transpose(0, 3, 1, 2); at = None
        if l < 2: m, k = h // 2, w // 2; v = y[:, :, :2 * m, :2 * k].reshape(n, -1, m, 2, k, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, -1, m, k, 4); at = (v > v.max(4, keepdims=True) - 1e-12).argmax(4); x = np.take_along_axis(v, at[..., None], 4)[..., 0]
        else: x = y
        T.append((A, on, at, (n, c, h, w)))      # 练好的数只留三位小数，会碰上正好是 0、正好一样大的，差 1e-12 以内都算一样，免得换台机器走岔
    return x.reshape(len(x), -1), T
def back(P, T, g):                                                  # g：每个字的 144 个数往哪边动，罚得更多
    G = [None] * 6
    for l in (2, 1, 0):
        A, on, at, (n, c, h, w) = T[l]; f = on.shape[3]
        if at is None: d = g.reshape(n, f, h, w)
        else: m, k = h // 2, w // 2; v = np.zeros((n, f, m, k, 4)); np.put_along_axis(v, at[..., None], g[..., None], 4); d = np.zeros((n, f, h, w)); d[:, :, :2 * m, :2 * k] = v.reshape(n, f, m, k, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, f, 2 * m, 2 * k)
        d = d.transpose(0, 2, 3, 1) * on; G[2 * l] = np.tensordot(A, d, ((0, 1, 2), (0, 1, 2))); G[2 * l + 1] = d.sum((0, 1, 2))
        if l:
            e = (d @ P[2 * l].T).reshape(n, h, w, c, 3, 3); q = np.zeros((n, c, h + 2, w + 2))
            for a in range(3):
                for b in range(3): q[:, :, a:a + h, b:b + w] += e[:, :, :, :, a, b].transpose(0, 3, 1, 2)
            g = q[:, :, 1:-1, 1:-1]
    return G
class Adam:
    def __init__(s, P): s.t = 0; s.m = [0 * v for v in P]; s.v = [0 * v for v in P]
    def step(s, P, G, lr):
        s.t += 1; e = lr * math.sqrt(1 - .999 ** s.t) / (1 - .9 ** s.t)
        for i, g in enumerate(G): s.m[i] = .9 * s.m[i] + .1 * g; s.v[i] = .999 * s.v[i] + .001 * g * g; P[i] = P[i] - e * s.m[i] / (np.sqrt(s.v[i]) + 1e-8)
def soft(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def slide(x, a, b): q = np.zeros((len(x), 21, 21)); q[:, 3:18, 3:18] = x; i = np.arange(len(x))[:, None, None]; return q[i, np.arange(15)[None, :, None] + 3 - np.reshape(a, (-1, 1, 1)), np.arange(15)[None, None, :] + 3 - np.reshape(b, (-1, 1, 1))]      # 每张往下挪 a 格、往右挪 b 格，空出来的填 0
def learn(P, x, y, turns, lr, top=.01, D=None, far=2, way=5, at=()):  # 最上面加一层，一共 way 个答案。lr：图章的步子，0 就是不动；D 给了，就每一步都随手挪一挪
    P = [v.copy() for v in P]; V = [np.zeros((144, way)), np.zeros(way)]; A, B = Adam(P), Adam(V); n = len(x); L = {}
    for t in range(turns):
        if t in at: L[t] = ([v.copy() for v in P], [v.copy() for v in V])
        z = x if D is None else slide(x, *(D.u(2, n) * (2 * far + 1)).astype(int) - far); f, T = look(P, z); e = soft(f @ V[0] + V[1]); e[np.arange(n), y] -= 1; e /= n
        if lr: B0 = back(P, T, e @ V[0].T)
        B.step(V, [f.T @ e, e.sum(0)], top)
        if lr: A.step(P, B0, lr)
    if at: L[turns] = (P, V); return L
    return P, V
def right(P, V, x, y): return float(((look(P, x)[0] @ V[0] + V[1]).argmax(1) == y).mean())
def near(M, q): return ((q[:, None] - M[None]) ** 2).sum(2)          # 每个考题离每个样子多远（平方）

# ---------- 三把尺子以外的办法都在上面；下面是天天小考：随手抽五个字，各给一张，再考几张 ----------
def exam(P, F, way, q):                                             # F：way × (1 + q) 个字的 144 个数，每类头一张是样子。罚多少，对几成，每个数该往哪动
    f = F.reshape(way, 1 + q, -1); M, Q = f[:, 0], f[:, 1:].reshape(way * q, -1); y = np.repeat(np.arange(way), q); p = soft(-near(M, Q)); n = len(Q); L = float(-np.log(p[np.arange(n), y]).mean()); e = p.copy(); e[np.arange(n), y] -= 1; e /= n
    g = np.zeros_like(f); g[:, 0] = 2 * (e.T @ Q - e.sum(0)[:, None] * M); g[:, 1:] = (-2 * (e.sum(1, keepdims=True) * Q - e @ M)).reshape(way, q, -1); return L, float((p.argmax(1) == y).mean()), g.reshape(len(F), -1)
def drill(X, turns, seed=1, way=5, q=3, lr=3e-3, at=()):            # X：平时练的字，转四个方向当四个字用。页面上当场练的就是它
    r = rng(seed); D = Dice(seed + 100); P = fresh(D); A = Adam(P); X = np.concatenate([np.rot90(X, k, (2, 3)) for k in range(4)]); L = {}
    for t in range(turns):
        if t in at: L[t] = [v.copy() for v in P]
        x = np.concatenate([X[c][pick(r, 20, 1 + q)] for c in pick(r, len(X), way)]); f, T = look(P, x); _, _, g = exam(P, f, way, q); G = back(P, T, g); A.step(P, G, lr * (1 - .8 * t / turns))
    if at: L[turns] = P; return L
    return P

def study(X, turns=3000, n=100, lr=2e-3, seed=1):                   # 分类练：平时练的字有几个就当几类来认，练完最上面那层扔掉，只留图章
    D = Dice(seed); P = fresh(D); C = len(X); V = [D.g(144, C) * .05, np.zeros(C)]; A = Adam(P + V)
    for t in range(turns):
        y = (D.u(n) * C).astype(int); f, T = look(P, X[y, (D.u(n) * 20).astype(int)]); e = soft(f @ V[0] + V[1]); e[np.arange(n), y] -= 1; e /= n; Q = P + V; A.step(Q, back(P, T, e @ V[0].T) + [f.T @ e, e.sum(0)], lr * (1 - .9 * t / turns)); P, V = Q[:6], Q[6:]
    return P

# ---------- 三种搬法：帽带只抓到几只，画一条线 ----------
def line(x, y, k=None, lam=0, w0=(0, 0)):                           # 第一行代码 w = w0 + solve(ΦᵀKΦ + λI, ΦᵀK(y − Φw0))，两个未知数，直接解开：k 是每只说话有多响，lam 是拴多紧，w0 是拴在哪儿
    k = np.ones(len(x)) if k is None else k; a, b, d = k.sum() + lam, (k * x).sum(), (k * x * x).sum() + lam; p, q = (k * y).sum() + lam * w0[0], (k * x * y).sum() + lam * w0[1]; e, t = a * d - b * b, a + d
    return np.array([d * p - b * q, a * q - b * p]) / e if e > 1e-9 * t * t else np.array([a * p + b * q, b * p + d * q]) / t ** 2      # 几只鳍一样长，定不出斜率，取最小的那条
def off(w, x, y): return float(np.sqrt(((w[0] + w[1] * x - y) ** 2).mean()))
CASE = dict(fin=(2, 3, 200, 10, 1000, (0,)), bill=(0, 1, 44, 5, 1, (0, 2)))      # 横着哪个尺寸、竖着哪个、横着减几再除以几、竖着除以几、从哪几种借：鳍长猜体重，从阿德利借；嘴长猜嘴厚，把阿德利和金图混在一起借
@functools.cache
def birds(case):                                                    # 要认的 68 只帽带，和借来的那一群
    a, b, c, s, u, src = CASE[case]; B = penguins(); q = lambda k: (np.array([(p['v'][a] - c) / s for p in B if p['sp'] in k]), np.array([p['v'][b] / u for p in B if p['sp'] in k])); return q((1,)), q(src)
def ways(case, i, κ=.1, lam=3):                                     # 只靠自己这几只；整条照搬；借样本，借来的说话轻一点；拴在搬来的线旁边
    (x, y), (X, Y) = birds(case); w0 = line(X, Y); n = len(i); return dict(own=line(x[i], y[i]), copy=w0, mix=line(np.r_[x[i], X], np.r_[y[i], Y], np.r_[np.ones(n), np.full(len(X), κ)]), tie=line(x[i], y[i], None, lam, w0))
def borrow(case, n=3, times=2000, seed=60, **k):                    # 随手抓 n 只，别的帽带平均差多少
    (x, y), _ = birds(case); r = rng(seed); S = {}
    for _ in range(times):
        i = pick(r, len(x), n); o = np.setdiff1d(np.arange(len(x)), i)
        for m, w in ways(case, i, **k).items(): S.setdefault(m, []).append(off(w, x[o], y[o]))
    return {m: round(float(np.mean(v)) * CASE[case][4], 0 if case == 'fin' else 2) for m, v in S.items()}

# ---------- 好的开头：一条条起伏不一样的曲线，每条只给 5 个点；网络两层，每层 20 个 ----------
def sprout(D, h=20): return [D.g(1, h), D.g(h), D.g(h, h) / math.sqrt(h), np.zeros(h), D.g(h, 1) / math.sqrt(h), np.zeros(1)]
def bend(p, x): a = np.tanh(x @ p[0] + p[1][:, None]); b = np.tanh(a @ p[2] + p[3][:, None]); return a, b, b @ p[4] + p[5][:, None]      # x：第几条 × 第几个点 × 1
def tilt(p, x, y):                                                  # 平均差多少的平方，往哪边动会更差
    a, b, z = bend(p, x); e = 2 * (z - y) / x.shape[1]; s = lambda u, v: np.swapaxes(u, 1, 2) @ v; d = (e @ np.swapaxes(p[4], 1, 2)) * (1 - b * b); c = (d @ np.swapaxes(p[2], 1, 2)) * (1 - a * a); return [s(x, c), c.sum(1), s(a, d), d.sum(1), s(b, e), e.sum(1)]
def waves(D, n, k): u = D.u(n, 2 + k); A, f = .5 + 2.5 * u[:, 0], math.pi * u[:, 1]; x = 8 * u[:, 2:, None] - 4; return x, A[:, None, None] * np.sin(x + f[:, None, None]), A, f      # n 条，每条 k 个点：多高、早晚、点在哪
def begin(kind, seed=1, turns=8000, n=25, k=5, al=.05, lr=2e-3):    # mix：混在一起练；meta：专门练一个“走一步就到”的开头
    D = Dice(seed); p = sprout(D); A = Adam(p); R = lambda q: [np.repeat(v[None], n, 0) for v in q]; go = lambda q, g, s: [a - s * b for a, b in zip(q, g)]
    for t in range(turns):
        x, y, *_ = waves(D, n, 2 * k); P = R(p)
        if kind == 'mix': G = tilt(P, x, y)
        else: i, o = slice(k), slice(k, None); g = tilt(P, x[:, i], y[:, i]); G = tilt(go(P, g, al), x[:, o], y[:, o]); u, v = (tilt(go(P, G, s), x[:, i], y[:, i]) for s in (-1e-4, 1e-4)); G = [a - al * (b - c) / 2e-4 for a, b, c in zip(G, u, v)]      # 坡的坡：起点挪一点，那一步会变多少
        G = [v.mean(0) for v in G]; m = math.sqrt(sum((v ** 2).sum() for v in G)); A.step(p, [v * min(1, 5 / m) for v in G], lr * (1 - .9 * t / turns))
    return p
DOT = np.linspace(-4, 4, 81)
def walk(p, x, y, steps, al=.05):                                   # 从 p 出发，照这几个点走 steps 步，每一步的网络都留着
    q = [np.repeat(v[None], len(x), 0) for v in p]; L = [q]
    for _ in range(steps): q = [a - al * b for a, b in zip(q, tilt(q, x, y))]; L.append(q)
    return L
def miss(q, A, f): X = np.repeat(DOT[None, :, None], len(A), 0); return np.sqrt(((bend(q, X)[2] - A[:, None, None] * np.sin(X + f[:, None, None])) ** 2).mean((1, 2)))      # 整条曲线平均差多少

# ---------- 考卷：1,000 场，每场五个没见过的字，每个给 k 张样子，再各考一张；离谁的平均近就算谁 ----------
def quizzes(n=1000, way=5, k=1, seed=500):
    r = rng(seed)
    for _ in range(n): c = pick(r, 100, way); yield c, [pick(r, 20, k + 1) for _ in c]
def grade(F, k=1, n=1000, way=5):                                   # F：100 个字 × 20 个人 × 一把尺子量出来的数
    ok = 0
    for c, w in quizzes(n, way, k): M = np.array([F[a, b[:k]].mean(0) for a, b in zip(c, w)]); Q = np.array([F[a, b[k]] for a, b in zip(c, w)]); ok += int((near(M, Q).argmin(1) == np.arange(way)).sum())
    return round(ok / n / way, 3)
def rulers(X, S, G):                                                # 四把尺子：格子、支线2 从数字里学的图章、拿别的字分类练的、天天小考练的
    import branch2; p = branch2.load()[0]; x = X.reshape(-1, 15, 15); q = np.zeros((len(x), 19, 19)); q[:, 2:17, 2:17] = x; A = np.lib.stride_tricks.sliding_window_view(q, (5, 5), axis=(1, 2)).reshape(len(x), 225, 25); f = lambda v: v.reshape(*X.shape[:2], -1)
    return dict(px=f(x), num=f(np.maximum(A @ p['w'] + p['b'], 0).max(1)), cls=f(look(S, x)[0]), quiz=f(look(G, x)[0]))
def moved(X, far, n=1000):                                          # 还是数格子，样子上下左右挪一挪，最像的那一份算数
    ok = 0; m = range(-far, far + 1)
    for c, w in quizzes(n):
        S = np.array([X[a, b[0]] for a, b in zip(c, w)]); Q = np.array([X[a, b[1]] for a, b in zip(c, w)]); d = np.min([((Q[:, None] - slide(S, np.full(5, i), np.full(5, j))[None]) ** 2).sum((2, 3)) for i in m for j in m], 0); ok += int((d.argmin(1) == np.arange(5)).sum())
    return round(ok / n / 5, 3)
def table(t): r = rng(t); c = pick(r, 100, 5); return c, [pick(r, 20, 20) for _ in c]      # 桌上的五个字，20 个人的先后
def spread(F):                                                      # 摊到两个方向上（第11层的主成分），大小定成 1
    F = F - F.mean(0); w, U = np.linalg.eigh(F @ F.T); P = U[:, ::-1][:, :2] * np.sqrt(w[::-1][:2]); P = P * np.sign(P[abs(P).argmax(0), [0, 1]]); return P / abs(P).max()
def turned(P, R):                                                   # 摊开以后朝哪边都行，转一转、翻一翻，跟 R 那张图对齐，好看出谁走到哪儿去了
    B = []
    for f in (1, -1): Q = P * [1, f]; t = math.atan2((Q[:, 0] * R[:, 1] - Q[:, 1] * R[:, 0]).sum(), (Q * R).sum()); c, s = math.cos(t), math.sin(t); Z = Q @ np.array([[c, s], [-s, c]]); B.append(((Z * R).sum(), -f, Z))
    return max(B, key=lambda b: (b[0], -b[1]))[2]

# ---------- 练好的数 ----------
def omniglot(folder, name):                                         # 官方仓库 python 目录里的 images_background.zip（964 个字）、images_evaluation.zip（659 个字）；要装 Pillow
    import io, zipfile
    from PIL import Image
    z = zipfile.ZipFile(os.path.join(folder, f'images_{name}.zip')); L = sorted(n for n in z.namelist() if n.endswith('.png') and '__MACOSX' not in n)
    X = np.array([1. - np.asarray(Image.open(io.BytesIO(z.read(n))).convert('1'), float) for n in L]).reshape(-1, 15, 7, 15, 7).mean((2, 4)).reshape(-1, 20, 15, 15) > .3; return X, [L[i].split('/')[1] for i in range(0, len(L), 20)]
def cut(folder):                                                    # 挑字：考的从 20 套没练过的字母里各抽 5 个，平时练的另外抽 100 个；盲文不要，平均涂不到 14 格的也不要
    A = []
    for name, per, seed in (('evaluation', 5, 41), ('background', 4, 42)):
        X, book = omniglot(folder, name); ink = X.sum((2, 3)).mean(1); r = rng(seed); out = []
        for a in sorted(set(book) - {'Braille'}): k = [i for i, b in enumerate(book) if b == a and ink[i] >= 14]; out += [k[j] for j in pick(r, len(k), min(per, len(k)))]
        A.append(X[out if len(out) <= 100 else [out[j] for j in sorted(pick(r, len(out), 100))]])
    return base64.b64encode(np.packbits(np.concatenate(A).reshape(-1)).tobytes()).decode()
def save(folder):
    c = cut(folder); open(DATA + 'letters.txt', 'w').write(c + '\n'); open(DATA + 'letters.js', 'w').write("/* 支线5 的手写字：Omniglot（Lake 等，2015，MIT 许可）里挑的 200 个，每个 20 个人写，缩成 15 × 15 的黑白格子，一格一位。和 letters.txt 是同一份。 */\nwindow.LETTERS='" + c + "';\n")
    B = omniglot(folder, 'background')[0].astype(float); P = [study(B), drill(B, 6000, way=20, q=4, lr=2e-3), begin('mix'), begin('meta')]; s = [f'{v:.3f}' for v in np.concatenate([a.ravel() for p in P[:2] for a in p])] + [f'{v:.4f}' for v in np.concatenate([a.ravel() for p in P[2:] for a in p])]
    open(DATA + 'few.txt', 'w').write('\n'.join(s) + '\n'); open(DATA + 'few.js', 'w').write('/* 支线5 练好的 ' + f'{len(s):,}' + ' 个数，和 few.txt 是同一份，顺序见 ref/branch5.py 的 load。 */\nwindow.FEW=[' + ','.join(v.replace('0.', '.', 1) if v.startswith(('0.', '-0.')) else v for v in s) + '];\n')
def load():                                                         # 分类练的图章、小考练的图章、混着练的开头、专门练的开头
    a = np.loadtxt(DATA + 'few.txt'); i = 0; o = []
    for sh in [[q for c, f in zip(WIDE, WIDE[1:]) for q in ((c * 9, f), (f,))]] * 2 + [[(1, 20), (20,), (20, 20), (20,), (20, 1), (1,)]] * 2:
        p = []
        for s in sh: n = int(np.prod(s)); p.append(a[i:i + n].reshape(s)); i += n
        o.append(p)
    assert i == len(a); return o

# ---------- 几种练法各对几成：随手抽一桌五个字，每个给 k 张，拿最后 10 个人写的考 ----------
KS, TURNS = (1, 2, 5, 10), dict(raw=100, shift=200, top=100, all=100, both=200)
def lesson(way, S, x, y, seed, at=()):                              # 从头练；从头练加挪一挪；搬过来只练最上面；全都练；全都练加挪一挪
    P = S if way in ('top', 'all', 'both') else fresh(Dice(seed)); return learn(P, x, y, TURNS[way], 0 if way == 'top' else 3e-3, D=Dice(seed + 1) if way in ('shift', 'both') else None, at=at)
def many(n=100):
    X = letters(); S, G = load()[:2]; R = {}
    for t in range(n):
        c, w = table(9000 + t); q = np.array([X[a, i] for a, b in zip(c, w) for i in b[10:]]); qy = np.repeat(np.arange(5), 10)
        for k in KS:
            x = np.array([X[a, i] for a, b in zip(c, w) for i in b[:k]]); y = np.repeat(np.arange(5), k)
            for m in TURNS: R.setdefault(m, {}).setdefault(k, []).append(right(*lesson(m, S, x, y, t), q, qy))
            for m, P in (('avg', S), ('quiz', G)): f = look(P, x)[0].reshape(5, k, -1).mean(1); R.setdefault(m, {}).setdefault(k, []).append(float((near(f, look(P, q)[0]).argmin(1) == qy).mean()))
        if t % 10 == 9: print(t + 1, '桌', {m: [round(float(np.mean(v)), 3) for v in d.values()] for m, d in R.items()}, flush=True)

if __name__ == '__main__':
    if 'save' in sys.argv: save(sys.argv[sys.argv.index('save') + 1])
    if 'many' in sys.argv: many(); sys.exit()
    X = letters(); S, G, M0, M1 = load(); F = rulers(X[:100], S, G)
    for n, f in F.items(): print('五选一，1,000 场', n, {k: grade(f, k) for k in (1, 2, 3, 5, 10)}, '二十选一', grade(f, 1, 300, 20))
    print('还是数格子，挪 1、2、3 格', [moved(X[:100], f) for f in (1, 2, 3)])
    L = drill(X[100:], 600, at=(0, 50, 100, 200, 300, 400, 500, 600)); print('当场练的小考', {t: grade(look(P, X[:100].reshape(-1, 15, 15))[0].reshape(100, 20, -1)) for t, P in L.items()})
    for c in CASE: print('随手抓几只帽带，2,000 回，平均差多少', c, {n: borrow(c, n) for n in (3, 5, 10)}, '拴松一点、紧一点', {l: borrow(c, 3, lam=l)['tie'] for l in (.03, .1, .3, 1, 3, 10, 30, 100)}, '说话多响', {κ: borrow(c, 3, κ=κ)['mix'] for κ in (.003, .01, .03, .1, .3, 1)})
    x, y, A, f = waves(Dice(77), 1000, 5)
    for n, p in (('混着练的开头', M0), ('专门练的开头', M1)): Q = walk(p, x, y, 20); print(n, {s: round(float(miss(Q[s], A, f).mean()), 3) for s in (0, 1, 2, 3, 5, 10, 20)})
