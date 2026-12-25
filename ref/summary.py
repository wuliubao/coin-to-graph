"""汇总层 一张地图 的参考实现（需要 NumPy）。页面 summary.html 里的数都和这里对得上。
python summary.py         # 半分钟
python summary.py all     # 十二种做法、四道题、八种给法，换 20 种分法全部重新考一遍，要十来分钟"""
import csv, itertools, json, math, os, sys
import numpy as np
from common import rng, pick, SPECIES
from layer2 import draw, X as FLIP, Y as MASS, N as N342
from layer3 import clues
from layer4 import fit, one, R, MALE
from layer8 import smo
import layer9, layer10

rms = lambda e: math.sqrt(float(np.mean(np.asarray(e) ** 2)))
ruler = lambda A, B: ((A - A.mean(0)) / A.std(0), (B - A.mean(0)) / A.std(0))      # 尺子只照着学的那些来定
far = lambda a, b: ((a[:, None] - b[None]) ** 2).sum(2)                             # 两两离多远（平方）
V = np.array([[float(r[k]) for k in ('bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g')] for r in R]); N = len(V)      # 知道雌雄的 333 只：嘴长、嘴厚、鳍长、体重
SP = np.array([SPECIES.index(r['species']) for r in R]); ISL = np.array([['Torgersen', 'Biscoe', 'Dream'].index(r['island']) for r in R])

# ---------- 四个旋钮：不管怎么拧，都是反复解第一行 ----------
TW = sorted(draw(rng(829), 12), key=lambda j: (FLIP[j], j)); U = lambda x: (np.asarray(x, float) - 200) / 30          # 猜体重：还是第2层那 12 只
Q = V[:, [3, 1]]; RB = Q.mean(0), Q.std(0); QF = (Q - RB[0]) / RB[1]; QZ = np.round(QF, 3); SEX = np.where(MALE == 1, 1., -1.)              # 猜雌雄：体重和嘴厚，按 333 只的尺子，留三位小数
def forty(seed=9, m=20): r = rng(seed); a, b = np.where(SEX > 0)[0], np.where(SEX < 0)[0]; return np.array(sorted([int(a[i]) for i in pick(r, len(a), m)] + [int(b[i]) for i in pick(r, len(b), m)]))
FT = forty()                                                                          # 二十只雄的、二十只雌的，拿来学
PARTS, LOSS, WHO, FENCE = ('flat', 'line', 'bend', 'step', 'bump'), dict(num=('sq', 'abs'), sex=('sq', 'ce', 'hinge')), ('same', 'near'), ('no', 'round', 'square')
KW, KH, SELF, KQ, NEAR = 27., 1200., 400., 1., dict(num=8., sex=.6)                   # 包多宽（毫米）、起伏多大、一只企鹅自己差多少；雌雄那张图上包多宽；多近算近

def leaves(Z, y, k, cuts):                                                            # 台阶：照第9层的办法切几刀，一片叶子一列
    T, o = layer9.grow(Z, y, np.arange(len(y)), list(range(Z.shape[1])), cuts, k); s = set(o); L = layer9.leaves(T, s); return lambda q: np.array([[float(layer9.drop(T, s, x) == l) for l in L] for x in q])
def parts(task, a, f, l, w=None, y=None):                                                  # 线能弯成什么样：给几处的坐标，交出那几行 Φ；第二个数是头几列不拴
    num = task == 'num'; Z = (FLIP[TW][:, None] if num else QZ[FT]); w = w or (KW if num else KQ); ones = lambda q: np.ones((len(q), 1)); k = lambda p, q: np.exp(-far(p, q) / (2 * w * w))
    if a == 'flat': return ones, 0 if num else 1
    if a == 'step': return leaves(Z, (MASS[TW] if y is None else y) if num else (SEX[FT] > 0) * 1, 0 if num else 2, 3 if num else 4), 0
    if num and a in ('line', 'bend'): return lambda q: U(q[:, 0])[:, None] ** np.arange(2 if a == 'line' else 10), 0
    if a == 'line': return lambda q: np.column_stack([ones(q), q]), 1
    if a == 'bend': return lambda q: np.column_stack([ones(q), q[:, 0], q[:, 1], q[:, 0] ** 2, q[:, 0] * q[:, 1], q[:, 1] ** 2, q[:, 0] ** 3, q[:, 0] ** 2 * q[:, 1], q[:, 0] * q[:, 1] ** 2, q[:, 1] ** 3]), 1
    c = num or l == 'sq'; add = (lambda A, q: A) if c else (lambda A, q: np.column_stack([ones(q), A]))                # 一只企鹅一个包
    if f in ('square', 'both'): return lambda q: add(k(q, Z), q), 0 if c else 1
    L = np.linalg.cholesky(k(Z, Z) + 1e-9 * np.eye(len(Z))); return lambda q: add(np.linalg.solve(L, k(Z, q)).T, q), 0 if c else 1
def fine(l, y, f):                                                                    # 误差怎么算：每只的分量 K，和要去够的 z
    e = abs(y - f)
    if l == 'sq': return np.ones(len(y)), y
    if l == 'abs': return SELF / np.maximum(e, 1e-3), y
    if l == 'huber': return np.minimum(1., SELF / 2 / np.maximum(e, 1e-9)), y
    if l == 'ce': p = 1 / (1 + np.exp(-np.maximum(f, -700))); K = np.maximum(p * (1 - p), 1e-6); return K, f + ((y > 0) - p) / K
    c = np.maximum(abs(1 - y * f), 1e-4); return 1 / (2 * c), y * (1 + c)              # 合页：在拐弯的地方贴一条抛物线
def tie(f, w, lam):                                                                   # 怎么拴住：每个 w 自己的 λ
    a = np.maximum(abs(w), 1e-9); return np.full(len(w), lam) if f in ('no', 'round') else lam / a if f == 'square' else lam / 2 / a + lam / 600
def turn(A, y, l, f, lam, k0=1., free=0, it=60):                                      # 反复解第一行
    w = np.zeros(A.shape[1])
    for q in range(1 if l == 'sq' and f in ('no', 'round') else it):
        K, z = fine('sq' if q == 0 and l in ('abs', 'huber') else l, y, A @ w); s = tie('round' if q == 0 else f, w, 1e-6 if q == 0 and f in ('square', 'both') else lam); s[:free] = 1e-9 if lam else 0; K = K * k0
        w = np.linalg.solve(A.T * K @ A + np.diag(s), A.T @ (K * z))
    return w
def lam0(task, a, f, l, k):                                                           # 默认拴多紧；不拴的时候，一次解得开就是 0，解不开就留一点点
    if f == 'no': return 0. if l == 'sq' and k == 'same' and a != 'bump' else 1e-3 if l == 'hinge' else 1e-6
    if task == 'num': return ((SELF / KH) ** 2 if a == 'bump' else 1.) if f == 'round' else 300.
    return (.3 if a == 'bump' and l == 'sq' else 1.) if f == 'round' else 2.
def knob(task, a, l, k, f, at, lam=None, h=None, w=None, y=None):                     # 四个旋钮拧好，at 每一行一处：体重是猜多重，雌雄是打几分（大于 0 猜雄）
    num = task == 'num'; Z = FLIP[TW][:, None] if num else QZ[FT]; y = np.asarray(y, float) if y is not None else MASS[TW] if num else SEX[FT]; m = float(y.mean()) if num else 0.; F, free = parts(task, a, f, l, w, y); A, B = F(Z), F(at); lam = lam0(task, a, f, l, k) if lam is None else lam
    if k == 'same': return m + B @ turn(A, y - m, l, f, lam, 1., free)
    G = np.exp(-far(at, Z) / (2 * (h or NEAR[task]) ** 2)); return m + np.array([b @ turn(A, y - m, l, f, lam, g, free, 12) for b, g in zip(B, G)])
def score(task, *s, **o):                                                             # 学过的、没见过的：体重是一般差几克，雌雄是错几只、错几成
    if task == 'num': u, i = np.unique(FLIP, return_inverse=True); M = MASS.copy(); M[TW] = o['y'] if o.get('y') is not None else M[TW]; e = M - knob(task, *s, u[:, None], **o)[i]; on = np.zeros(N342, bool); on[TW] = True; return rms(e[on]), rms(e[~on])
    b = (knob(task, *s, QZ, **o) > 0) != (SEX > 0); on = np.zeros(N, bool); on[FT] = True; return int(b[on].sum()), float(b[~on].mean())
NAMES = {('num', 'flat', 'sq', 'same', 'no'): '平均数', ('num', 'flat', 'abs', 'same', 'no'): '中位数', ('num', 'flat', 'sq', 'near', 'no'): '近邻平均', ('num', 'line', 'sq', 'same', 'no'): '最小二乘', ('num', 'line', 'abs', 'same', 'no'): '最小一乘',
         ('num', 'line', 'sq', 'near', 'no'): '一小段一小段的直线', ('num', 'line', 'sq', 'same', 'round'): '岭回归', ('num', 'line', 'sq', 'same', 'square'): 'LASSO', ('num', 'bend', 'sq', 'same', 'no'): '多项式回归', ('num', 'bend', 'sq', 'same', 'round'): '拴住的九次', ('num', 'bend', 'sq', 'same', 'square'): 'LASSO',
         ('num', 'step', 'sq', 'same', 'no'): '回归树', ('num', 'bump', 'sq', 'same', 'round'): '高斯过程的中线', ('sex', 'flat', 'ce', 'same', 'no'): '只看比例', ('sex', 'flat', 'ce', 'near', 'no'): '近邻投票', ('sex', 'line', 'sq', 'same', 'no'): 'LDA', ('sex', 'line', 'ce', 'same', 'no'): '逻辑回归',
         ('sex', 'line', 'ce', 'same', 'round'): '拴住的逻辑回归', ('sex', 'line', 'hinge', 'same', 'round'): '支持向量机', ('sex', 'bend', 'ce', 'same', 'no'): '弯的逻辑回归', ('sex', 'step', 'ce', 'same', 'no'): '决策树', ('sex', 'bump', 'hinge', 'same', 'round'): '核支持向量机', ('sex', 'bump', 'sq', 'same', 'round'): '高斯过程'}
ALL = [(t, a, l, k, f) for t in ('num', 'sex') for a in PARTS for l in LOSS[t] for k in WHO for f in FENCE]              # 一共多少种搭配

# ---------- 碗倒过来，就是山 ----------
CZ, CB = clues(TW); BZ, BY = QF, MALE; W0 = fit(one(*BZ.T), BY)[-1][0]                 # 鳍长、嘴长猜体重；体重、嘴厚猜雌雄（起点先解好）
PAIR = dict(sq=0., round=3., square=1000., abs=0., ce=0.); BOX = dict(ce=((0., 8.), (0., 8.)))      # 各自默认拴多紧；画多大一块
def bowl(p, lam, W1, W2):                                                             # 碗：罚款一共多少（除过噪声，和取了负对数的山一样高）
    if p == 'ce': s = W0 + BZ[:, 0][:, None, None] * W1 + BZ[:, 1][:, None, None] * W2; t = np.where(BY[:, None, None] == 1, -s, s); return np.log1p(np.exp(t)).sum(0)
    e = CB[:, None, None] - CZ[:, 0][:, None, None] * W1 - CZ[:, 1][:, None, None] * W2
    if p == 'abs': return abs(e).sum(0) / (SELF / math.sqrt(2))
    return (e ** 2).sum(0) / (2 * SELF ** 2) + (lam * (W1 ** 2 + W2 ** 2) / (2 * SELF ** 2) if p == 'round' else lam * (abs(W1) + abs(W2)) / SELF ** 2 if p == 'square' else 0.)
def bottom(p, lam=None):                                                              # 碗底：第一行代码，解出来
    lam = PAIR[p] if lam is None else lam
    if p == 'ce': return fit(one(*BZ.T), BY)[-1][1:]
    return turn(CZ, CB, 'abs' if p == 'abs' else 'sq', 'square' if p == 'square' else 'round', lam, it=400)
def grid(p, n): (a, b), (c, d) = BOX.get(p, ((-1000., 3000.), (-2200., 1800.))); return np.meshgrid(np.linspace(a, b, n), np.linspace(c, d, n), indexing='ij')
def hill(p, lam=None, n=None):                                                        # 山：先验 × 似然，除以总和；山顶在哪，每个方向上下多宽
    W1, W2 = grid(p, n or (201 if p == 'ce' else 401)); J = bowl(p, PAIR[p] if lam is None else lam, W1, W2); b = np.exp(J.min() - J); b = b / b.sum(); i = np.unravel_index(b.argmax(), b.shape); m = float((b * W1).sum()), float((b * W2).sum())
    return b, (float(W1[i]), float(W2[i])), m, (math.sqrt(float((b * (W1 - m[0]) ** 2).sum())), math.sqrt(float((b * (W2 - m[1]) ** 2).sum())))

# ---------- 同场比一遍：十二种做法，同样的企鹅，同样的分法 ----------
sgn = lambda h: lambda p, q: p @ q.T if h is None else np.exp(-far(p, q) / (2 * h * h))
def logit(A, y, B): a, b = ruler(A, B); return one(*b.T) @ fit(one(*a.T), (y > 0) * 1., .01, 20)[-1]
def hills(kind):                                                                      # 每类一座山：形状一样 lda、各不相同 qda、正着摆 nb
    def f(A, y, B):
        L = []; G = [A[y > 0], A[y < 0]]; mu = [g.mean(0) for g in G]; S = [(g - m).T @ (g - m) for g, m in zip(G, mu)]
        for g, m, s in zip(G, mu, S): c = (S[0] + S[1]) / len(A) if kind == 'lda' else s / len(g) if kind == 'qda' else np.diag(np.diag(s)) / len(g); d = B - m; L.append(math.log(len(g) / len(A)) - .5 * (d * np.linalg.solve(c, d.T).T).sum(1) - .5 * np.linalg.slogdet(c)[1])
        return L[0] - L[1]
    return f
def svm(h):
    def f(A, y, B): a, b = ruler(A, B); K = sgn(h); al, c, _ = smo(K(a, a), y, 1., 1e-6); return K(b, a) @ (al * y) + c
    return f
def near(same, k=5):
    def f(A, y, B): a, b = ruler(A, B) if same else (A, B); return y[np.argsort(far(b, a), 1, kind='stable')[:, :k]].sum(1)
    return f
def tree(A, y, B, cuts=7): F = leaves(A, (y > 0) * 1, 2, cuts); L = F(A); return F(B) @ (L.T @ y / L.sum(0))
def forest(A, y, B, m=100, seed=5):                                                    # 第10层的森林：每棵一份抽签抽来的企鹅，每刀随便给一个尺寸
    Y, v, n = np.column_stack([y > 0, y < 0]) * 1., np.zeros(len(B)), len(A)
    for b in range(m): r = rng(1000 * seed + b); I = np.array(sorted(int(r() * n) for _ in range(n))); q = layer10.ask(layer10.full(A, Y, I, list(range(A.shape[1])), r, 1), B); v += np.where(q[:, 0] >= q[:, 1], 1, -1)
    return v
def adaboost(A, y, B, m=100): O, _ = layer10.ada(m, A, y, list(range(A.shape[1]))); return layer10.total(O, B)[-1]
def gp(A, y, B, h=2., lam=.3): a, b = ruler(A, B); K = sgn(h); m = float(y.mean()); return m + K(b, a) @ np.linalg.solve(K(a, a) + lam * np.eye(len(a)), y - m)
HOW = [('逻辑回归', 4, logit), ('一样形状的山', 5, hills('lda')), ('各样形状的山', 5, hills('qda')), ('朴素贝叶斯', 5, hills('nb')), ('最宽的路', 7, svm(None)), ('弯的路', 8, svm(2.)), ('近邻，没统一单位', 8, near(0)), ('近邻，统一了单位', 8, near(1)), ('一棵树', 9, tree), ('一百棵树投票', 10, forest), ('盯着错的补', 10, adaboost), ('一整条曲线', 17, gp)]
COIN = rng(3); ASK = dict(sex=SEX, chin=np.where(SP == 1, 1., -1.), dream=np.where(ISL == 2, 1., -1.), coin=np.array([1. if COIN() < .5 else -1. for _ in range(N)]))        # 四道题：雌雄、是不是帽带、在不在梦岛、答案是抛硬币定的
def folds(seed, n=N): p = pick(rng(seed), n, n); return [np.array(p[i::10]) for i in range(10)]                            # 打乱，发成十份
def exam(f, y, seed=1, X=V, few=0):                                                    # 轮流拿一份来考，另外九份去学；few：只给几只学。返回每只判错没有
    bad = np.zeros(N, bool)
    for q, t in enumerate(folds(seed)):
        o = np.setdiff1d(np.arange(N), t)
        if few:
            r = rng(1000 * seed + q)
            while True:
                i = o[pick(r, len(o), few)]
                if min((y[i] > 0).sum(), (y[i] < 0).sum()) >= 6: break
            o = np.sort(i)
        bad[t] = (f(X[o], y[o], X[t]) > 0) != (y[t] > 0)
    return bad
GIVE = [('只给嘴长', [0], 0), ('只给体重', [3], 0), ('只学 20 只', [0, 1, 2, 3], 20), ('只学 50 只', [0, 1, 2, 3], 50), ('只学 100 只', [0, 1, 2, 3], 100), ('体重和嘴厚', [3, 1], 0), ('四个尺寸', [0, 1, 2, 3], 0), ('再告诉品种', 'sp', 0)]
VS = np.column_stack([V, SP == 1, SP == 2]) * 1.; SEEDS = range(1, 21)
_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'summary_scores.json')
def everything():                                                                     # 全部重新考：ask[题][做法] 是 20 种分法各错几只，give[做法][给法] 是平均错几成
    S = dict(ask={q: [[int(exam(f, ASK[q], s).sum()) for s in SEEDS] for _, _, f in HOW] for q in ASK}); print('四道题考完了', flush=True)
    S['give'] = [[round(float(np.mean([exam(f, SEX, s, VS if c == 'sp' else V[:, c], few).mean() for s in SEEDS])), 5) for _, c, few in GIVE] for _, _, f in HOW]; return S
D = json.load(open(_f, encoding='utf-8')) if os.path.exists(_f) else None

# ---------- 该用哪一个：一路问下去 ----------
def choose(answer=True, want='', link='', number=False, reason='', hand=''):         # 返回先看第几层
    if not answer: return 12 if want == 'groups' else 11
    if link: return dict(time=16, neighbour=14, cause=13)[link]
    if number: return dict(straight=3, few=17, many=10)[hand]
    if reason: return dict(numbers=4, questions=9)[reason]
    return dict(few=5, wide=7, many=10)[hand]

if __name__ == '__main__':
    if sys.argv[1:] == ['all']: S = everything(); print('和存着的一样吗：', S == D); json.dump(S, open(_f if D is None else _f + '.new', 'w', encoding='utf-8')); D = S
    T = {s: score(*s) for s in ALL}; print(f'四个旋钮一共 {len(ALL)} 种搭配，有名字的 {len(NAMES)} 种')
    for t in ('num', 'sex'):
        L = sorted((v[1], s) for s, v in T.items() if s[0] == t); print(t, '最好的五种', [(round(v, 3), s[1:], NAMES.get(s, '')) for v, s in L[:5]], '最差的三种', [(round(v, 3), s[1:]) for v, s in L[-3:]], '中间那种', round(L[len(L) // 2][0], 3))
        q = [v for v, s in L if s[4] != 'no' and s[1] != 'flat']; print('  拴住的（不算平线）', len(q), '种，从', round(q[0], 3), '到', round(q[-1], 3))
    for s, n in NAMES.items(): print('  ', n, s, '学过的、没见过的', [round(v, 3) for v in T[s]])
    for n, s in (('弹性网', ('num', 'bend', 'sq', 'same', 'both')), ('胡贝尔回归', ('num', 'line', 'huber', 'same', 'no')), ('核逻辑回归', ('sex', 'bump', 'ce', 'same', 'round')), ('稀疏的逻辑回归', ('sex', 'bend', 'ce', 'same', 'square'))): print('  没听过的：', n, [round(v, 3) for v in score(*s)])
    for p, l in PAIR.items(): b, t, m, s = hill(p); print(f'{p}，λ = {l:g}：碗底 {np.round(bottom(p), 3).tolist()}，山顶 {np.round(t, 3).tolist()}，山的平均 {np.round(m, 2).tolist()}，上下 {np.round(np.array(s) * 1.96, 2).tolist()}')
    for q in ASK: print(f'{q}：全猜多的那种错 {min((ASK[q] > 0).mean(), (ASK[q] < 0).mean()):.1%}；', {n: int(exam(f, ASK[q]).sum()) for n, _, f in HOW})
    if D:
        for q in ASK: print(q, '20 种分法平均错', {n: f'{np.mean(e) / N:.1%}（{min(e)} 到 {max(e)} 只）' for (n, _, _), e in zip(HOW, D['ask'][q])}); a = np.array(D['ask'][q]); w = (a == a.min(0)); print('  各得过几次第一（并列都算）', dict(zip([h[0] for h in HOW], w.sum(1).tolist())))
        G = np.array(D['give']) * 100; print('给法', [g[0] for g in GIVE]); [print('  ', h[0], G[i].round(1).tolist()) for i, h in enumerate(HOW)]; ok = [i for i, h in enumerate(HOW) if h[0] not in ('朴素贝叶斯', '近邻，没统一单位')]; print('  每种给法，十二种里最好和最差差多少', (G.max(0) - G.min(0)).round(1).tolist(), '去掉掉队的两种', (G[ok].max(0) - G[ok].min(0)).round(1).tolist(), '每种做法，换给法差多少', (G.max(1) - G.min(1)).round(1).tolist())
    W = np.array([exam(f, SEX) for _, _, f in HOW]); ok = [0, 1, 2, 4, 5, 7, 8, 9, 10, 11]; c = W[ok].sum(0); print('十种里几种答错 → 几只', np.bincount(c, minlength=11).tolist(), '全错的', [(int(i), SPECIES[SP[i]], '雄' if SEX[i] > 0 else '雌', V[i].tolist()) for i in np.where(c == 10)[0]])
