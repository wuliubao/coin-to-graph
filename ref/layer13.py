"""第13层 画成图 的参考实现（需要 NumPy）。页面 layer13-graph.html 里的数都和这里对得上。
python layer13.py         # 几秒"""
import csv, itertools, math, os
import numpy as np
from common import rng, penguins

# ---------- 没带钥匙的房子（Charniak 1991 的例子）：五件事，每件是或不是 ----------
NAME = ['家里没人', '狗闹肚子', '门灯亮着', '狗在院子', '听见狗叫']; OUT, SICK, LAMP, YARD, BARK = range(5)
PA = [(), (), (OUT,), (OUT, SICK), (YARD,)]                                              # 箭头从谁那儿指过来
T = [{(): .15}, {(): .01}, {(0,): .05, (1,): .60}, {(0, 0): .30, (0, 1): .97, (1, 0): .90, (1, 1): .99}, {(0,): .01, (1,): .70}]      # 小表：前头是那样的时候，它“是”的机会
ALL = list(itertools.product((0, 1), repeat=5))                                          # 32 种晚上
def one(i, x): q = T[i][tuple(x[j] for j in PA[i])]; return q if x[i] else 1 - q         # 从第 i 张表里取一个数
JOINT = np.array([math.prod(one(i, x) for i in range(5)) for x in ALL])                  # 一种晚上的机会：五个数乘起来
def left(e): return np.array([all(x[i] == v for i, v in e.items()) for x in ALL])        # 和线索对得上的晚上
def ask(e):                                                                              # 划掉对不上的，除以总和：线索的机会，和每件事“是”的机会
    b = JOINT * left(e); z = b.sum(); b = b / z; return float(z), [float(sum(p for p, x in zip(b, ALL) if x[i])) for i in range(5)]
def night(r):                                                                            # 顺着箭头造一晚：轮到谁，就照它那张表掷一次
    x = []
    for i in range(5): x.append(int(r() < T[i][tuple(x[j] for j in PA[i])]))
    return tuple(x)
SEED = 12
def nights(m, seed=SEED): r = rng(seed); return [night(r) for _ in range(m)]
def tally(W): c = [0] * 32; [c.__setitem__(ALL.index(x), c[ALL.index(x)] + 1) for x in W]; return c
def learn(W, pad=0):                                                                     # 表是数出来的：前头是那样的晚上里，它“是”的占几成；pad 是每格先垫一晚是、一晚不是
    o = []
    for i in range(5):
        t = {}
        for k in T[i]: L = [x[i] for x in W if tuple(x[j] for j in PA[i]) == k]; n = len(L) + 2 * pad; t[k] = ((sum(L) + pad) / n if n else None, len(L))
        o.append(t)
    return o

# ---------- 一个一个消掉：小表是 (管哪几件事, 一格一个数)，前面的事变得慢 ----------
def tables(e={}):
    F = []
    for i in range(5):
        v = PA[i] + (i,); t = np.array([one(i, dict(zip(v, x))) for x in itertools.product((0, 1), repeat=len(v))]).reshape((2,) * len(v))
        for a in [a for a in v if a in e]: t = t.take(e[a], axis=v.index(a)); v = tuple(b for b in v if b != a)
        F.append((v, t))
    return F
def kill(F, i=None):                                                                     # 把管着 i 的小表乘到一起，再把 i 加掉；i 是 None 就全乘起来。返回剩下的表、乘了几次
    G = [f for f in F if i is None or i in f[0]]; v = tuple(sorted({a for f in G for a in f[0]})); t = np.ones((2,) * len(v))
    for w, s in G: t = t * np.transpose(s, sorted(range(len(w)), key=lambda k: v.index(w[k]))).reshape([2 if a in w else 1 for a in v])
    n = (len(G) - 1) * 2 ** len(v)
    return ([(v, t)] if i is None else [f for f in F if i not in f[0]] + [(tuple(a for a in v if a != i), t.sum(v.index(i)))]), n
def ask2(q, e, order):                                                                   # 问 q：照 order 一个一个消，最后剩一行两个数
    F = tables(e); n = 0
    for i in order: F, k = kill(F, i); n += k
    F, k = kill(F); b = F[0][1]; return (b / b.sum()).tolist(), n + k
def chain(n): return 2 ** n * (n - 1), 4 * (n - 1)                                       # n 件事排成一串，问最后一件：硬算乘几次，一个一个消乘几次

# ---------- 反着画：每来一件，从已经画好的里头，最少要谁指过来才写得对 ----------
def given(i, S):                                                                         # S 里那几件是什么样的时候，i 是“是”的机会
    d = {}
    for p, x in zip(JOINT, ALL): k = tuple(x[j] for j in S); a = d.setdefault(k, [0, 0]); a[0] += p; a[1] += p * x[i]
    return {k: a[1] / a[0] for k, a in d.items()}
def need(i, before):
    before = tuple(sorted(before)); full = given(i, before)
    for m in range(len(before) + 1):
        for S in itertools.combinations(before, m):
            g = given(i, S)
            if all(abs(full[k] - g[tuple(k[before.index(j)] for j in S)]) < 1e-9 for k in full): return S
def draw(order): return {i: need(i, order[:k]) for k, i in enumerate(order)}             # 谁指着谁
def size(P): return sum(2 ** len(s) for s in P.values()), sum(len(s) for s in P.values())      # 要写几个数、几根箭头
def ring(i):                                                                             # 围住 i 的一圈：指着它的，它指着的，和它一起指着别人的
    s = set(PA[i]) | {j for j in range(5) if i in PA[j]} | {k for j in range(5) if i in PA[j] for k in PA[j]}; return tuple(sorted(s - {i}))

# ---------- 另一半谜底：嘴长和嘴厚，一起走还是反着走 ----------
P = penguins(); V = np.array([p['v'] for p in P]); SP = np.array([p['sp'] for p in P]); N = len(P)
_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'penguins.csv')
SEX = np.array([{'female': 0, 'male': 1}.get(r['sex'], -1) for r in csv.DictReader(open(_f, encoding='utf-8')) if r['body_mass_g'] != 'NA'])          # 0 雌，1 雄，-1 没记
def line(q, *cols): F = np.column_stack([np.ones(q.sum()), V[q, 0], *[c[q] * 1. for c in cols]]); return np.linalg.solve(F.T @ F, F.T @ V[q, 1])      # 第一行代码：Φ 多几列，就是按住那几样
def know(k):                                                                             # 知道几样：都不知道、知道品种、再知道雌雄
    q = SEX >= 0 if k == 2 else np.ones(N, bool); return line(q, *[(SP == 1), (SP == 2)][:2 if k else 0], *([SEX == 1] if k == 2 else []))
def split():                                                                             # 一起走的程度，拆成三股：品种、雌雄、剩下的
    Z = (V[:, :2] - V[:, :2].mean(0)) / V[:, :2].std(0); A = np.array([Z[SP == s].mean(0) for s in SP]); B = np.array([Z[(SP == s) & (SEX == x)].mean(0) for s, x in zip(SP, SEX)])
    return [float((D[:, 0] * D[:, 1]).mean()) for D in (Z, A, B - A, Z - B)]

if __name__ == '__main__':
    say = lambda e: '，'.join(('' if v else '不是') + NAME[i] for i, v in e.items()) or '什么都不知道'; f4 = lambda a: ' '.join(f'{v:.4f}' for v in a)
    print('32 种晚上，加起来', JOINT.sum().round(12), '小表一共', sum(len(t) for t in T), '个数；最常见的', [(ALL[i], round(float(JOINT[i]), 4)) for i in np.argsort(-JOINT)[:5]])
    for e in ({}, {LAMP: 1}, {LAMP: 1, BARK: 0}, {LAMP: 1, BARK: 1}, {YARD: 1}, {YARD: 1, SICK: 1}, {YARD: 1, SICK: 0}): z, p = ask(e); print(f'  {say(e)}：机会 {z:.5f}，', '，'.join(f'{n} {v:.4f}' for n, v in zip(NAME, p)))
    W = nights(1000); M = [x for x in W if x[LAMP] and not x[BARK]]; print('造一千晚：前三晚', W[:3], '没人', sum(x[0] for x in W), '灯亮没叫', len(M), '其中没人', sum(x[0] for x in M))
    for nm, a, b, c in (('传话', OUT, YARD, BARK), ('同一个原因', LAMP, OUT, YARD), ('同一个结果', SICK, YARD, OUT)): print(f'  {nm}：拨 {NAME[a]}，看 {NAME[c]}：不知道中间', f4(ask({a: v})[1][c] for v in (1, 0)), '中间是', f4(ask({a: v, b: 1})[1][c] for v in (1, 0)), '中间不是', f4(ask({a: v, b: 0})[1][c] for v in (1, 0)))
    e = {LAMP: 1, BARK: 0}; F = tables(e); print('一个一个消：', ask2(OUT, e, (SICK, YARD)), '另一个次序', ask2(OUT, e, (YARD, SICK)), '硬算乘', 4 * 2 ** 3)
    F, n = kill(F, SICK); print('  消掉闹肚子，乘', n, [(v, t.round(4).tolist()) for v, t in F if YARD in v and OUT in v]); F, n = kill(F, YARD); print('  消掉在院子，乘', n, [(v, t.round(4).tolist()) for v, t in F]); F, n = kill(F); print('  乘起来，乘', n, F[0][1].round(5).tolist())
    print('  三十件事排成一串', chain(30), '六十件', chain(60))
    S = {o: size(draw(o)) for o in itertools.permutations(range(5))}; print('反着画：120 种次序，几个数', sorted({v[0]: sum(w == v for w in S.values()) for v in S.values()}.items()), '最多的', [[NAME[i] for i in o] for o, v in S.items() if v[0] == 23][:3])
    for o in ((OUT, SICK, LAMP, YARD, BARK), (BARK, YARD, LAMP, SICK, OUT), (BARK, LAMP, SICK, YARD, OUT)): print('  ', [NAME[i] for i in o], size(draw(o)), {NAME[k]: [NAME[j] for j in v] for k, v in draw(o).items()})
    for m in (100, 1000, 10000): W = nights(m); print(f'  造 {m} 晚来数：', [{''.join(map(str, k)): (None if v[0] is None else round(v[0], 3), v[1]) for k, v in t.items()} for t in learn(W)], '垫一晚', [round(v[0], 3) for v in learn(W, 1)[YARD].values()])
    for i in range(5):
        R = ring(i); O = [j for j in range(5) if j != i and j not in R]; d = max(abs(ask({**dict(zip(R, r)), **dict(zip(O, a))})[1][i] - ask(dict(zip(R, r)))[1][i]) for r in itertools.product((0, 1), repeat=len(R)) for a in itertools.product((0, 1), repeat=len(O))); print('  围住', NAME[i], [NAME[j] for j in R], '外面', [NAME[j] for j in O], '外面怎么变，它最多动', f'{d:.1e}')
    print('嘴长多 1 毫米，嘴厚多多少：', [know(k)[1].round(4) for k in (0, 1, 2)], '一起走的程度，品种、雌雄、剩下的', f4(split()))
