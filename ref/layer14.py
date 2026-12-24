"""第14层 没有箭头的图 的参考实现（需要 NumPy）。页面 layer14-field.html 里的数都和这里对得上。
python layer14.py         # 几秒
python layer14.py --big   # 24 × 24 的分母真的消一遍（三五分钟，1 GB 内存），再用最小割找最像的那张（要 SciPy）"""
import itertools, math, sys
import numpy as np
from common import rng

# ---------- 四只企鹅围着冰湖：每盏灯灭或亮，隔壁之间一座桥，桥上四个数 ----------
NAME = '甲乙丙丁'; EDGE = [(0, 1), (1, 2), (2, 3), (3, 0)]
T0 = [[30, 5, 1, 10], [100, 1, 1, 100], [1, 100, 100, 1], [100, 1, 1, 100]]              # 都灭、只有后一只亮、只有前一只亮、都亮（Koller 和 Friedman 书里的数）
ALL = list(itertools.product((0, 1), repeat=4))                                          # 16 种亮法
def cell(k, x): return x[EDGE[k][0]] * 2 + x[EDGE[k][1]]
def joint(T): raw = [math.prod(T[k][cell(k, x)] for k in range(4)) for x in ALL]; Z = sum(raw); return [v / Z for v in raw], Z      # 四座桥上的数乘起来，除以总和
def pairs(p):                                                                            # 算下来，每座桥上的四种情形各有几成机会
    o = [[0.] * 4 for _ in range(4)]
    for v, x in zip(p, ALL):
        for k in range(4): o[k][cell(k, x)] += v
    return o
def ask(T, e):                                                                           # 知道了几盏灯，剩下的亮着的机会
    p = [v if all(x[i] == s for i, s in e.items()) else 0. for v, x in zip(joint(T)[0], ALL)]; z = sum(p); return [sum(v for v, x in zip(p, ALL) if x[i]) / z for i in range(4)]

# ---------- 给四座桥定方向：不转圈的有几种，被两头指着的是谁 ----------
def arrows(s): return [(a, b) if f else (b, a) for (a, b), f in zip(EDGE, s)]
TURN = [s for s in itertools.product((1, 0), repeat=4) if len(set(s)) > 1]               # 四个全朝一个方向，就转成圈了
def sinks(s): return [i for i in range(4) if sum(b == i for a, b in arrows(s)) == 2]
def apart(P, x, y, Z):                                                                   # 有箭头的图：知道了 Z，x 和 y 断没断。P[i] 是指着 i 的
    C = [[j for j in range(4) if i in P[j]] for i in range(4)]; up = set(Z); st = list(Z); seen = set()
    while st:
        for a in P[st.pop()]:
            if a not in up: up.add(a); st.append(a)
    st = [(x, 1)]
    while st:
        n, d = q = st.pop()
        if q in seen: continue
        seen.add(q)
        if n == y: return False
        if d and n not in Z: st += [(a, 1) for a in P[n]] + [(a, 0) for a in C[n]]
        if not d and n not in Z: st += [(a, 0) for a in C[n]]
        if not d and n in up: st += [(a, 1) for a in P[n]]
    return True
def dags():                                                                              # 四个点所有的箭头图：一共几种，两句话都说得出的几种，又没多断开隔壁的几种
    E = list(itertools.combinations(range(4), 2)); n = both = full = 0
    for s in itertools.product(range(3), repeat=6):
        P = [[a for (a, b), f in zip(E, s) if f == 1 and b == i] + [b for (a, b), f in zip(E, s) if f == 2 and a == i] for i in range(4)]; left = set(range(4))
        while True:
            top = {i for i in left if not any(a in left for a in P[i])}
            if not top: break
            left -= top
        if left: continue
        n += 1
        if apart(P, 0, 2, (1, 3)) and apart(P, 1, 3, (0, 2)):
            both += 1; full += not any(apart(P, a, b, z) for a, b in EDGE for m in range(3) for z in itertools.combinations([i for i in range(4) if i not in (a, b)], m))
    return n, both, full

# ---------- 桥上的数怎么学：一千个晚上，数出来的和算出来的要对上 ----------
SEED = 14
def nights(m, seed=SEED):                                                                # 造 m 个晚上，数每种亮法碰上几回
    p, _ = joint(T0); r = rng(seed); c = [0] * 16
    for _ in range(m):
        u = r(); k = 0
        while k < 15 and u >= p[k]: u -= p[k]; k += 1
        c[k] += 1
    return c
SEEN = pairs([v / 1000 for v in nights(1000)])                                           # 数出来的：每座桥四种情形各占几成
def gap(T): return max(abs(a - b) for x, y in zip(pairs(joint(T)[0]), SEEN) for a, b in zip(x, y))
def turn(T, k): m = pairs(joint(T)[0])[k]; return [[v * d / q for v, d, q in zip(t, SEEN[k], m)] if i == k else t for i, t in enumerate(T)]      # 第 k 座桥：乘上“数出来的 ÷ 算出来的”
def fit(n):                                                                              # 先各数各的直接填，再一座一座轮着调 n 下
    T = [list(t) for t in SEEN]; out = [T]
    for i in range(n): T = turn(T, i % 4); out.append(T)
    return out

# ---------- 4 × 4 的小图：左边是冰，右边是海，拍坏了一格 ----------
LINK = [(i, i + 1) for i in range(16) if i % 4 < 3] + [(i, i + 4) for i in range(12)]     # 24 座小桥
K = np.arange(65536); BIT = K[:, None] >> np.arange(15, -1, -1) & 1                      # 65,536 张，一行一张
SAME = sum((BIT[:, a] == BIT[:, b]).astype(int) for a, b in LINK)                        # 有几座桥两头一样
TRUE = 0xCCCC                                                                            # 1100 1100 1100 1100
def bit(i): return 1 << 15 - i
def pic(y, W, H=9, top=5):                                                               # y 是拍到的；隔壁一样写 W，和拍到的一样写 H，不一样都写 1
    keep = 16 - (BIT ^ BIT[y]).sum(1); L = SAME * math.log(W) + keep * math.log(H); m = L.max(); w = np.exp(L - m); z = w.sum()
    o = np.lexsort((K, -keep, -np.round(L, 9)))[:top]                                    # 一样像的，先挑和拍到的更近的
    return dict(top=[int(k) for k in o], p=[float(w[k] / z) for k in o], one=(w @ BIT / z).tolist(), logz=float(m + math.log(z)), w=w / z, L=L)
def rank(P, g): return int((P['L'] > P['L'][g] + 1e-9).sum()) + 1
def votes(y, d):                                                                         # 坏的那格要是翻过来，隔壁净多几票
    v = [y >> 15 - (b if a == d else a) & 1 for a, b in LINK if d in (a, b)]; s = y >> 15 - d & 1; return sum(1 if q != s else -1 for q in v)
def fixed(W): return [pic(TRUE ^ bit(d), W)['top'][0] == TRUE for d in range(16)]        # 16 个位置挨个弄脏，修不修得回来
WS = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 9, 10, 12, 15, 20, 25, 27, 30, 40, 50]

# ---------- 24 × 24：一只企鹅 ----------
SIL = '''........................
........#######.........
.......#########........
......###########.......
......####..######......
......####..########....
......################..
......##############....
.......###########......
.......##########.......
......############......
.....####....######.....
....####......######....
...#####.......######...
..######.......#######..
.#######.......########.
.#######.......########.
.###.###.......####.###.
.....####......####.....
.....####......####.....
......####....####......
.......###########......
.....######..######.....
.....######..######.....'''.split('\n')
SPOIL = 6
BIG = np.array([[c == '#' for c in r] for r in SIL], int)
def dirty(seed=SPOIL): r = rng(seed); return np.array([v ^ (r() < .1) for v in BIG.ravel()]).reshape(24, 24)      # 十格坏一格
def cost(n): return 2 ** (n * n), n * n * 2 ** (n + 1)                                   # n × n 的图：一张一张列要几张；一块一块消要乘加几次
def sweep(y, W, H=9):                                                                    # 一块一块消：手里只留最近 n 块的表，表有 2ⁿ 格。返回分母的对数、最大的表几格
    n = len(y); t = np.ones(()); s = 0.; big = 1
    for i in range(n * n):
        own = np.array([H if y.flat[i] == v else 1. for v in (0, 1)]); t = t[..., None] * own                     # 添上第 i 块
        if i % n: t = t * np.array([[W, 1.], [1., W]])                                                        # 和左边那块的桥（左边那块是倒数第二个）
        if i >= n: t = (t.reshape(2, -1, 2) * np.array([[W, 1.], [1., W]])[:, None, :]).sum(0).reshape((2,) * n)   # 和上边那块的桥，上边那块用完就消掉
        big = max(big, t.size); m = t.max(); t = t / m; s += math.log(m)
    return s + math.log(t.sum()), big
def cut(y, W, H=9):                                                                      # 只要最像的那一张：最小割，不碰分母。和拍到的不一样，剪一根 log H；隔壁不一样，剪一根 log W
    from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import breadth_first_order, maximum_flow
    n = len(y); N = n * n; i = np.arange(N); f = lambda v: round(math.log(v) * 1e6); r = i[i % n < n - 1]; d = i[i < N - n]; ice = y.ravel() == 1; a = np.where(ice, N, i); b = np.where(ice, i, N + 1)
    c = np.concatenate([np.full(2 * len(r) + 2 * len(d), f(W)), np.full(N, f(H)), np.zeros(N, int)]).astype(np.int32); G = csr_matrix((c, (np.concatenate([r, r + 1, d, d + n, a, b]), np.concatenate([r + 1, r, d + n, d, b, a]))), shape=(N + 2, N + 2))
    left = G - maximum_flow(G, N, N + 1).flow; left.data[left.data < 0] = 0; left.eliminate_zeros(); x = np.zeros(N + 2, int); x[breadth_first_order(left, N, return_predecessors=False)] = 1; return x[:N].reshape(n, n)

if __name__ == '__main__':
    f = lambda a, d=3: [round(float(v), d) for v in a]; p, Z = joint(T0); M = pairs(p); s4 = lambda k: '/'.join(f'{k:016b}'[i:i + 4] for i in range(0, 16, 4))
    print('分母', Z, '最合拍的', [(''.join(map(str, ALL[i])), round(p[i], 4)) for i in np.argsort(-np.array(p), kind='stable')[:8]]); print('每座桥', [f(m, 4) for m in M])
    print('甲乙都灭合起来', 30 * (100 * 1 * 100 * 3 + 1), '只有乙亮', 5 * (100 ** 3 + 3 * 100))
    for e in ({}, {1: 1, 3: 1}, {1: 1, 3: 0}, {1: 0, 3: 0}, {1: 1}): print('  知道', {NAME[k]: v for k, v in e.items()}, '甲灭、甲亮的时候，丙亮的机会', f([ask(T0, {**e, 0: a})[2] for a in (0, 1)], 4))
    print('定方向：不转圈的', len(TURN), '种，没有谁被两头指着的', sum(not sinks(s) for s in TURN), '种；四个点的箭头图', dags())
    print('整张乘 10', joint([[v * 10 for v in T0[0]]] + T0[1:])[1], max(abs(a - b) for a, b in zip(joint([[v * 10 for v in T0[0]]] + T0[1:])[0], p)), '只把 5 改成 50', f(pairs(joint([[30, 50, 1, 10]] + T0[1:])[0])[0], 4))
    print('一千个晚上', nights(1000), '每座桥', SEEN); F = fit(12); print('  最多差', f([gap(T) for T in F], 4), '直接填，甲灭乙亮', round(pairs(joint(F[0])[0])[0][1], 4)); print('  学出来的数', [f(t, 2) for t in F[12]], '算出来', f(joint(F[12])[0], 4))
    y = TRUE ^ bit(5)
    for W in (4,): P = pic(y, W); print('弄脏第 2 行第 2 块，力气', W, [(s4(k), round(v, 4), int(SAME[k])) for k, v in zip(P['top'], P['p'])], '坏的那格是冰的机会', round(P['one'][5], 4), '分母', f"{math.exp(P['logz']):.4e}", '净票', votes(y, 5), '拍到的那张排第', rank(P, y))
    print('一块一块消，分母一样', sweep(np.array([int(c) for c in f'{y:016b}']).reshape(4, 4), 4), P['logz'])
    print('力气 → 修得好几格、弄脏第 2 行第 2 块时错几格、最像的占', [(W, sum(fixed(W)), bin(pic(y, W)['top'][0] ^ TRUE).count('1'), round(pic(y, W)['p'][0], 3)) for W in WS]); print('  力气 4 修不好的', [d for d, v in enumerate(fixed(4)) if not v], '净票', [votes(TRUE ^ bit(d), d) for d in range(16)])
    yr = 365.25 * 86400
    for n in (4, 5, 6, 7, 8, 9, 10, 17, 24, 36, 50): a, b = cost(n); print(f'  {n} × {n}：{len(str(a))} 位数，约 {a:.3g} 张' if n < 33 else f'  {n} × {n}', f'，一秒十亿张要 {a / 10 ** 9:.3g} 秒 = {a / 10 ** 9 / yr:.3g} 年' if n < 33 else '', f'；一块一块消 {b / 1e9:.3g} 秒 = {b / 1e9 / 86400:.3g} 天 = {b / 1e9 / yr:.3g} 年')
    print('企鹅', BIG.sum(), '格是亮的，拍坏了', int((dirty() != BIG).sum()), '格')
    if '--big' in sys.argv:
        four = lambda k: np.array([int(c) for c in f'{k:016b}']).reshape(4, 4); print('最小割和全列一遍，找到的最像的不一样的有', sum(not np.isclose(P['L'][int(''.join(map(str, cut(four(TRUE ^ bit(d)), W).ravel())), 2)], P['L'].max()) for W in (2, 4, 12, 30) for d in range(16) for P in [pic(TRUE ^ bit(d), W)]), '次')
        print('24 × 24：最小割找到的最像的那张，错', int((cut(dirty(), 4) != BIG).sum()), '格', flush=True); print('24 × 24 的分母，自然对数和中间最大的表', sweep(dirty(), 4))
