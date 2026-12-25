"""第16层 会动的图 的参考实现（需要 NumPy）。页面 layer16-fog.html 里的数都和这里对得上。
python layer16.py    # 半分钟左右"""
import math
import numpy as np
from common import rng, gauss

# ---------- 三种走法都用这一个：先散开，再收拢 ----------
def track(A, p, L):                                      # A：从哪儿到哪儿的方块；p：一开始的把握；L[t]：看见第 t 次的东西以后，每一处的似然。返回收拢后、散开后的把握
    b = np.array(p, float); B, F = [], []
    for t, l in enumerate(L):
        if t: b = A.T @ b                                # 先散开
        F.append(b); b = b * l; b = b / b.sum(); B.append(b)      # 再收拢：第二行代码
    return np.array(B), np.array(F)
def smooth(A, B):                                        # 回头看：后面看到的，一步一步往回传
    s = B[-1]; S = [s]
    for b in B[-2::-1]: p = A.T @ b; s = b * (A @ (s / np.where(p > 0, p, 1))); S.append(s)      # 去不了的地方，把握本来就是 0
    return np.array(S[::-1])
def best(A, p, L):                                       # 最像的一整条路（维特比）。返回这条路和它的对数得分
    with np.errstate(divide='ignore'): a, q = np.log(A), np.log(p) + np.log(L[0]); G = np.log(L)
    W = []
    for l in G[1:]: c = q[:, None] + a; W.append(c.argmax(0)); q = c.max(0) + l
    k = int(q.argmax()); P = [k]
    for w in W[::-1]: k = int(w[k]); P.append(k)
    return P[::-1], float(q.max())

# ---------- 庄家：两枚硬币，5% 的机会偷偷换 ----------
SWAP, HEAD = .05, (.5, .8); COIN = np.array([[1 - SWAP, SWAP], [SWAP, 1 - SWAP]]); LIK = np.array([[.5, .2], [.5, .8]])       # LIK[正反][哪一枚]
def deal(n, seed):                                       # 抛 n 下：用的是哪枚（1 是作弊），出的是不是正面
    r = rng(seed); s = int(r() < .5); S, O = [], []
    for t in range(n):
        if t and r() < SWAP: s = 1 - s
        S.append(s); O.append(int(r() < HEAD[s]))
    return S, O
DEAL, NC = 3694, 60
def hit(a, b): return sum(int(u) == int(v) for u, v in zip(a, b))
def four(S, O):                                          # 只看这一下、一路记着、回头看、最像的一条路，各猜对几下
    L = LIK[O]; B, _ = track(COIN, [.5, .5], L); return hit(O, S), hit(B[:, 1] > .5, S), hit(smooth(COIN, B)[:, 1] > .5, S), hit(best(COIN, [.5, .5], L)[0], S)

# ---------- 走廊：48 块石板，一步走 0、1、2 块 ----------
N, T, C = 48, 41, np.arange(1, 49); ROAD, LAMP = 5209, 30
def block(q=.5):                                         # 48 × 48 的方块：q / 2 停着，1 − q 走一块，q / 2 走两块；到头就停在最后一块
    A = np.zeros((N, N))
    for i in range(N):
        for k, p in enumerate((q / 2, 1 - q, q / 2)): A[i, min(N - 1, i + k)] += p
    return A
def tenth(v): return math.floor(v * 10 + .5) / 10         # 灯的位置只看到小数点后一位
def road(q=.5, R=3., seed=ROAD):                          # 真的在哪；它的灯看着在哪；路上另一盏看着在哪
    r = rng(seed); x = 5; X, Z = [], []
    for t in range(T):
        if t: u = r(); x = min(N, x + (0 if u < q / 2 else 1 if u < 1 - q / 2 else 2))
        X.append(x); Z.append(tenth(x + R * gauss(r)))
    r = rng(seed + 5000); return X, Z, [tenth(LAMP + R * gauss(r)) for _ in range(T)]
def glow(z, R=3.): return np.exp(-((z - C) / R) ** 2 / 2)  # 灯看着在 z，每一块的似然
def grid(Z, q=.5, R=3., dark=()): return track(block(q), np.full(N, 1 / N), [np.ones(N) if t in dark else glow(z, R) for t, z in enumerate(Z)])
def grid2(Z, Y, R=3.): return track(block(), np.full(N, 1 / N), [glow(a, R) + glow(b, R) for a, b in zip(Z, Y)])
def spot(B): m = B @ C; return m, np.sqrt(B @ (C * C) - m * m)       # 平均在哪，上下差多少
def rms(a, b): return math.sqrt(np.mean((np.array(a, float) - np.array(b, float)) ** 2))

# ---------- 卡尔曼：只记两个数 ----------
M0, V0 = (N + 1) / 2, (N * N - 1) / 12                     # 一开始没底：48 块摊平了，平均在中间，方差这么大
def kalman(Z, q=.5, R=3., dark=(), K=None):              # K 给定就每步都信这么多，不给就自己算
    m, P = M0, V0; O = []
    for t, z in enumerate(Z):
        if t: m, P = m + 1, P + q
        a, b = m, P; k = 0. if t in dark else P / (P + R * R) if K is None else K; m = m + k * (z - m); P = (1 - k) ** 2 * P + k * k * R * R; O.append((m, P, k, a, b))
    return O
def settle(q, R): P = (q + math.sqrt(q * q + 4 * q * R * R)) / 2; k = P / (P + R * R); return k, math.sqrt((1 - k) * P)      # 走稳了以后：信几成，上下差多少
def fixed(k, q, R): return math.sqrt(((1 - k) ** 2 * q + k * k * R * R) / (1 - (1 - k) ** 2))        # 每步都信 k 成，走稳了一般差多少

# ---------- 一群替身：走、称、重抽 ----------
def swarm(n, seed, *Zs, R=3.):                           # 返回每一步：走完在哪、多重、重抽完在哪、各是谁的后代
    r = rng(seed); x = [1 + int(r() * N) for _ in range(n)]; out = []
    for t in range(T):
        if t: x = [min(N, v + (int(r() * 4) + 1) // 2) for v in x]
        w = [sum(math.exp(-((Z[t] - v) / R) ** 2 / 2) for Z in Zs) for v in x]; s = []; c = 0.
        for v in w: c += v; s.append(c)
        u = r(); a = []; j = 0
        for i in range(n):
            g = (i + u) / n * c
            while j < n - 1 and s[j] <= g: j += 1
            a.append(j)
        y = [x[j] for j in a]; out.append((x, w, y, a)); x = y
    return out
def near(x, z): return sum(abs(v - z) < abs(v - LAMP) for v in x) / len(x)      # 几成离真的更近
def lost(H, X): return abs(np.mean(H[-1][2]) - X[-1]) > 6 or np.mean([abs(np.mean(H[t][2]) - X[t]) for t in range(15, 26)]) > 6      # 跟错了灯

if __name__ == '__main__':
    f = lambda a, d=2: [round(float(v), d) for v in a]
    S, O = deal(NC, DEAL); B, F = track(COIN, [.5, .5], LIK[O]); M = smooth(COIN, B); V, l = best(COIN, [.5, .5], LIK[O]); cut = lambda p: [t + 1 for t in range(1, NC) if (p[t] > .5) != (p[t - 1] > .5)]
    print('庄家：真的在第几下换', cut(S), '抛出', ''.join('反正'[o] for o in O)); print('  各对几下', four(S, O), '一路记着的把握过半', cut(B[:, 1]), '回头看', cut(M[:, 1]), '最像的路', cut(V), '得分', round(l, 3)); print('  头几下：散开', f(F[:6, 1]), '收拢', f(B[:6, 1]))
    q = np.zeros(4)
    for g in range(500): q += four(*deal(200, 1000 + g))
    print('  500 组，每组 200 下，对几成', f(q / 100000, 3))
    X, Z, Y = road(); B, F = grid(Z); m, d = spot(B); K = kalman(Z); G = smooth(block(), B); print('走廊：真的', X, '\n  灯', Z); print('  一般差几块：灯', round(rms(Z, X), 2), '一路记着', round(rms(m, X), 2), '钟形', round(rms([k[0] for k in K], X), 2), '回头看', round(rms(spot(G)[0], X), 2), '最像的路', round(rms([v + 1 for v in best(block(), np.full(N, 1 / N), [glow(z) for z in Z])[0]], X), 2)); print('  上下', f(d[[0, 1, 2, 5, 10, 40]]), '增益', f([K[t][2] for t in (0, 1, 2, 3, 5, 10, 40)], 3), '钟形上下', f([math.sqrt(K[t][1]) for t in (0, 1, 2, 5, 10, 40)]))
    e = np.zeros(2)
    for s in range(1, 1001): a, z, _ = road(seed=s); e += rms(z[10:35], a[10:35]) ** 2, rms(spot(grid(z)[0])[0][10:35], a[10:35]) ** 2
    print('  换 1,000 条路，走稳以后一般差几块：灯、一路记着', f(np.sqrt(e / 1000)))
    print('  稳下来的增益和上下', [(q, R, *f(settle(q, R), 3)) for q, R in ((.5, 3), (.5, .1), (.5, 6), (.1, 3), (1, 3))], '信几成，一般差几块', [(k, round(fixed(k, .5, 3), 2)) for k in (.05, .1, .21, .5, 1)])
    H = kalman(Z, dark=range(16, 26)); print('灯灭十步：上下', f([math.sqrt(H[t][1]) for t in (15, 16, 20, 25, 26, 27, 28, 30)]), '格子', f(spot(grid(Z, dark=range(16, 26))[0])[1][[15, 25, 26]]), '最远差', round(max(abs(H[t][0] - X[t]) for t in range(16, 30)), 2))
    B, _ = grid2(Z, Y); m, d = spot(B); print('两盏灯：另一盏', Y); print('  离落下那盏更近的几成', f([sum(b[abs(C - LAMP) < abs(C - x)]) for b, x in zip(B, X)][:14])); print('  平均在', f(m[:6], 1), '上下', f(d[:6], 1), '一般差几块', round(rms(m[8:], X[8:]), 2))
    for n in (10, 30, 100, 300):
        c = 0; e = []
        for k in range(400): H = swarm(n, 9000 + k, Z, Y); c += lost(H, X); e.append(rms([np.mean(h[2]) for h in H[10:]], X[10:]))
        print('替身', n, '只，400 回里跟错', c, '回，差几块的中位数', round(float(np.median(e)), 2))
