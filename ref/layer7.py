"""第7层 最宽的路 的参考实现（需要 NumPy）。页面 layer7-svm.html 里的数都和这里对得上。
python layer7.py"""
import math
import numpy as np
from common import rng, pick, gauss, penguins
from layer4 import fit

P = penguins(); V = np.array([p['v'] for p in P]); SP = np.array([p['sp'] for p in P])       # 嘴长、嘴厚、鳍长、体重；0 阿德利 1 帽带 2 金图
BL, BD, FL, BM = 0, 1, 2, 3
def pair(a, b, f, mid, unit):                   # 两种企鹅，两个尺寸，从石板正中间量，按格算。a 是 +1
    m = (SP == a) | (SP == b); return (V[m][:, f] - np.array(mid)) / np.array(unit), np.where(SP[m] == a, 1., -1.), np.where(m)[0]
MID1, UNIT1, MID2, UNIT2 = (4500., 17.5), (500., 2.), (45., 18.5), (5., 2.)                  # 一格：体重 500 克、嘴厚 2 毫米；嘴长 5 毫米、嘴厚 2 毫米
AG, CG, AC = pair(0, 2, [BM, BD], MID1, UNIT1), pair(1, 2, [BM, BD], MID1, UNIT1), pair(0, 1, [BL, BD], MID2, UNIT2)
HARD = 1000.                                    # 踩一脚罚 1000 份，等于不许踩

def smo(X, y, C=HARD, tol=1e-9, it=1000000):    # 修最宽的路：每次挑两只吵得最凶的，重新分一分力气 a
    n = len(y); K = X @ X.T; a = np.zeros(n); g = -np.ones(n)
    for k in range(it):
        v = -y * g; up = np.where(y > 0, a < C, a > 0); lo = np.where(y > 0, a > 0, a < C); i = int(np.where(up, v, -np.inf).argmax()); j = int(np.where(lo, v, np.inf).argmin())
        if v[i] - v[j] < tol: break
        ri, rj = C - a[i] if y[i] > 0 else a[i], a[j] if y[j] > 0 else C - a[j]; t = min((v[i] - v[j]) / max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12), ri, rj)
        a[i] += y[i] * t; a[j] -= y[j] * t; g += t * y * (K[i] - K[j])
        for q in (i, j): a[q] = 0. if a[q] < 1e-12 * C else C if a[q] > C * (1 - 1e-12) else a[q]                                                   # 差一点点到头的，算到头
    w = (a * y) @ X; return dict(w=w, b=(v[i] + v[j]) / 2, a=a, it=k)
def report(X, y, r):                            # 路宽、支持向量几只、要交罚款的几只、判错几只、一共欠多少
    s = y * (X @ r['w'] + r['b']); return 2 / np.linalg.norm(r['w']), int((r['a'] > 1e-7).sum()), int((s < 1 - 1e-6).sum()), int((s < 0).sum()), float(np.maximum(0, 1 - s).sum())

def width(X, y, t): u = np.array([math.cos(t), math.sin(t)]); return float((X[y > 0] @ u).min() - (X[y < 0] @ u).max())                     # 路朝这个方向修，能修多宽
def hull(A):                                    # 用绳子圈起来：逆时针一圈
    q = sorted(set(map(tuple, A.tolist()))); c = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); H = []
    for part in (q, q[::-1]):
        h = []
        for p in part:
            while len(h) > 1 and c(h[-2], h[-1], p) <= 0: h.pop()
            h.append(p)
        H += h[:-1]
    return np.array(H or q)
def stick(A, B):                                # 两圈绳子之间最短的那根棍子：多长，两头在哪，两头各由哪几只撑着
    best = (np.inf,)
    for P_, Q, s in ((hull(A), hull(B), 0), (hull(B), hull(A), 1)):
        for p in P_:
            for k in range(len(Q)):
                u, v = Q[k], Q[(k + 1) % len(Q)]; d = v - u; t = float(np.clip((p - u) @ d / max(d @ d, 1e-12), 0, 1)); q = u + d * t; r = float(np.hypot(*(p - q)))
                if r < best[0] - 1e-12: one, two = (p, [(p, 1.)]), (q, [(u, 1 - t), (v, t)]); best = (r, *((one, two) if s == 0 else (two, one)))
    return best
def hard(X, y):                                 # 一只都不许踩：棍子的正中间垂直穿过去。返回 w、b、每只的力气；分不开返回 None
    r, (p, a), (q, c) = stick(X[y > 0], X[y < 0]); w = 2 * (p - q) / r ** 2; b = -float(w @ (p + q)) / 2
    if (y * (X @ w + b)).min() < 1 - 1e-6: return None
    f = np.zeros(len(y))
    for s, L in ((1, a), (-1, c)):
        for v, t in L:
            if t > 1e-12: f[np.where((y == s) & (X == v).all(1))[0][0]] += 2 * t / r ** 2
    return dict(w=w, b=b, a=f, it=0)

def perceptron(X, y, r):                        # 感知器：随便从哪条线开始，谁站错边就朝谁挪一点，直到没有站错的
    n = len(y); A = np.column_stack([np.ones(n), X]); w = np.array([3 * gauss(r) for _ in range(3)]); H = [(w.copy(), -1)]
    while True:
        bad = 0
        for i in pick(r, n, n):
            if y[i] * (A[i] @ w) <= 0: w = w + y[i] * A[i]; H.append((w.copy(), i)); bad += 1
        if not bad: return H
gap = lambda w, X, y: 2 * float((y * (w[0] + X @ w[1:])).min()) / float(np.hypot(w[1], w[2]))                                                 # 这条线两边最多能铺多宽

def turn(X, y, n=720):                          # 路最宽能修多少：转一圈，再在最好的附近细分
    lo, hi, best = 0., 2 * math.pi, 0.
    for _ in range(6): t = [lo + (hi - lo) * k / n for k in range(n + 1)]; w = [width(X, y, q) for q in t]; k = int(np.argmax(w)); best = w[k]; h = (hi - lo) / n; lo, hi = t[k] - h, t[k] + h
    return best, t[k]
def study(m, runs=100, per=20, seed=2):         # 每种给 m 只，学出 per 条全分对的线，按路宽分五组，看没见过的错几成；最后一个是最宽的那条
    X, y, _ = AG; r = rng(seed); A, B = np.where(y > 0)[0], np.where(y < 0)[0]; S, N, E = [0.] * 5, [0] * 5, 0.
    for _ in range(runs):
        i = np.r_[A[pick(r, len(A), m)], B[pick(r, len(B), m)]]; o = np.ones(len(y), bool); o[i] = False; h = hard(X[i], y[i]); d = 2 / float(np.hypot(*h['w'])); E += float(((X[o] @ h['w'] + h['b'] > 0) != (y[o] > 0)).mean())
        for _ in range(per): w = perceptron(X[i], y[i], r)[-1][0]; k = min(4, int(gap(w, X[i], y[i]) / d * 5)); S[k] += float(((w[0] + X[o] @ w[1:] > 0) != (y[o] > 0)).mean()); N[k] += 1
    return [s / max(n, 1) for s, n in zip(S, N)] + [E / runs], N

LOSS = dict(sq=lambda m: (1 - m) ** 2, ce=lambda m: np.log(1 + np.exp(-m)) / math.log(2), hinge=lambda m: np.maximum(0, 1 - m), exp=lambda m: np.exp(-m))       # 平方、交叉熵、合页、指数；m 是站得有多对
def lines(X, y):                                # 四种罚法各学一条线：[起点, 斜的两个数]
    A = np.column_stack([np.ones(len(y)), X]); s = smo(X, y, 1.); w = np.zeros(3)
    for _ in range(200):
        e = np.exp(-y * (A @ w)); d = np.linalg.solve((A.T * e) @ A, A.T @ (y * e)); w = w + d
        if abs(d).max() < 1e-10: break
    return dict(sq=np.linalg.solve(A.T @ A, A.T @ y), ce=fit(A, (y > 0) * 1., 0., 30)[-1], hinge=np.r_[s['b'], s['w']], exp=w)
miss = lambda w, X, y: int((y * (w[0] + X @ w[1:]) < 0).sum())
def guests(n, at, seed=3):                      # 外面来的 n 只：嘴长、嘴厚
    r = rng(seed); return np.array([[round(at[0] + .8 * gauss(r), 1), round(at[1] + .4 * gauss(r), 1)] for _ in range(n)])
FAR, ODD, STRAY = (30, (66, 17), -1.), (3, (57, 17), 1.), (4300., 17.)     # 30 只站得太对的帽带；3 只错得离谱的阿德利；一只站错地方的金图（体重、嘴厚）

FOUR = np.array([[-1.9, 1.1], [1.6, 1.3], [2.1, -1.2], [-1.4, -1.]])       # 四只企鹅，十六种涂法
def ways(Q):                                    # 每一种涂法，路最宽能修多少；全一种颜色算无穷宽，分不开算 0
    out = []
    for k in range(2 ** len(Q)):
        s = np.array([k >> i & 1 for i in range(len(Q))])
        if s.all() or not s.any(): out.append(float('inf')); continue
        h = hard(Q, np.where(s == 1, 1., -1.)); out.append(2 / float(np.hypot(*h['w'])) if h else 0.)
    return out

if __name__ == '__main__':
    X, y, I = AG; r = smo(X, y); s = np.where(r['a'] > 1e-7)[0]; print(f'阿德利和金图 {len(y)} 只：w {r["w"].round(4).tolist()}，b {r["b"]:.4f}，路宽 {2 / np.linalg.norm(r["w"]):.4f} 格，调了 {r["it"]} 遍')
    for i in s: print(f'  贴着路边：{["阿德利", "帽带", "金图"][SP[I[i]]]} {V[I[i]][BM]:.0f} 克、{V[I[i]][BD]} 毫米，力气 {r["a"][i]:.3f}')
    d, (p, _), (q, _) = stick(X[y > 0], X[y < 0]); h = hard(X, y); print('  用绳子和棍子算，和一遍遍调的差', float(abs(h['w'] - r['w']).max()), float(abs(h['a'] - r['a']).max()))
    print(f'  两圈绳子之间最短 {d:.4f}，从 {p.round(3).tolist()} 到 {q.round(3).tolist()}；转一圈找到的最宽 {turn(X, y)[0]:.4f}，w 朝 {math.degrees(turn(X, y)[1]):.1f} 度')
    print('  只留这 3 只', smo(X[s], y[s])['w'].round(4).tolist(), '｜帽带和金图的路宽', round(report(*CG[:2], smo(*CG[:2]))[0], 3), '支持', report(*CG[:2], smo(*CG[:2]))[1])
    for t in (12, 20, 28, 32.7, 40, 48, 52): print(f'  路朝 {t} 度：{width(X, y, math.radians(t + 90)):.3f}', end='；')
    g = rng(1); L = [perceptron(X, y, g) for _ in range(12)]; print('\n感知器 12 条：挪了几次', [len(h) - 1 for h in L], '两边空地', [round(gap(h[-1][0], X, y), 3) for h in L])
    X2, y2, _ = AC
    for C in (.01, .1, 1, 10, 100, 1000): r = smo(X2, y2, C); w, sv, on, bad, xi = report(X2, y2, r); lo = sum((X2[j] @ (q := smo(X2[np.arange(len(y2)) != j], y2[np.arange(len(y2)) != j], C, 1e-7))['w'] + q['b'] > 0) != (y2[j] > 0) for j in range(len(y2))) if C <= 100 else -1; print(f'阿德利和帽带 C = {C}：路宽 {w:.3f}，支持 {sv}，交罚款 {on}，判错 {bad}，一共欠 {xi:.2f}，½‖w‖² = {2 / w ** 2:.2f}，轮流留一只错 {lo}，调了 {r["it"]} 遍')
    Q, t = np.vstack([X, (np.array(STRAY) - MID1) / UNIT1]), np.append(y, -1.)
    for n, f in (('一只都不许踩', hard), ('踩一脚罚 1 份', lambda X, y: smo(X, y, 1.))): a, c = f(X, y), f(Q, t); g = lambda r: math.degrees(math.atan2(r['w'][1], r['w'][0])) - 90; print(f'混进一只站错地方的金图，{n}：路宽 {report(X, y, a)[0]:.3f} → {report(Q, t, c)[0]:.3f}，路朝 {g(a):.0f} → {g(c):.0f} 度，判错 {report(Q, t, c)[3]}')
    N = (np.array((4300., 17.5)) - MID1) / UNIT1; print('新来一只 4300 克、17.5 毫米：和 3 只的点积', (X[s] @ N).round(3).tolist(), '力气', (r0 := smo(X, y))['a'][s].round(3).tolist(), '乘起来', (r0['a'][s] * y[s] * (X[s] @ N)).round(3).tolist(), f'加上 b，得 {float(r0["w"] @ N + r0["b"]):.3f}')
    print('四种罚法，罚多少：m =', {m: {k: round(float(f(m)), 2) for k, f in LOSS.items()} for m in (-1., 0., .5, 1., 2., 3.)})
    print('  原来各错几只', {k: miss(w, X2, y2) for k, w in lines(X2, y2).items()})
    for n, (m, c, s_) in (('太对的', FAR), ('离谱的', ODD)): G = (guests(m, c) - MID2) / UNIT2; q = lines(np.vstack([X2, G]), np.append(y2, np.full(m, s_))); print(f'  来 {m} 只{n}：', {k: miss(w, X2, y2) for k, w in q.items()})
    for m in (5, 10, 20): e, n = study(m); print(f'每种 {m} 只，路宽从窄到宽五组，没见过的错', [f'{v:.2%}' for v in e[:5]], f'最宽的那条 {e[5]:.2%}', '每组几条', n)
    w = ways(FOUR); print('四只企鹅，16 种涂法能修多宽', [round(v, 2) for v in w], '分得开', sum(v > 0 for v in w)); print('  三只：', [round(v, 2) for v in ways(FOUR[:3])]); print('  要求路至少这么宽，还剩几种', {k: sum(v >= k for v in w) for k in (0.01, 1, 1.5, 2, 2.5, 3)})
