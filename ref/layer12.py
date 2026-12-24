"""第12层 混在一起的几群 的参考实现（需要 NumPy）。页面 layer12-em.html 里的数都和这里对得上。
python layer12.py         # 几秒"""
import csv, itertools, math, os
import numpy as np
from common import rng, gauss, pick, penguins

# ---------- 两枚硬币，五袋，每袋抛 10 次（Do 和 Batzoglou 2008 的例子） ----------
HEAD, TOSS, REAL = np.array([5, 9, 8, 4, 7]), 10, np.array([0, 1, 1, 0, 1])          # 几次正面；真标签，1 是甲，0 是乙
CHOOSE = sum(math.log(math.comb(TOSS, h)) for h in HEAD)
def share(a, b):                                # 像甲几分：甲、乙各抛得出这一袋的机会，除以总和；连同得分（这五袋全抛成这样的机会，取对数）
    la, lb = (HEAD * math.log(p) + (TOSS - HEAD) * math.log(1 - p) for p in (a, b)); t = np.maximum(la, lb); u, v = np.exp(la - t), np.exp(lb - t)
    return u / (u + v), float((t + np.log((u + v) / 2)).sum() + CHOOSE)
def count(r): return float((r * HEAD).sum() / (r * TOSS).sum()), float(((1 - r) * HEAD).sum() / ((1 - r) * TOSS).sum())      # 照这几分分给两边，各自一数
def coins(a, b, T):                             # 来回 T 趟，每趟：偏多少、像甲几分、得分
    H = []
    for _ in range(T + 1): r, l = share(a, b); H.append((a, b, r, l)); a, b = count(r)
    return H

# ---------- 三座山：第5层那种，在哪、多胖、往哪边斜、占几成 ----------
P = penguins(); V = np.array([p['v'] for p in P]); SP = np.array([p['sp'] for p in P]); N = len(P); MU, SD = V.mean(0), V.std(0); Z = (V - MU) / SD; X = Z[:, [0, 1]]          # 嘴长、嘴厚，统一单位
SEED = 134
def high(X, m, S): d = X - m; return -.5 * (d @ np.linalg.inv(S) * d).sum(1) - .5 * math.log(np.linalg.det(S)) - X.shape[1] / 2 * math.log(2 * math.pi)            # 山高的对数
def like(X, q):                                 # 像哪座山几分；得分
    l = np.array([math.log(p) + high(X, m, S) for p, m, S in q]).T; t = l.max(1, keepdims=True); r = np.exp(l - t); s = r.sum(1, keepdims=True); return r / s, float((t + np.log(s)).sum())
def heap(X, r):                                 # 照着归它的企鹅，重新堆山；留一丁点胖，免得瘦成一条线
    o = []
    for k in r.T: n = k.sum(); m = k @ X / n; d = X - m; o.append((n / len(X), m, (k[:, None] * d).T @ d / n + 1e-6 * np.eye(X.shape[1])))
    return o
def throw(seed, k=3, X=X): return pick(rng(seed), len(X), k)                             # 随便抓几只，山就扔在它们脚下
def em(I, T=400, tol=1e-6, X=X):
    q = [(1 / len(I), X[i].copy(), .25 * np.diag(X.var(0))) for i in I]; H = []; old = -math.inf        # 小圆山，半个标准差那么胖
    for _ in range(T):
        r, l = like(X, q); H.append((q, r, l))
        if l - old < tol: break
        old = l; q = heap(X, r)
    return H
def match(z, y=SP):                             # 群的名字是随便起的，挑一个最对得上的起法：对不上的有谁、怎么起
    K = max(z.max(), y.max()) + 1; return min(([int(i) for i in np.flatnonzero(np.array(p)[z] != y)], p) for p in sorted(itertools.permutations(range(K)), key=lambda p: int((np.array(p)[z] != y).sum()))[:1])
def kmeans(I, X=X, T=100):                      # 是或不是：离哪个中心近就归哪个，中心再挪到正中间
    m = X[I].copy(); H = []
    for _ in range(T):
        D = ((X[:, None] - m) ** 2).sum(-1); z = D.argmin(1); H.append((m, z, float(D.min(1).sum())))
        if len(H) > 1 and (H[-2][1] == z).all(): break
        m = np.array([X[z == k].mean(0) if (z == k).any() else m[k] for k in range(len(I))])
    return H
BEST = {1: 100, 2: 31, 3: 79, 4: 55, 5: 29, 6: 41}                                      # 1 到 6 座山，试过 100 个起点，得分最高的那个
def bic(l, k): return -2 * l + (6 * k - 1) * math.log(N)                                 # 每座山 6 个数：在哪 2 个，胖瘦斜 3 个，占几成 1 个；几成加起来是 1，少 1 个
def line(w): F = np.c_[np.ones(N), V[:, 0]]; return np.linalg.solve(F.T @ (w[:, None] * F), F.T @ (w * V[:, 1]))              # 第一行代码：嘴长猜嘴厚，K 是像这一群几分

# ---------- 两个月牙：离得够近就牵手，牵成一串的算一群 ----------
def moons(n=200, seed=1):                       # 半径 10 米的两个月牙，互相扣着
    r = rng(seed); o = []
    for i in range(n):
        t = math.pi * r(); a, b = (math.cos(t), math.sin(t)) if i % 2 == 0 else (1 - math.cos(t), .5 - math.sin(t)); x = a + .08 * gauss(r); o.append((10 * x, 10 * (b + .08 * gauss(r))))
    return np.array(o), np.arange(n) % 2
def chain(M, e):                                # 够得着 e 米：每只属于第几串，一共几串
    D = np.sqrt(((M[:, None] - M) ** 2).sum(-1)); z = -np.ones(len(M), int); c = 0
    for i in range(len(M)):
        if z[i] < 0:
            st = [i]; z[i] = c
            while st:
                for b in np.flatnonzero((D[st.pop()] <= e) & (z < 0)): z[b] = c; st.append(int(b))
            c += 1
    return z, c
def joins(M):                                   # 手慢慢放长，每次把哪两串并到一起时的长度，从短到长（最小生成树的边）
    D = np.sqrt(((M[:, None] - M) ** 2).sum(-1)); d = D[0].copy(); on = np.zeros(len(M), bool); on[0] = True; L = []
    for _ in range(len(M) - 1): j = int(np.where(on, np.inf, d).argmin()); L.append(float(d[j])); on[j] = True; d = np.minimum(d, D[j])
    return sorted(L)

if __name__ == '__main__':
    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    print('标签还在：甲', HEAD[REAL == 1].sum() / (TOSS * (REAL == 1).sum()), '乙', HEAD[REAL == 0].sum() / (TOSS * (REAL == 0).sum()))
    for t, (a, b, r, l) in enumerate(coins(.6, .5, 10)): print(f'  第 {t} 趟：甲 {a:.4f} 乙 {b:.4f} 得分 {l:.3f} 像甲', r)
    for a, b in ((.5, .5), (.51, .5), (.5 + 1e-6, .5)): H = coins(a, b, 60); print('起点', a, b, '停在', [round(v, 3) for v in H[-1][:2]], '第几趟分开', next((t for t, h in enumerate(H) if abs(h[0] - .7968) < .01), None))
    H = em(throw(SEED)); q, r, l = H[-1]; z = r.argmax(1); bad, name = match(z); print('三座山，从', throw(SEED), '出发，', len(H) - 1, '趟，得分', round(l, 2), '对不上', len(bad), bad, '名字', name)
    print('  每趟对不上几只', {t: len(match(H[t][1].argmax(1))[0]) for t in (0, 1, 2, 3, 5, 8, 10, 12, 15, 20, 25, 30, 40, len(H) - 1)}, '九成五以上把握的', int((r.max(1) > .95).sum()))
    for k in range(3): S = q[k][2]; print('  山', k, '占', round(q[k][0], 3), '在', (q[k][1] * SD[:2] + MU[:2]).round(1), '一起长的程度', round(S[0, 1] / math.sqrt(S[0, 0] * S[1, 1]), 3), '嘴长多 1 毫米，嘴厚多', round(line(r[:, k])[1], 3))
    print('  342 只一起：一起长的程度', round(np.corrcoef(X.T)[0, 1], 3), '嘴长多 1 毫米，嘴厚多', round(line(np.ones(N))[1], 3))
    K = kmeans(throw(SEED)); print('k 均值', len(K) - 1, '趟，对不上', [len(match(k[1])[0]) for k in K], '离中心的平方和', round(K[-1][2], 1))
    for k in range(1, 7): h = em(throw(BEST[k], k), 600, 1e-7); print(f'  {k} 座山：得分 {h[-1][2]:.1f}，{6 * k - 1} 个数，BIC {bic(h[-1][2], k):.0f}，最小的一座占 {min(p[0] for p in h[-1][0]):.3f}')
    E = [em(throw(s)) for s in range(1, 201)]; g = sorted((round(h[-1][2], 1) for h in E), reverse=True); print('200 个起点：走到最好的', sum(v > -822.5 for v in g), '其余得分', sorted(set(g[157:]), reverse=True)); h = E[32]; print('  第 33 个起点：对不上', len(match(h[-1][1].argmax(1))[0]), '得分', round(h[-1][2], 1), '趟', len(h) - 1)
    J = [round(kmeans(throw(s))[-1][2]) for s in range(1, 2001)]; print('k 均值 2,000 个起点：没走到最好的', sum(v > 190 for v in J))
    M, y = moons(); two = lambda z: min(int((z != y).sum()), int((1 - z != y).sum())); h = max((em(throw(s, 2, M), 500, 1e-7, M) for s in range(1, 9)), key=lambda h: h[-1][2]); print('两个月牙：k 均值错', two(kmeans(throw(1, 2, M), M)[-1][1]), '两座山错', two(h[-1][1].argmax(1)), '牵手', {e: chain(M, e)[1] for e in (1, 1.2, 1.4, 1.6, 1.8, 2, 2.2, 2.5, 3)}, '错', two(chain(M, 2)[0]), '最后几次并群', [round(v, 2) for v in joins(M)[-4:]])
    for name, Y in (('统一单位', Z), ('原来的单位', V)):
        k = min((kmeans(throw(s, 3, Y), Y)[-1] for s in range(1, 301)), key=lambda h: h[2]); g = max((em(throw(s), 600, 1e-6, Y) for s in range(1, 13)), key=lambda h: h[-1][2]); print('四个尺寸', name, 'k 均值对不上', len(match(k[1])[0]), '三座山对不上', len(match(g[-1][1].argmax(1))[0]))
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'penguins.csv'); R = [r for r in csv.DictReader(open(f, encoding='utf-8')) if r['species'] == 'Gentoo' and r['sex'] in ('male', 'female')]
    G = np.array([[float(r['bill_depth_mm']), float(r['body_mass_g'])] for r in R]); s = np.array([r['sex'] == 'male' for r in R]) * 1; G = (G - G.mean(0)) / G.std(0); h = max((em(throw(k, 2, G), 500, 1e-7, G) for k in range(1, 9)), key=lambda h: h[-1][2]); z = h[-1][1].argmax(1); print('只拿金图，嘴厚和体重，分两群：', len(G), '只，和雌雄对不上', min(int((z != s).sum()), int((1 - z != s).sum())))
