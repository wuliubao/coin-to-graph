"""第6层 判错分两种 的参考实现（需要 NumPy）。页面 layer6-roc.html 里的数都和这里对得上。
python layer6.py"""
import numpy as np
from common import rng
from layer4 import fit, sig, A1, A2, A3, MALE, N

P, F = int(MALE.sum()), int((MALE == 0).sum()); PAIR, RAND, SICK = 3, 2, 19          # 雄的几只、雌的几只；挑对子、瞎打分、体检用的种子

def scores():                                   # 每只是雄的机会，就是它的分：两个一起、只看体重、只看嘴厚、瞎打分
    r = rng(RAND); return {'both': sig(A3 @ fit(A3, MALE)[-1]), 'bm': sig(A1 @ fit(A1, MALE)[-1]), 'bd': sig(A2 @ fit(A2, MALE)[-1]), 'rand': np.array([r() for _ in range(N)])}

def queue(p):                                   # 从低到高排队。门左边站 k 只；分一样的几只，门插不进去
    i = np.lexsort((np.arange(N), p)); q = p[i]; e = np.r_[0, q, 1]
    return dict(i=i, q=q, cut=[k for k in range(N + 1) if k in (0, N) or q[k] - q[k - 1] > 1e-12], t=(e[1:] + e[:-1]) / 2, fn=np.r_[0, np.cumsum(MALE[i])].astype(int))

at = lambda Q, t: int((Q['q'] <= t).sum())      # 门放在 t，左边有几只
def cells(Q, k): fn = int(Q['fn'][k]); return P - fn, fn, F - (k - fn), k - fn       # 抓对、漏掉、冤枉、放对
def rates(Q, k, r=1):                           # 准确率、查准率、查全率、冤枉率、F1；r：雌的变成几倍
    a, b, c, d = cells(Q, k); s = a + r * c; pr = a / s if s else float('nan'); rc = a / P
    return (a + r * d) / (P + r * F), pr, rc, c / F, 2 * pr * rc / (pr + rc) if a else 0.
def roc(Q): return np.array([[c / F, a / P] for a, _, c, _ in (cells(Q, k) for k in Q['cut'][::-1])])         # 门从最右推到最左
def auc(Q): x, y = roc(Q).T; return float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum())
def allow(Q, f): R = roc(Q); return float(R[R[:, 0] <= f + 1e-12, 1].max())           # 冤枉率不超过 f，最多抓对几成
def money(Q, c): return [c * cells(Q, k)[1] + cells(Q, k)[2] for k in Q['cut']]        # 漏一个顶 c 个冤枉
def cheap(Q, c): m = money(Q, c); j = int(np.argmin(m)); return Q['cut'][j], float(m[j])
def pairs(p, n, seed=PAIR):                     # 闭着眼挑一雄一雌，看谁分高
    r = rng(seed); a, b = np.where(MALE == 1)[0], np.where(MALE == 0)[0]; L = [(int(a[int(r() * P)]), int(b[int(r() * F)])) for _ in range(n)]
    return L, sum(p[u] > p[v] for u, v in L)
def sick(seed=SICK):                            # 1000 只，前 10 只有病，95% 准的检查
    r = rng(seed); return [r() < (.95 if i < 10 else .05) for i in range(1000)]

if __name__ == '__main__':
    S = scores(); Q = {k: queue(p) for k, p in S.items()}; pc = lambda a: ' '.join(f'{v:.1%}' for v in a); print(f'{N} 只，雄 {P}，雌 {F}')
    for t in (.5, .3, .7): k = at(Q['both'], t); print(f'门在 {t:.0%}：左边 {k} 只；抓对、漏掉、冤枉、放对', cells(Q['both'], k), '准确率、查准率、查全率、冤枉率、F1', pc(rates(Q['both'], k)))
    for u, q in Q.items(): print(f'{u}：分从 {q["q"][0]:.4f} 到 {q["q"][-1]:.4f}，门能停 {len(q["cut"])} 处，面积 {auc(q):.4f}；挑 100 对，雄的分高 {pairs(S[u], 100)[1]}，挑 1000 对 {pairs(S[u], 1000)[1]}')
    print('刻度', {t: at(Q['both'], t) for t in (.01, .1, .3, .5, .7, .9, .99)})
    for r in (1, 20, 100): print(f'雌的变成 {r} 倍，门在 50%', pc(rates(Q['both'], at(Q['both'], .5), r)))
    for c in (.1, 1, 2, 5, 10): k, m = cheap(Q['both'], c); j = at(Q['both'], 1 / (1 + c)); print(f'漏一个顶 {c} 个冤枉：试出来门在 {Q["both"]["t"][k]:.4f}，花 {m:g}，{cells(Q["both"], k)}；直接算门在 {1 / (1 + c):.3f}，花 {c * cells(Q["both"], j)[1] + cells(Q["both"], j)[2]:g}，{cells(Q["both"], j)}')
    for f in (.05, .1, .2, .3, .4, .5): print(f'许冤枉 {f:.0%}：只看体重抓对 {allow(Q["bm"], f):.1%}，只看嘴厚 {allow(Q["bd"], f):.1%}，两个一起 {allow(Q["both"], f):.1%}')
    q = Q['both']; top = next(k for k in range(N, -1, -1) if cells(q, k)[2] > 0) + 1; print(f'只挑分最高的 {N - top} 只', cells(q, top), pc(rates(q, top)), f'门在 {q["t"][top]:.5f}；全判成雄', pc(rates(q, 0)), '；门在', round(float(q['t'][cheap(q, 1)[0]]), 4), pc(rates(q, cheap(q, 1)[0])))
    x = sick(); tp, fp = sum(x[:10]), sum(x[10:]); print(f'体检：全说没病，准确率 99.0%；真去查，找到 {tp}，冤枉 {fp}，准确率 {(tp + 990 - fp) / 1000:.1%}，查准率 {tp / (tp + fp):.1%}')
