"""第0层 一枚硬币 的参考实现（需要 NumPy）。页面 layer0-coin.html 里的数都和这里对得上。
python layer0.py"""
import math, sys
import numpy as np
from common import rng

TH = np.arange(41) / 40                          # 41 种偏法：正面的概率 0、0.025、……、1

def logL(h, t):                                  # 似然取对数；0 和 1 两头：出过一次相反的就不可能了
    with np.errstate(divide='ignore', invalid='ignore'):
        a = np.where(TH > 0, h * np.log(TH), -np.inf if h else 0.)
        b = np.where(TH < 1, t * np.log(1 - TH), -np.inf if t else 0.)
    return a + b

def norm(p): return p / p.sum()
def prior(kind):
    if kind == 'flat': return np.ones(41) / 41                              # 什么都不信
    if kind == 'fair': return norm(np.exp(logL(12, 12)))                    # 信它公平：等于先看过 12 正 12 反
    if kind == 'cheat': return .5 * norm(np.exp(logL(8, 2))) + .5 * norm(np.exp(logL(2, 8)))   # 怀疑有鬼：不是偏这头就是偏那头

def post(b, h, t):                               # 第二行代码：先验 × 似然，除以总和。返回后验和总和的对数
    L = logL(h, t); m = L[b > 0].max(); q = b * np.exp(L - m)
    return q / q.sum(), math.log(q.sum()) + m

def mean(b): return float((TH * b).sum())
def band(b):                                     # 从两头各切掉 2.5%
    c = b.cumsum(); return float(TH[c >= .025][0]), float(TH[c >= .975 - 1e-12][0])

def coin(k):                                     # 第 k 枚硬币：真的偏法和抛硬币的随机数。第 0 枚固定是 0.6
    if k == 0: return .6, rng(SEED0)
    r = rng(1000 + k); return round(.2 + .6 * r(), 2), r

SEED0 = 84                                       # 前 10 次正好 7 正 3 反

def toss(k, n):
    th, r = coin(k); return th, [1 if r() < th else 0 for _ in range(n)]

def wilson(h, n, z=1.959964):                    # 频率派的 95% 区间（Wilson）
    p = h / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - w, c + w

def binom(n, p): return np.array([math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)])
def logbinom(n, p):
    k = np.arange(n + 1); lg = np.array([math.lgamma(i + 1) for i in range(n + 1)])
    return np.exp(lg[n] - lg[k] - lg[n - k] + k * math.log(p) + (n - k) * math.log(1 - p))
def outside(n, p, eps): k = np.arange(n + 1); return float(logbinom(n, p)[np.abs(k / n - p) >= eps - 1e-9].sum())
def hoeffding(n, eps): return 2 * math.exp(-2 * n * eps * eps)

def groups(th, n, m, seed):                      # 重来 m 回，每回抛 n 次，各算一段
    r = rng(seed); out = []
    for _ in range(m):
        h = sum(r() < th for _ in range(n)); out.append((h, *wilson(h, n)))
    return out

def bet(N, seed=5):                              # 不知道偏多少的硬币，5 比 3 以后先到 6 分赢
    r = rng(seed); hit = win = 0
    for _ in range(N):
        th = r(); h = sum(r() < th for _ in range(8))
        if h != 5: continue
        hit += 1; a, b = 5, 3
        while a < 6 and b < 6:
            if r() < th: a += 1
            else: b += 1
        win += b == 6
    return hit, win

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'seeds':
        for s in range(1, 400):
            r = rng(s); x = [r() < .6 for _ in range(1010)]
            if sum(x[:10]) == 7 and x[0] and abs(sum(x[:110]) / 110 - .6) < .012 and abs(sum(x) / 1010 - .6) < .008: print(s, ''.join('正' if v else '反' for v in x[:10]), sum(x[:110]), sum(x))
        sys.exit()
    th, x = toss(0, 1010); print('第 0 枚：', ''.join('正' if v else '反' for v in x[:10]), f'10 次 {sum(x[:10])} 正，110 次 {sum(x[:110])} 正，1010 次 {sum(x)} 正')
    print(f'公平硬币抛 10 次，偏出 7 正（或 3 正）这么多的机会 {2 * sum(binom(10, .5)[7:]):.3f}')
    L = np.exp(logL(7, 3)); print(f'似然：0.3 那格 {L[12]:.2e}，0.5 那格 {L[20]:.5f}，0.7 那格 {L[28]:.5f}（最高在 {TH[L.argmax()]:.2f}）')
    for k in ('flat', 'fair', 'cheat'):
        b, z = post(prior(k), 7, 3); print(f'先验 {k:5s}：总和 {math.exp(z):.6f}，最高 {TH[b.argmax()]:.3f}，平均 {mean(b):.3f}，95% {band(b)}')
    b = prior('flat')
    for v in x[:10]: b, _ = post(b, v, 1 - v)
    print('一次一次来和 10 次一起算，最大差', float(np.abs(b - post(prior('flat'), 7, 3)[0]).max()))
    for n in (110, 1010): h = sum(x[:n]); b, z = post(prior('flat'), h, n - h); print(f'抛到 {n} 次：平均 {mean(b):.3f}，95% {band(b)}，总和是 10 的 {z / math.log(10):.0f} 次方')
    cov = lambda n, p: sum(q for k, q in enumerate(logbinom(n, p)) if wilson(k, n)[0] <= p <= wilson(k, n)[1])
    print(f'Wilson 区间，抛 50 次，真的偏法 0.6：盖住的机会 {cov(50, .6):.3f}；0.5 是 {cov(50, .5):.3f}')
    print('100 回里盖住几回（种子 1 到 12）：', [sum(lo <= .6 <= hi for _, lo, hi in groups(.6, 50, 100, s)) for s in range(1, 13)])
    print(f'Hoeffding：抛 1000 次偏出 0.05 的机会不超过 {hoeffding(1000, .05):.4f}，公平硬币其实 {outside(1000, .5, .05):.4f}，0.6 的硬币 {outside(1000, .6, .05):.4f}')
    for e in (.05, .1): n = math.log(2 / .05) / (2 * e * e); m = next(m for m in range(10, 2000) if all(outside(k, .6, e) <= .05 for k in range(m, m + 12))); print(f'  误差 {e}、把握 95%：保证要 {math.ceil(n)} 次，0.6 的硬币其实 {m} 次左右就够（按正态估 {1.96**2 * .24 / e**2:.0f}）')
    b, _ = post(prior('flat'), 5, 3); print(f'打赌：只看最高那格 {TH[b.argmax()]} → {(1 - .625) ** 3:.4f}；41 格都算上 {float((b * (1 - TH) ** 3).sum()):.4f}（连续的是 1/11 = {1/11:.4f}）'); print('  真的比 40 万场：', *bet(400000))
    p = np.array([.01, .99]); l = np.array([.95, .05]); a = norm(p * l); c = norm(a * l); print(f'体检：查出一次 {a[0]:.3f}，再查出一次 {c[0]:.3f}')
    for n, h in ((50, 20), (500, 200)): print(f'抛 {n} 次出 {h} 正：什么都不信 {mean(post(prior("flat"), h, n - h)[0]):.3f}，信它公平 {mean(post(prior("fair"), h, n - h)[0]):.3f}')
