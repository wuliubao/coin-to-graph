"""第5层 反过来猜 的参考实现（需要 NumPy）。页面 layer5-bayes.html 里的数都和这里对得上。
python layer5.py"""
import csv, os
import numpy as np
from common import rng, pick, gauss, penguins, NAME

P = penguins(); V = np.array([p['v'] for p in P]); SP = np.array([p['sp'] for p in P]); N = len(SP); NAMES = ['阿德利', '帽带', '金图']
F = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'penguins.csv')
ISL = np.array([['Torgersen', 'Biscoe', 'Dream'].index(r['island']) for r in csv.DictReader(open(F, encoding='utf-8')) if r['body_mass_g'] != 'NA'])
COUNT = np.array([[int(((SP == k) & (ISL == j)).sum()) for j in range(3)] for k in range(3)])       # 每个品种在每座岛上见过几只

def hills(X, y, kind='qda', eps=0.):            # 每个品种一座钟形的山：平均、形状、占几成。形状：各不相同 qda、都一样 lda、正着摆 nb
    n = np.array([(y == k).sum() for k in range(3)]); mu = np.array([X[y == k].mean(0) for k in range(3)]); S = [(X[y == k] - mu[k]).T @ (X[y == k] - mu[k]) for k in range(3)]
    C = [sum(S) / n.sum()] * 3 if kind == 'lda' else [s / m if kind == 'qda' else np.diag(np.diag(s) / m) for s, m in zip(S, n)]
    return mu, np.array(C) + eps * np.eye(X.shape[1]), n / n.sum()

def height(X, H):                               # 三座山在 X 每一行脚下各多高
    mu, C, _ = H; out = []
    for k in range(3): d = X - mu[k]; out.append(np.exp(-.5 * (d * np.linalg.solve(C[k], d.T).T).sum(1)) / np.sqrt(np.linalg.det(2 * np.pi * C[k])))
    return np.array(out).T

def posterior(x, H, isl=None, plus=0):          # 第二行代码：比例 × 高度（× 在这座岛见到的机会），除以总和
    b = H[2] * height(np.array([x], float), H)[0]
    if isl is not None: b = b * (COUNT[:, isl] + plus) / (COUNT.sum(1) + 3 * plus)
    return b / b.sum()

wrong = lambda X, y, H: int(((H[2] * height(X, H)).argmax(1) != y).sum())

def loo(kind='lda', miss=None):                 # 轮流留一只；miss 是没量到的那个尺寸：把山往剩下的几个方向上压扁，协方差里划掉那一行一列就行
    k = [j for j in range(4) if j != miss]; e = 0
    for j in range(N):
        t = np.arange(N) != j; mu, C, pi = hills(V[t], SP[t], kind); e += (pi * height(V[[j]][:, k], (mu[:, k], C[:, k][:, :, k], pi)))[0].argmax() != SP[j]
    return int(e)

def softmax(A, Y, lam=.01, it=40):              # 直接学边界：三个品种各打一个分，除以总和；牛顿法，λ 拴一点点
    K, p = Y.shape[1], A.shape[1]; W = np.zeros((K, p))
    for _ in range(it):
        S = A @ W.T; Q = np.exp(S - S.max(1, keepdims=True)); Q /= Q.sum(1, keepdims=True); H = lam * np.eye(K * p)
        for a in range(K):
            for b in range(K): H[a * p:a * p + p, b * p:b * p + p] += (A.T * (Q[:, a] * ((a == b) - Q[:, b]))) @ A
        d = np.linalg.solve(H, ((Y - Q).T @ A - lam * W).ravel()).reshape(K, p); W = W + d
        if abs(d).max() < 1e-8: break
    return W
one = lambda Z: np.column_stack([np.ones(len(Z)), Z])

def few(m, runs=100, seed=1):                   # 每种只给 m 只，四个尺寸，剩下的来考：朴素贝叶斯、LDA、直接学边界，平均错几成
    r = rng(seed); E = np.zeros(3)
    for _ in range(runs):
        i = np.concatenate([np.where(SP == k)[0][pick(r, int((SP == k).sum()), m)] for k in range(3)]); o = np.ones(N, bool); o[i] = False; Z = (V - V[i].mean(0)) / V[i].std(0)
        E += [wrong(Z[o], SP[o], hills(Z[i], SP[i], k, 1e-3)) / o.sum() for k in ('nb', 'lda')] + [((one(Z[o]) @ softmax(one(Z[i]), np.eye(3)[SP[i]]).T).argmax(1) != SP[o]).mean()]
    return E / runs

def make(H, n, seed):                           # 照着山造企鹅：每座山抽 n 只
    r = rng(seed); out = []
    for k in range(3): L = np.linalg.cholesky(H[1][k]); out += [H[0][k] + L @ np.array([gauss(r), gauss(r)]) for _ in range(n)]
    return np.array(out)

X2 = V[:, :2]; PROBE, VETO, MAKE = (44.5, 18.6), (49., 18.5), 4      # 新来的那只；站错岛的帽带；造企鹅的种子

if __name__ == '__main__':
    H = hills(X2, SP); pc = lambda a: ' '.join(f'{v:.1%}' for v in a)
    for k in range(3): print(f'{NAMES[k]}：占 {H[2][k]:.1%}，嘴长平均 {H[0][k][0]:.1f}，嘴厚 {H[0][k][1]:.1f}，散开 {np.sqrt(H[1][k][0, 0]):.2f} 和 {np.sqrt(H[1][k][1, 1]):.2f}，一起变 {H[1][k][0, 1] / np.sqrt(H[1][k][0, 0] * H[1][k][1, 1]):.2f}')
    h = height(np.array([PROBE]), H)[0]; print(f'新来的 {PROBE}：三座山的高度 {h.round(4).tolist()}，乘上比例 {(h * H[2]).round(4).tolist()}，总和 {(h * H[2]).sum():.4f}，后验', pc(posterior(PROBE, H)))
    for k in ('lda', 'qda', 'nb'): G = hills(X2, SP, k); print(f'  {k}：342 只错 {wrong(X2, SP, G)}，四个尺寸错 {wrong(V, SP, hills(V, SP, k))}；新来的那只', pc(posterior(PROBE, G)))
    Z = (X2 - X2.mean(0)) / X2.std(0); W = softmax(one(Z), np.eye(3)[SP]); print('  直接学边界：错', int(((one(Z) @ W.T).argmax(1) != SP).sum()))
    a, b = hills(X2, SP, 'lda'), np.linalg.inv(hills(X2, SP, 'lda')[1][0]); w = b @ (a[0][0] - a[0][1]); print('  LDA 里阿德利和帽带的分数：', w.round(3).tolist(), f'起点 {-.5 * (a[0][0] @ b @ a[0][0] - a[0][1] @ b @ a[0][1]) + np.log(a[2][0] / a[2][1]):.2f}')
    print('每个品种在每座岛见过几只（托格森、比斯科、梦岛）', COUNT.tolist())
    for j, n in enumerate(('托格森', '比斯科', '梦岛')): print(f'  在{n}见到新来的那只：', pc(posterior(PROBE, H, j)), '｜每格先加 1：', pc(posterior(PROBE, H, j, 1)))
    print(f'嘴长 {VETO[0]}、嘴厚 {VETO[1]}，只看嘴', pc(posterior(VETO, H)), '｜在比斯科见到', pc(posterior(VETO, H, 1)), '｜加 1', pc(posterior(VETO, H, 1, 1)), '｜加 10', pc(posterior(VETO, H, 1, 10)))
    print('四个尺寸，LDA，轮流留一只，错几只：都量了', loo(), {('没量' + NAME[m]): loo(miss=m) for m in range(4)})
    for m in (3, 5, 10, 20, 50): print(f'每种只给 {m} 只，错几成（朴素贝叶斯、LDA、直接学边界）', pc(few(m)))
    M = make(H, 15, MAKE); print('照着山造出来的头三只', M[:3].round(1).tolist())
