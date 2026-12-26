"""把参考实现算出来的数打成 JSON，给 parity.js 和页面比。python parity_ref.py 0"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ref'))

def layer0():
    import math
    from layer0 import prior, post, mean, band, toss, groups, outside, bet
    o = {}
    for k in ('flat', 'fair', 'cheat'):
        o['pri_' + k] = prior(k).tolist()
        for h, t in ((7, 3), (65, 45), (607, 403), (0, 0), (1, 0), (0, 3)):
            b, z = post(prior(k), h, t); o[f'post_{k}_{h}_{t}'] = b.tolist() + [z, mean(b), *band(b)]
    for k in range(4): th, x = toss(k, 1010); o[f'coin{k}'] = [th] + x
    o['ci'] = [[lo, hi] for _, lo, hi in groups(.6, 50, 300, 8)]
    o['hoef'] = [math.log(2 / .05) / (2 * e * e) for e in (.05, .1, .2)]
    o['need'] = [next(m for m in range(max(10, int(3 * .6 * .4 / (e * e))), 4000) if all(outside(k, .6, e) <= .05 for k in range(m, m + 12))) for e in (.05, .06, .08, .1, .15, .2)]
    o['bet'] = list(bet(400000)); return o

def layer1():
    import numpy as np
    from layer1 import V, BL, BD, FL, MS, solve, stats, lad, resample, rng, pick
    x, y = V[:, FL], V[:, MS]; w = solve(x, y); _, sse, sst, r2, s = stats(x, y, w); o = dict(all=list(w), r2=r2, sd=s, sse=sse, sst=sst)
    i = pick(rng(28), 342, 20); a, b = x[i], y[i]; w20 = solve(a, b); q = stats(a, b, w20); o.update(i20=i, w20=list(w20), lad20=list(lad(a, b)), sse20=q[1], sst20=q[2])
    b2 = b.copy(); b2[int(np.argmin(a))] = 10000; o.update(odd=list(solve(a, b2)), oddlad=list(lad(a, b2)))
    for n in (10, 20, 50, 100): o[f'fan{n}'] = resample(n, 100).tolist()
    R = resample(20, 1000); o['cov1000'] = int(((R[:, 2] < w[1]) & (w[1] < R[:, 3])).sum())
    o['bill'] = list(solve(V[:, BL], V[:, BD])); o['swap'] = 1 / solve(y, x)[1]
    t = [10, 332, 154]; o['tri'] = list(solve(x[t], y[t]))
    o['ll'] = float((-.5 * ((y - w[0] - w[1] * x) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi))).sum()); return o

def layer2():
    import numpy as np
    from layer2 import rng, draw, errs, loo, posts, bias_var, days, smoother, exam, learn, many, U, BATCH, DAYS, EXAM
    o = {}; L = lambda a: np.asarray(a).tolist()
    for n in (12, 20, 40, 100):
        i = draw(rng(BATCH), n); e = [errs(i, k) for k in range(10)]; o[f'i{n}'] = i; o[f'e{n}'] = L([q[:2] for q in e[:6]]); o[f'e{n}~'] = L([q[:2] for q in e[6:]]); o[f'w{n}'] = [L(q[2]) for q in e[:5]]
    i = draw(rng(BATCH), 12); o['w9~'] = L(errs(i, 9)[2]); o['hinge'] = [L([*errs(i, k, 'hinge')[:2], *posts(U[i], k)]) for k in range(1, 7)]
    o['loo'] = [L([*loo(i, k)[0], loo(i, k)[1]]) for k in range(5)]; o['loo~'] = [float(loo(i, k)[1]) for k in (5, 6, 7)]; o['bv'] = L([bias_var(k) for k in range(10)])
    D = days(DAYS); o['days'] = L(D); o['curve~'] = [L(smoother(k) @ D[0]) for k in (1, 4, 9)]; a, b = exam(EXAM); o.update(exa=L(a), exb=L(b), exj=int(a.argmax()))
    o['learn~'] = L(learn((12, 40, 100), (1, 3, 9), 40, 3)); m = many(60, 1); o['many1'] = L(m[:, 0]); o['many9≈'] = L(np.quantile(m[:, 1], [.05, .5, .95])); return o

def layer3():
    import numpy as np
    from layer3 import rng, draw, curve, loo, evidence, bundle, spread, clues, ridge, lasso, junk, LAMS, BATCH, TWIN, JUNK, BUNDLE
    o = {}; L = lambda a: np.asarray(a, float).tolist(); i = draw(rng(BATCH), 12); C = [curve(i, l) for l in LAMS]; o['i'] = i; o['w'] = [L([*w, m, a, b]) for w, m, a, b in C[3:]]; o['w~'] = [L(c[2:]) for c in C[1:3]]
    o['loo'] = L([loo(i, l) for l in LAMS[4:]]); o['loo~'] = L([loo(i, l) for l in LAMS[2:4]]); o['ev'] = L([evidence(i, l) for l in LAMS[3:]]); o['post'] = L(bundle(i, 1, 30, BUNDLE)); o['spread'] = L([spread(i, 1, x) for x in (175, 200, 225, 235)])
    Z, b = clues(i); T, t = clues(i, TWIN); r = rng(TWIN); from common import gauss; from layer2 import V
    o['Z'] = L(Z); o['tb'] = [round(v + gauss(r), 1) for v in V[i][:, 2]]; o['round'] = [L(ridge(Z, b, l)) for l in (0, .3, 1, 3, 10, 30)]; o['dia~'] = [L(lasso(Z, b, l)) for l in (200, 500, 1000, 3000, 6000)]
    o['twin~'] = [L(ridge(T, t, 0)), L(ridge(T, t, 3)), L(lasso(T, t, 1000))]; w, e = junk(JUNK); o['junk~'] = L(w); o['junkte~'] = L(e); return o

def layer4():
    import numpy as np
    from layer4 import fit, cost, wrong, A1, A2, A3, MALE, one, ruler, V, SP, bend, giants, land, pfit, LAND
    o = {}; L = lambda a: np.asarray(a, float).tolist()
    for k, A in (('bm', A1), ('bd', A2), ('both', A3)): h = fit(A, MALE); o['h_' + k] = L(h); o['c_' + k] = L([cost(A, MALE, w) for w in h]); o['e_' + k] = [wrong(A, MALE, w) for w in h]
    m = SP != 1; A, t = one(ruler(V[m][:, 3]), ruler(V[m][:, 1])), (SP[m] == 0) * 1.; o['sep~'] = L(fit(A, t)); o['sep1'] = L(fit(A, t, 1.)); c = (SP == 1) * 1.; o['line'] = L(fit(bend('line'), c)[-1]); o['curve'] = L(fit(bend('curve'), c, it=25)[-1]); o['curveErr'] = wrong(bend('curve'), c, np.array(o['curve']))
    o['g'] = L(giants()); q = land(LAND); o['land'] = L(q); o['pois'] = L(pfit(one(np.arange(20.)), q)); return o

def layer5():
    import numpy as np
    from layer5 import hills, height, posterior, wrong, loo, softmax, one, few, make, V, X2, SP, COUNT, PROBE, VETO, MAKE
    o = {}; L = lambda a: np.asarray(a, float).tolist(); H = hills(X2, SP); T = np.array([PROBE, VETO])
    for k in ('qda', 'lda', 'nb'): G = hills(X2, SP, k); o['H_' + k] = [L(q) for q in G]; o['h_' + k] = L(height(T, G).ravel()); o['b_' + k] = L(posterior(PROBE, G)); o['w_' + k] = [wrong(X2, SP, G), wrong(V, SP, hills(V, SP, k))]
    o['count'] = COUNT.tolist(); o['isl'] = [[L(posterior(PROBE, H, j, q)) for q in (0, 1)] for j in range(3)]; o['veto'] = [L(posterior(VETO, H, 1, q)) for q in (0, 1, 10)]
    Z = one((X2 - X2.mean(0)) / X2.std(0)); W = softmax(Z, np.eye(3)[SP]); o['W'] = L(W); o['werr'] = int(((Z @ W.T).argmax(1) != SP).sum()); o['one'] = [[L(posterior([PROBE[j]], (H[0][:, [j]], H[1][:, [j]][:, :, [j]], H[2])))] for j in (0, 1)]
    o['loo'] = [loo(miss=m) for m in (None, 0, 1, 2, 3)]; o['few'] = [L(few(m, 20)) for m in (3, 10, 50)]; o['make'] = L(make(H, 15, MAKE)); return o

def layer6():
    import numpy as np
    from layer6 import scores, queue, at, cells, rates, roc, auc, allow, cheap, pairs, sick
    o = {}; S = scores(); Q = {u: queue(p) for u, p in S.items()}; L = lambda a: np.asarray(a, float).tolist(); q = Q['both']; W = [at(q, t) for t in (.5, .3, .7)]
    for u in S: o['p_' + u] = L(S[u]); o['i_' + u] = L(Q[u]['i']); o['cut_' + u] = Q[u]['cut']; o['t_' + u] = L(Q[u]['t']); o['roc_' + u] = L(roc(Q[u])); o['auc_' + u] = auc(Q[u])
    o['cells'] = [cells(q, k) for k in W]; o['rates'] = [[rates(q, k, r) for r in (1, 20, 100)] for k in W]; o['cheap'] = [cheap(q, c) for c in (.1, 1, 2, 5, 10)]; o['allow'] = [[allow(Q[u], f) for f in (.05, .1, .2, .3, .4, .5)] for u in ('bm', 'bd', 'both')]
    o['pairs'] = pairs(S['both'], 1000)[0]; o['hi'] = [int(pairs(p, 1000)[1]) for p in S.values()]; o['sick'] = [int(v) for v in sick()]; return o

def layer7():
    import math, numpy as np
    from layer7 import AG, CG, AC, MID1, UNIT1, MID2, UNIT2, STRAY, FAR, ODD, FOUR, LOSS, smo, hard, report, width, perceptron, gap, lines, miss, guests, study, ways, rng
    o = {}; L = lambda a: np.asarray(a, float).tolist(); (X, y, _), (A, t, _) = AG, AC; K = ('sq', 'ce', 'hinge', 'exp'); f = lambda X, y, r: L([*r['w'], r['b'], *report(X, y, r)]); g = rng(1)
    o['X'] = [L(P[0]) for P in (AG, CG, AC)]
    for k, P in (('ag', AG), ('cg', CG)): r = hard(P[0], P[1]); o[f'hard_{k}~'] = L([*r['w'], r['b'], *r['a']])
    o['soft~'] = [f(A, t, smo(A, t, C)) for C in (.01, .1, 1, 10, 100, 1000)]; Q, s = np.vstack([X, (np.array(STRAY) - MID1) / UNIT1]), np.append(y, -1.); o['stray~'] = [f(Q, s, hard(Q, s)), f(Q, s, smo(Q, s, 1.))]
    o['dir'] = [width(X, y, math.radians(a + 90)) for a in (5, 12, 20, 28, 40, 48, 60)]; o['perc'] = [[len(H) - 1, *L(H[-1][0]), gap(H[-1][0], X, y)] for H in (perceptron(X, y, g) for _ in range(12))]; o['loss'] = [[float(LOSS[k](m)) for k in K] for m in (-1, 0, .5, 1, 2, 3)]
    G = [guests(*q[:2]) for q in (FAR, ODD)]; o['guest'] = [L(q) for q in G]; o['lines~'] = []
    for q, c in ((np.zeros((0, 2)), 1.), (G[0], FAR[2]), (G[1], ODD[2])): w = lines(np.vstack([A, (q - MID2) / UNIT2]), np.append(t, np.full(len(q), c))); o['lines~'].append([[*L(w[k]), miss(w[k], A, t)] for k in K])
    o['study'] = [[*e, *n] for e, n in (study(m) for m in (5, 10, 20))]; o['ways~'] = [[v if v < 1e9 else -1 for v in ways(q)] for q in (FOUR, FOUR[:3])]; return o

def layer8():
    import numpy as np, layer8 as M
    o = {}; K = (1, 3, 5, 9, 15, 31, 51, 101, 151, 201, 251); L = lambda a: np.asarray(a, float).tolist(); o['ruler'] = [*L(M.MU), *L(M.SD)]
    for k, A in (('two', M.TWO), ('raw', M.RAW), ('all', M.Z)): R = M.orders(A); o['near_' + k] = [r[:15].tolist() for r in R]; o['wrong_' + k] = [M.wrong(R, v) for v in K]; o['left_' + k] = [M.left(R, v) for v in (5, 151)]
    W = M.orders(M.TWO, True); o['own'] = [M.wrong(W, v) for v in K]; J = [M.BL, M.BM]; q = (M.NEW - M.MU[J]) / M.SD[J]; o['new'] = [[*r[:60].tolist(), *(M.vote(r, k)[0] for k in (1, 5, 15, 51, 151))] for r in (M.near(M.far(M.TWO, q)), M.near(M.far(M.RAW, M.NEW)))]
    o['local'] = [[L(M.local(x, h)) for x in (180, 192, 205, 216, 228)] for h in (1, 3, 10, 100)]; o['loo'] = [M.loo_h(h) for h in M.HS]; I = M.TWELVE; o['twelve'] = [int(i) for i in I]; o['dual'], o['primal'] = [], []; x = np.array([.2])
    for k in ('dot', 'nine', 'bell'): a, m = M.dual(I, k); o['dual'].append([*L(a), m, float((m + M.like(x, M.U[I], k) @ a)[0]), *M.score(I, k)])
    for k in (1, 9): w, m = M.primal(I, k); o['primal'].append([*L(w), float(m + (.2 ** np.arange(k + 1)) @ w)])
    H = [M.road(h) for h in (None, .1, .3, .5, 1, 2, 5)]; o['road~'] = [[*L(r['f']), r['b']] for r in H]; o['count'] = [[r['sv'], r['bad']] for r in H]; o['fit'] = [M.road(h)['bad'] for h in (None, *M.WS)]; o['left1'] = [M.loo_road(h) if h is None or h >= .5 else M.LOO[h] for h in (None, *M.WS)]
    J = M.crowd(M.junk()); i = 308; o['crowd'] = []
    for b, q, D in J: r = M.near(D[i]); r = r[r != i]; o['crowd'].append([b, q, *r[:20].tolist(), M.vote(r, 5)[0]])
    o['side'] = [M.side(.1, d) for d in (1, 2, 3, 10, 100)]; Q = M.dots(2); o['dots'] = [L(d) for d in Q]; o['inside'] = [[M.inside(d, p) for d in Q] for p in (.01, .1, .5)]; return o

def layer9():
    import numpy as np, layer9 as M
    o = {}; V, S, A, Y = M.V, M.SP, M.ALL, M.V[:, 3]; F = lambda G: [[i, G[0][i]['b'][1], G[0][i]['b'][2], G[0][i]['b'][0]] for i in G[1]]; two, four, num = M.grow(V, S, A, M.TWO), M.grow(V, S, A, M.FOUR), M.grow(V, Y, A, M.TWO, 60, 0)
    left = lambda G, on, y, k: sum(len(G[0][i]['I']) * M.mess(M.count(y[G[0][i]['I']], k)) for i in M.leaves(G[0], on)); E = lambda G, y, k=3: [[M.wrong(G[0], set(G[1][:c]), y, k), left(G, set(G[1][:c]), y, k)] for c in range(len(G[1]) + 1)]
    o['cuts'] = [M.cuts(V[:, j], S) for j in range(4)]; o['drops'] = [M.drops(V[:, j], Y) for j in M.TWO]; o['two'], o['four'], o['num'] = F(two), F(four), F(num); o['bad'] = [E(two, S), E(four, S)]; o['rms'] = [M.rms(num[0], set(num[1][:c]), Y) for c in range(61)]; o['prune'] = []
    for G in (two, four): o['prune'].append([[len(M.leaves(G[0], on)), M.wrong(G[0], on, S), left(G, on, S, 3)] for on in (M.prune(G[0], S, f) for f in M.FEES)])
    o['loo'] = M.loo(M.TWO); o['lof'] = [int(v) for v in M.loo_fee(M.TWO, M.FEES)]; o['lor≈'] = M.loo(M.TWO, 60, Y, 0); f, e = M.batches(); o['first'] = [list(q) for q in f]; o['err'] = [float(q) for q in e]; o['quarrel'] = M.quarrel()
    Q = [M.SLANT, (M.turn(M.SLANT[0]), M.SLANT[1]), M.CROSS]; o['dots'] = [[X.tolist(), y.tolist()] for X, y in Q]; H = [(M.grow(X, y, np.arange(len(y)), [0, 1], k=2), y) for X, y in Q]; X, y = M.CROSS; H.append((M.grow(X, y, np.arange(len(y)), [0, 1], k=2, first=(0, .5)), y)); o['sq'] = [[F(G), E(G, y, 2)] for G, y in H]; o['ratio'] = [list(M.ratio(M.SPLIT[k])) for k in ('id', 'fl', 'isl')]; return o

def layer10():
    import numpy as np, layer10 as M
    o = {}; A, V = M.ALL, M.V; S = lambda T: [[int(t[0]), int(t[1]), t[2], t[3], *np.ravel(t[4]).tolist()] for t in T]; F = [M.wood(M.ONE, M.A, m) for m in range(3)]; H = [M.polls(g) for _, g in F]; W = M.wood(M.W1, M.A); q = M.tri(W[1])
    o['boot'] = [M.boot(b)[0].tolist() for b in (0, 1, 57)]; o['tree'] = [[S(T[b]) for b in (0, 7, 99)] for T, _ in F]; o['tally'] = [[[int((h[:, i] == c).sum()) for c in range(3)] for i in range(M.N)] for h in H]; o['one'] = [M.alone(h) for h in H]; o['all'] = [M.together(h) for h in H]
    o['wt'] = [S(W[0][b]) for b in (0, 50)]; o['tri'] = np.array(q).T.tolist(); o['legs'] = [list(M.legs(*q, n)) for n in (1, 3, 100)]; o['deep'] = S(M.full(V, M.W1, A, M.C)); o['boost'] = []
    for s in (1, .3, .1): E = M.boost(100, s)[1]; o['boost'].append([E[r].tolist() for r in (1, 2, 5, 15, 100)])
    T, E, _ = M.boost(1000, .3); o['thousand'] = M.rms(E[1000]); o['first'] = [S(T[r]) for r in (0, 1, 14)]; o['shrub'] = list(M.legs(*M.tri(M.shrubs()), 100)); a, K = M.ada(50); o['ada'] = [list(b) for b in a]; o['K'] = [K[r].tolist() for r in (1, 5, 20, 50)]; o['total'] = M.total(a, V)[19].tolist()
    o['jury'] = [[[M.jury(n, p, c) for c in (0, .2, .5)] for p in (.4, .51, .6, .8)] for n in (1, 3, 11, 101)]; o['line'] = [M.lines(b)[0].tolist() for b in (0, 1, 2, 99)]; L, G = M.fans(); o['fans'] = [list(M.legs(*M.tri(g), 100)) for g in (L, G)]; o['cur≈'] = [[M.voters(h, n) for n in M.NS] for h in H]; o['lob≈'] = [M.D[k] for k in ('1', '0.3', '0.1', 'stump')]; o['loa'] = M.loo_ada(50); return o

def layer11():
    import math, numpy as np, layer11 as M
    o = {}; L = lambda a: np.asarray(a, float).tolist(); Z = M.Z; X3 = Z[:, M.TRI]; S2 = M.cov(Z[:, M.TWO]); S3 = M.cov(X3); A = [M.axes(S) for S in (S3, M.cov(Z), M.cov(M.V))]; r = math.radians(-38)
    o['z'] = L(Z); o['s'] = [L(S2), L(S3)]; o['axes'] = [[L(w), L(U.T)] for w, U in A]; o['keep2'] = [M.keep2(math.radians(a)) for a in range(0, 181, 15)]; o['pull'] = L(M.pull(S2, [math.cos(r), math.sin(r)], 5))
    P = [M.lamp(p, q) for p, q in ((65.6, 124.4), (59.2, -129.9), (50, 55), (10, 20), (170, -170), (90, 0))]; o['lamp'] = L(P); o['lit'] = [1 - l @ S3 @ l / 3 for l in P]; o['dark'] = [M.near(X3 @ M.shade(l)) for l in P]
    T = [Z @ A[1][1], (M.V - M.V.mean(0)) @ A[2][1]]; o['four'] = [[M.near(t[:, k]) for k in ([0], [0, 1], [0, 2], [0, 3], [0, 1, 2], [0, 1, 2, 3])] for t in T]
    X, y = M.digits(); w, U = M.axes(M.cov(X)); C = (X - X.mean(0)) @ U; o['ink'] = [L(w[:30]), L(U.T[:20]), L(C[:50, :20])]; o['de'] = [M.first(C[:, :k], y) for k in (1, 2, 3, 5, 8, 10, 15, 20, 30, 64)]
    R, s, h = M.roll(); o['road'] = [L(R), L(s), L(h)]; o['go'] = []; o['lay~'] = []
    for k in (5, 6, 8, 10, 12, 15, 20, 30):
        D, W = M.hold(R, k); G = M.walk(W); i, j = np.nonzero(np.triu(np.isfinite(W), 1)); q = M.lay(G); o['go'].append([len(i), int((np.abs(s[i] - s[j]) > 2.5 * D[i, j]).sum()), L(G[M.PA]), L(G[7]), M.same(q[:, 0], s)])
        if k in (10, 15): o['lay~'].append(L(np.abs(q.T)))
    o['walks≈'] = [g[2][M.PB] for g in o['go']]; X, y = X[:500], y[:500]; o['pals'] = []; o['shove~'] = []
    for perp in (5, 30, 100): F = M.friends(X, perp); o['pals'].append(L(F[[0, 9, 499]])); o['shove~'].append([M.first(M.tsne(F, M.start(X, sd), 200), y) for sd in (0, 1)])
    F = M.friends(X, 30); o['start'] = [L(M.start(X, sd)) for sd in (0, 1)]; o['ten'] = L(M.tsne(F, M.start(X), 10)); o['all~'] = L(M.tsne(F, M.start(X), 200)); o['seed~'] = L(M.tsne(F, M.start(X, 1), 200))
    XS = Z[:, [M.FL, M.BL]]; o['net'] = []
    for on in (True, False):
        for t in (100, 1000, 3000): W = M.net(XS, t, on); o['net'].append([L(W), M.gap(XS, W), int(M.cross(W)), M.idle(XS, W)])
    return o

def layer12():
    import math, numpy as np, layer12 as M
    o = {}; L = lambda a: np.asarray(a, float).tolist(); H6 = lambda q: [[float(p), *L(m), float(S[0, 0]), float(S[0, 1]), float(S[1, 1])] for p, m, S in q]
    o['coins'] = [[[h[0], h[1], *L(h[2]), h[3]] for h in M.coins(a, b, 40)] for a, b in ((.6, .5), (.5, .5), (.51, .5), (.5 + 1e-6, .5), (.5, .6), (.2, .9))]; o['x'] = L(M.X)
    o['em'] = []
    for s in (134, 51, 33, 1, 2, 3): h = M.em(M.throw(s)); o['em'].append([len(h), [q[2] for q in h], [H6(h[t][0]) for t in (0, 1, 2, 5, 20, -1)], L(h[-1][1]), len(M.match(h[-1][1].argmax(1))[0]), [len(M.match(q[1].argmax(1))[0]) for q in h[:12]]])
    o['km'] = []
    for s in (134, 33, 1, 2, 3): h = M.kmeans(M.throw(s)); o['km'].append([len(h), [q[2] for q in h], L(h[-1][0]), L(h[-1][1]), M.match(h[-1][1])[0]])
    o['k'] = []
    for k in range(1, 7): h = M.em(M.throw(M.BEST[k], k), 600, 1e-7); o['k'].append([len(h), h[-1][2], -M.bic(h[-1][2], k) / 2, H6(h[-1][0])])
    r = M.em(M.throw(M.SEED))[-1][1]; o['line'] = [L(M.line(np.ones(M.N)))] + [L(M.line(r[:, k])) for k in range(3)] + [L(M.line((M.SP == s) * 1.)) for s in range(3)]
    X, y = M.moons(); o['moon'] = L(X); two = lambda z: min(int((z != y).sum()), int((1 - z != y).sum())); o['chain'] = [[M.chain(X, e)[1], L(M.chain(X, e)[0])] for e in (.8, 1.2, 1.6, 2, 2.4, 3, 3.2)]; o['join'] = M.joins(X)
    k = M.kmeans(M.throw(1, 2, X), X)[-1]; h = M.em(M.throw(1, 2, X), 500, 1e-7, X)[-1]; o['two'] = [L(k[0]), k[2], two(k[1]), H6(h[0]), h[2], two(h[1].argmax(1))]
    return o

def layer13():
    import itertools, numpy as np, layer13 as M
    o = {}; L = lambda a: np.asarray(a, float).tolist(); U = -1; o['joint'] = L(M.JOINT); o['ask'] = []
    for n in range(3 ** 5): e = {i: n // 3 ** i % 3 for i in range(5) if n // 3 ** i % 3 < 2}; z, p = M.ask(e); o['ask'].append([z, *p])
    W = M.nights(10000); o['nights'] = [list(x) for x in W[:1000]]; o['tally'] = [M.tally(W[:m]) for m in (1, 100, 1000)]; o['learn'] = [[[[U if v is None else v, n] for v, n in t.values()] for t in M.learn(W[:m], p)] for m in (100, 1000, 10000) for p in (0, 1)]
    o['kill'] = []
    for q in range(5):
        for ev in ({}, {2: 1, 4: 0}, {3: 1}):
            if q in ev: continue
            for od in itertools.permutations([i for i in range(5) if i != q and i not in ev]): b, n = M.ask2(q, ev, od); o['kill'].append([*b, n])
    F = M.tables({2: 1, 4: 0}); a, _ = M.kill(F, 1); b, _ = M.kill(a, 3); c, _ = M.kill(b); o['steps'] = [L(next(t for v, t in a if v == (0, 3)).ravel()), L(b[-1][1]), L(c[0][1])]; o['chain'] = [list(M.chain(n)) for n in range(2, 51)]
    o['order'] = []
    for od in itertools.permutations(range(5)): P = M.draw(od); o['order'].append([list(M.size(P)), [[i, list(s)] for i, s in P.items()]])
    o['ring'] = [list(M.ring(i)) for i in range(5)]; o['know'] = [L(M.know(k)) for k in range(3)]; o['split'] = M.split(); return o

def layer14():
    import layer14 as M
    r = M.rng(5); Ts = [M.T0] + [[[1 + int(r() * 200) for _ in range(4)] for _ in range(4)] for _ in range(12)]; o = {'joint': [], 'ask': []}; fl = lambda T: [v for t in T for v in t]
    for T in Ts:
        p, Z = M.joint(T); o['joint'].append([Z, *p, *fl(M.pairs(p))])
        for n in range(81): o['ask'].append(M.ask(T, {i: n // 3 ** i % 3 - 1 for i in range(4) if n // 3 ** i % 3}))
    o['turn'] = [[list(s), [list(a) for a in M.arrows(s)], M.sinks(s)] for s in M.TURN]; o['nights'] = [M.nights(m) for m in (1, 100, 1000)]; o['seen'] = M.SEEN; o['fit'] = [[*fl(T), M.gap(T), *M.joint(T)[0]] for T in M.fit(40)]
    o['same'] = M.SAME.tolist(); o['pic'] = []; ys = [M.TRUE ^ M.bit(d) for d in range(16)] + [M.TRUE, 0] + [int(r() * 65536) for _ in range(6)]
    for W in (1, 2, 3, 4, 9, 12, 27, 30, 50):
        for y in ys: P = M.pic(y, W); o['pic'].append([P['top'], P['p'], P['one'], P['logz'], M.rank(P, y), M.rank(P, M.TRUE)])
    o['votes'] = [[M.votes(y, d) for d in range(16)] for y in ys]; o['fixed'] = [[int(v) for v in M.fixed(W)] for W in M.WS]; o['fixn'] = [sum(v) for v in o['fixed']]; o['big'] = [M.BIG.ravel().tolist(), M.dirty().ravel().tolist()]; o['cost'] = [[float(v) for v in M.cost(n)] for n in range(2, 25)]; return o

def layer15():
    import layer15 as M
    r = M.rng(5); o = {'hill': []}; E = M.truth()
    for _ in range(40): t = r(); o['hill'].append([M.lone(t), M.ltwo(t)])
    def w(*q): X, U, A, V = M.walk(*q, 100000); return [X[:2001], U[:400], A[:400], V[:400], *[v for n in (200, 2000, 10000, 100000) for v in M.sums(X[51:n + 1])], M.went(X), X[-1]]
    o['walk'] = [w(*q) for q in (('one', .2, 346, .7), ('one', .01, 346, .52), ('one', 1, 346, .52), ('two', .1, 346, .2), ('two', .3, 347, .8), ('two', .7, 346, .2))]; o['score'] = []
    for _ in range(30): m = r(); s = .03 + .37 * r(); o['score'].append([v for k in ('one', 'two') for v in (M.score(k, m, s), M.back(k, m, s))])
    o['top'] = [M.total('one'), M.total('two'), *M.moment('one'), *M.moment('two')]; o['climb'] = [[list(q) for q in M.climb('one', .6, .12)], [list(q) for q in M.climb('two', .4, .12)]]
    o['pic'] = [M.T, M.Y, E]; o['odds'] = [[M.odds(k, y) for k in range(-4, 5)] for y in (0, 1)]; G = M.gibbs(1100); o['gibbs'] = [G[k] for k in (1, 2, 12, 100, 400, 1100)]; o['count'] = []; o['field'] = []
    for n in (1, 10, 100, 1000): p = M.share(G, 100, 100 + n); o['count'].append([M.far(p, E), M.wrong(p), M.unsure(p), *p])
    for m in (None, [.999] * 576): F = M.field(m); z = F[-1]; o['field'].append([len(F), *map(M.bound, F), M.wrong(z), M.unsure(z), M.far(z, E), *z])
    C = M.cool(100, 346); o['cool'] = [[M.tally(c) for c in C], C[-1]]; o['rain'] = []
    for d in (2, 3, 5, 10): h = M.rain(30000, d); o['rain'].append([M.ball(d), *[sum(h[:n]) for n in (100, 1000, 10000, 30000)], *map(int, h[:500])])
    return o

def layer16():
    import layer16 as M
    np = M.np; o = {'deal': [], 'road': [], 'kal': [], 'swarm': []}; L = lambda a: np.asarray(a, float).tolist()
    for n, s in ((60, 3694), (200, 1000), (200, 1499)):
        S, O = M.deal(n, s); l = M.LIK[O]; B, F = M.track(M.COIN, [.5, .5], l); G = M.smooth(M.COIN, B); V, v = M.best(M.COIN, [.5, .5], l); o['deal'].append([S, O, L(B), L(F), L(G), V, v, *M.four(S, O)[:2], M.four(S, O)[2], M.four(S, O)[3]])
    for q, R, s in ((.5, 3, 5209), (.1, 1, 5209), (1, 6, 5209), (.5, 3, 77)):
        X, Z, Y = M.road(q, R, s); B, F = M.grid(Z, q, R); V, v = M.best(M.block(q), np.full(M.N, 1 / M.N), [M.glow(z, R) for z in Z]); o['road'].append([X, Z, Y, L(B), L(F), L(M.smooth(M.block(q), B)), V, v, L(np.array(M.spot(B)).T)])
    X, Z, Y = M.road(); D = range(16, 26); o['dark'] = L(M.grid(Z, dark=D)[0]); o['two'] = L(M.grid2(Z, Y)[0])
    for q, R, d, k in ((.5, 3, 0, None), (.5, 3, 1, None), (.5, 3, 0, .8), (1, .1, 0, None), (.02, 6, 1, None)): o['kal'].append(L(M.kalman(M.road(q, R)[1], q, R, D if d else (), k)))
    o['settle'] = [M.settle(*q) for q in ((.5, 3), (.5, .1), (.5, 6), (.02, 1))]; o['fixed'] = [[M.fixed(k, .5, 3), M.fixed(k, .1, 1)] for k in (.02, .1, .21, .5, .8, 1)]
    for n, s, k in ((300, 9001, 2), (10, 9002, 2), (10, 9003, 2), (30, 9002, 2), (100, 9004, 1)): H = M.swarm(n, s, *(Z, Y)[:k]); o['swarm'].append([[list(h) for h in H], int(M.lost(H, X)), [M.near(h[2], x) for h, x in zip(H, X)]])
    return o

def layer17():
    import layer17 as M
    np = M.np; L = lambda a: np.asarray(a, float).tolist(); S = lambda q: [*L(q[0]), *L(q[1]), *L(q[2]), q[3]]; G = M.G; z = lambda v: 0. if abs(v) < 1e-9 else float(v); o = {}
    o['road'] = [L(M.P), L(M.Y)]; o['like'] = [L(M.like([3.7 * k for k in (0, 1, 4, 8, 15, 30)], G, k, 5. if k == 'bell' else 8.)) for k in ('bell', 'sharp', 'cycle', 'line')]
    def e0(j, w): r = M.rng(4000 + j); return L(M.HIGH * M.root(w) @ [M.gauss(r) for _ in G])
    o['draw~'] = [e0(j, 8.) for j in (0, 1, 7)]; o['draw2~'] = [e0(3, w) for w in (.2, 2., 30.)]
    o['see'] = [S(M.see(X)) for X in (M.FOUR, M.EIGHT, [30], [0, 60, 33])]; o['kern'] = [S(M.see(M.FOUR, k)) for k in ('sharp', 'cycle', 'line')]; o['wide'] = [S(M.see(M.EIGHT, w=w)) for w in (1, 1.5, 3, 12, 20, 30)]
    o['in'] = [[M.inside(*q[1:3]), M.rms(q[1] - M.P)] for q in (M.see(M.FOUR), M.see(M.EIGHT), M.see(M.EIGHT, w=30), *(M.see(M.FOUR, k) for k in ('sharp', 'cycle', 'line')))]
    o['two'] = [list(map(float, M.two(d))) for d in (1, 2, 4, 8, 16, 30)]; o['two3'] = [list(map(float, M.two(5, y)[:4])) for y in (-9.5, -2, .4, 8)]
    o['trio'] = [[*S_.ravel().tolist(), *map(z, J.ravel()), z(M.left(J))] for k in ('chain', 'meet') for c in (.3, .8, .95) for S_, J in [M.trio(k, c)]]; o['drops'] = []
    for k in ('chain', 'meet'):
        for c in (.3, .8): D = M.drops(k, c, 500, 65); o['drops'].append([L(D), M.tie(D), *[[len(s), M.tie(s)] for s in (M.slab(D, v) for v in (3, 0, -4))]])
    p, F = M.pour(); o['count'] = [[len(s[0]), *map(int, s[0][:60])] for s in p]; o['pour~'] = [[s[1], *L(s[2]), *L(s[3])] for s in p]; o['rain~'] = [L(F[j]) for j in (0, 59, p[0][0][5], p[2][0][0])]
    b, l = M.vote(); o['vote'] = [L(l), L(b)]; o['next'] = M.widest(12); o['rand'] = [round(float(v), 2) for v in np.mean([[1.96 * M.see(M.random_send(12, 500 + k)[:n])[2].max() for n in range(1, 13)] for k in range(500)], 0)]
    o['tw'] = M.TW; o['bars'] = [float(M.errs(M.TW, 1)[1]), float(M.curve(M.TW, 1)[3])]; o['pick'] = list(M.pickone(M.TW)); f = lambda *q: (M.fat(M.TW, *q), M.exam(M.TW, *q))
    o['fat'] = [[*L(r[3]), *L(r[0]), *L(r[1]), *e] for r, e in (f(*q) for q in ((27, 1200, 400), (12, 800, 400), (12, 800, 100), (60, 3000, 400)))]; o['fat~'] = [[*L(r[0]), *L(r[1]), *e] for r, e in (f(*q) for q in ((12, 800, 20), (12, 800, 5), (12, 800, 2)))]
    return o

def layer18():
    import summary as M
    np = M.np; L = lambda a: np.asarray(a, float).tolist(); o = {}; P = dict(num=np.array([[172.], [200], [215.5], [231]]), sex=np.array([[0, -.5], [-1.2, .3], [.8, 1.4], [1.5, -1.1]])); wild = ('num', 'bend', 'abs', 'same', 'no')
    one = lambda s, **q: [*M.score(*s, **q), *L(M.knob(*s, P[s[0]], **q))]; sp = lambda s: tuple(s.split(','))
    o['tw'] = M.TW; o['ft'] = [int(i) for i in M.FT]; o['qz'] = L(M.QZ); o['lam'] = [M.lam0(t, a, f, l, k) for t, a, l, k, f in M.ALL]; o['knob~'] = [one(s) for s in M.ALL if s != wild]; o['wild≈'] = one(wild); o['odd~'] = [one(s) for s in (('num', 'bend', 'sq', 'same', 'both'), ('num', 'line', 'huber', 'same', 'no'), ('sex', 'bump', 'ce', 'same', 'round'), ('sex', 'bend', 'ce', 'same', 'square'))]; o['names'] = [int(s in M.NAMES) for s in M.ALL]
    o['turn~'] = [one(sp(s), **q) for s, q in (('num,bend,sq,same,round', dict(lam=.03)), ('num,bend,sq,same,round', dict(lam=40)), ('num,bump,sq,same,round', dict(w=12)), ('num,bump,sq,same,round', dict(w=51)), ('num,line,abs,near,no', dict(h=4)), ('num,line,sq,near,square', dict(h=15, lam=50)), ('sex,bump,hinge,same,round', dict(w=.4)), ('sex,bump,ce,same,round', dict(w=1.8, lam=8)), ('sex,bend,ce,near,no', dict(h=1.3)), ('sex,line,hinge,near,round', dict(h=.3, lam=.1)))]
    y = M.MASS[M.TW].astype(float); y[3], y[8] = 6000, 2600; o['drag~'] = [one(sp(s), y=y) for s in ('num,line,sq,same,no', 'num,step,sq,same,no', 'num,step,abs,near,round', 'num,bump,sq,same,round')]
    A = (('sq', 0), ('round', 3), ('round', .2), ('round', 60), ('square', 1000), ('square', 63), ('square', 8000), ('abs', 0), ('ce', 0)); o['low~'] = [L(M.bottom(p, l)) for p, l in A]; o['hill'] = []; o['bowl'] = []
    for p, l in A:
        J = M.bowl(p, l, *M.grid(p, 201 if p == 'ce' else 401)); _, t, m, s = M.hill(p, l); o['hill'].append([float(J.min()), *t, *m, *s]); o['bowl'].append([float(M.bowl(p, l, *np.array(q, float).reshape(2, 1, 1))[0, 0]) for q in (((1.5, 2.5), (4, 4)) if p == 'ce' else ((700, -300), (-100, 250)))])
    o['sit'] = [np.where(M.exam(f, M.ASK[q], s))[0].tolist() for q, s in (('sex', 1), ('chin', 1), ('dream', 1), ('coin', 1), ('sex', 7)) for _, _, f in M.HOW]; o['fold'] = [[L(f) for f in M.folds(s)] for s in (1, 2, 20)]; o['tests'] = [M.D['ask'][q] for q in ('sex', 'chin', 'dream', 'coin')]; o['give'] = M.D['give']
    T = {s: M.score(*s)[1] for s in M.ALL}; o['rank'] = [sorted(round(v, 1) for s, v in T.items() if s[0] == 'num'), sorted(round(v * (M.N - 40)) for s, v in T.items() if s[0] == 'sex')]
    o['leaf'] = [M.choose(False, 'groups'), M.choose(False, 'squeeze'), M.choose(link='time'), M.choose(link='neighbour'), M.choose(link='cause'), M.choose(number=True, hand='straight'), M.choose(number=True, hand='few'), M.choose(number=True, hand='many'), M.choose(reason='numbers'), M.choose(reason='questions'), M.choose(hand='few'), M.choose(hand='wide'), M.choose(hand='many')]
    return o

def branch1():
    import branch1 as M
    np = M.np; L = lambda a: np.asarray(a, float).tolist(); g = lambda h, c: [*L(np.ravel(h)), *L(c), *L(np.linalg.solve(h, c)), *L(np.linalg.eigvalsh(h))]; o = dict(g=[g(M.H, M.C), g(M.HZ, M.CZ)], s0=float(M.S0)); q0 = M.START * M.RULER
    o['walk'] = [[L(M.walk(k, w, 60, e, b)) for w in ((-3.2, 1), (1.4, 1.3))] for k, e, b in (('gd', .1, 0), ('gd', .9, 0), ('gd', 1.1, 0), ('mom', .5, .9), ('mom', .5, .8), ('nes', .5, .9), ('adam', .2, 0), ('adam', .05, 0))]
    o['first'] = [M.first(M.walk('gd', M.START, 1500, e)) for e in (.05, .1, .3, .5, .7, .9, 1, 1.02)]; o['firsts'] = [M.first(M.walk(k, M.START, 2000, e, b)) for k, e, b in (('mom', .5, .5), ('mom', .5, .7), ('mom', .5, .8), ('mom', .5, .9), ('mom', .5, .95), ('nes', .5, .5), ('nes', .5, .8), ('nes', .5, .9), ('nes', .5, .95), ('adam', .02, 0), ('adam', .05, 0), ('adam', .1, 0), ('adam', .2, 0), ('adam', .3, 0), ('adam', .5, 0))]
    o['round'] = [M.first(M.walk('gd', q0, 400, e, h=M.HZ, c=M.CZ), M.HZ, M.WZ) for e in (.1, .3, .5, .8, 1, 1.2)]
    o['turn'] = [[*L(np.ravel(h)), *L(c), *L(w), M.first(M.walk('adam', w, 1500, .2, h=h, c=c), h), M.first(M.walk('gd', w, 1500, .9, h=h, c=c), h)] for d in (0, 15, 30, 45, 60, 75, 90) for h, c, w in [M.turn(d)]]; o['narrow'] = [[float(v) for v in M.race2(k)[:3]] for k in (1, 1.5, 2, 3, 5, 7, 10)]
    o['crew'] = [[L(R), [[int(j) for j in i] for i in I[:5]]] for n, s, d in ((1, 4, 0), (8, 4, 0), (8, 5, 0), (8, 4, .1), (32, 9, 0)) for R, I in [M.crew(M.FAR, n, .5, 60, s, d)]]
    o['pass'] = [M.RHO, M.LOW, *[L(M.walk(k, M.PASS, 120, .1, b, slope=M.dpass)) for k, b in (('gd', 0), ('mom', .8), ('nes', .8))]]; o['jump'] = L(M.jump(M.PASS, 5)); o['down'] = [M.down(M.walk(k, M.PASS, 400, .1, b, slope=M.dpass)) for k, b in (('gd', 0), ('mom', .8), ('nes', .8))]
    o['pit'] = [[*L(p), float(M.pit(p)), *L(M.dpit(p))] for p in M.PITS]; o['drops'] = [L(M.drops(60, 6, q)[:, -1]) for q in (False, True)]; o['into'] = [[M.into(M.drops(60, s, q)) for q in (False, True)] for s in (1, 2, 3, 6)]; o['try'] = M.TRY
    return o

def branch2():
    import branch2 as M
    np = M.np; L = lambda a: np.asarray(a, float).tolist(); F = lambda *a: L(np.concatenate([np.ravel(v).astype(float) for v in a])); p, q, m = M.load(); ex = [10, 11, 12, 45, 4, 15, 6, 81, 8, 29]; x = M.board(M.X[ex]); y = M.Y[M.EXAM]; o = {}
    o['press'] = [L(M.press(M.PENG, w)) for w in M.STAMP.values()]; o['moved'] = L(M.press(M.move(M.PENG, 0, -2), M.STAMP['left'])); o['down'] = L(M.move(M.PENG, 3, 1)); o['split'] = [int(i) for i in (*M.LEARN, *M.EXAM)]; o['order'] = [int(i) for i in M.MIX]
    def read(p, x): _, at, h, z = M.look(p, x); return [F(h[i], at[i], z[i], M.soft(z[i:i + 1])) for i in range(len(x))]
    o['read'] = read(p, x); o['mix'] = read(m, x[:, M.MIX]); o['line'] = L(M.board(M.X[ex], 1, -1) @ q['V'] + q['c']); o['spin'] = [L(M.spin(M.X[15:16], d)[0]) for d in (15, 45, 100, 180)]
    o['maps'] = [list(v) for v in zip(M.shifts(p), M.shifts(q))]; o['turns'] = [[M.wrong(k, M.spin(M.X[M.EXAM], d), y) for k in (p, q)] for d in M.TURN]; o['score'] = [M.wrong(p, M.board(M.X[M.EXAM]), y), M.wrong(q, M.board(M.X[M.EXAM]), y), M.wrong(m, M.board(M.X[M.EXAM])[:, M.MIX], y)]
    z, log = M.learn(); o['hist'] = log; o['learn~'] = F(*[z[k] for k in 'wbWB']); o['fresh'] = F(*[M.fresh(3)[k] for k in 'wbWB']); o['view'] = [M.view(s) for s in ('c', 'cc', 'ccc', 'cp', 'cpcp', 'cpcpcp', 'cpc', 'ccpccpcc')]
    o['stack'] = [F(w) for w in M.stack(5, 1, 3)[0]]; o['tell'] = [M.tell(L, n) for L in (10, 20, 40) for n in (0, 1)]; o['deep'] = [[a, round(b, 1), round(c, 1)] for a, b, c in M.DEEP]; o['year'] = [list(v) for v in M.YEAR] + [[M.HUMAN]]
    return o

def branch3():
    import branch3 as M
    np = M.np; L = lambda a: np.asarray(a, float).tolist(); N = M.load(); ex = [10, 11, 12, 45, 4, 15, 6, 81, 8, 29]; x, q = M.X[M.LEARN], M.X[M.EXAM]; m, V = N['flat']; o = {}
    c = [(M.X[ex] - m) @ V] + [M.code(N[k][0], M.X[ex], n) for k, n in (('ae2', 2), ('vae2', 2), ('ae10', 10))]; o['code'] = [L(c[0]), L(c[1][0]), L(c[2][0]), L(c[2][1]), L(c[3][0])]; o['paint'] = [L(m + c[0] @ V.T)] + [L(M.paint(N[k][1], c[i][0])) for i, k in ((1, 'ae2'), (2, 'vae2'), (3, 'ae10'))]
    K = ('ae2', 'ae10', 'vae2', 'vae10'); mk = {k: M.make(k, 6) for k in K}; o['make'] = [L(mk[k]) for k in K]; o['read'] = [[[int(a), float(b)] for a, b in zip(*M.read(mk[k]))] for k in K]; big = {k: M.make(k, 2000) for k in K}
    o['made'] = [[round(M.sure(v)[0], 4), round(M.gap(v), 3)] for v in (*[big[k] for k in K], q)]; U = lambda n: M.flat()[1](n); fl = lambda n: M.flat()[0] + (q - M.flat()[0]) @ U(n) @ U(n).T
    E = lambda k, n: M.code(N[k][0], q, n)[0]; C = lambda k, n: M.code(N[k][0], x, n)[0]; o['err'] = [round(M.rms(fl(2), q), 3)] + [round(M.rms(M.paint(N[k][1], E(k, n)), q), 3) for k, n in (('ae2', 2), ('vae2', 2), ('ae10', 10))]; o['near'] = [M.near((x - m) @ V, (q - m) @ V)] + [M.near(C(k, n), E(k, n)) for k, n in (('ae2', 2), ('vae2', 2), ('ae10', 10))]
    a, w = M.code(N['vae2'][0], x, 2); o['kl'] = [M.far(a, w), *L(np.sqrt((w ** 2).mean(0) + a.var(0)))]; d = M.dirty(M.X[[45]], M.Dice(60)); o['mend'] = [L(d[0]), L(M.paint(N['mend'][1], d)[0])]; r = M.dirty(q, M.Dice(60)); o['fixed'] = [int((M.read(v)[0] != M.Y[M.EXAM]).sum()) for v in (q, r, M.paint(N['mend'][1], r))]
    D = M.dream(40, 5, keep=(1, 5)); o['dream'] = [L(D[0]), L(D[1]), L(D[5])]; D = M.dream(1000, 50, keep=(1, 2, 5, 10, 20, 50)); o['lamp'] = [[t, round(M.sure(D[t])[0] * 100)] for t in (0, 1, 2, 5, 10, 20, 50)]
    o['hill'] = [[float(M.PI[k]), *L(M.MU[k]), *L(M.CV[k].ravel())] for k in range(3)]; o['best'] = [M.best(a, s) for a, s in (((-1.6, -1.7), .5), ((0, 0), 1), ((1.2, -.4), .8), ((3, 3), .4))]
    pt = np.array([[-2, -2], [0, 0], [1.3, .7], [-1, 1.5], [2.5, -1.]]); f = lambda H, t: [L(H[t][0]), L(H[t][1]), [H[t][2], H[t][3]], L(M.sig(M.go(H[t][4], pt, M.lean)[0][-1])[:, 0])]
    H = M.duel(300, at=(0, 100, 300)); o['duel~'] = [f(H, t) for t in (0, 100, 300)]; H = M.duel(150, 1, 5, at=(50, 100, 150)); o['mono≈'] = [f(H, t) for t in (50, 100, 150)]
    W = M.wipe(M.Dice(80).g(300, 2)); o['wipe'] = [L(W[i]) for i in (0, 10, 25, 40)]; o['clean'] = L(M.tally(W[40])); a, s = M.blur(23); o['blur'] = L(a * M.Z + s * M.Dice(81).g(342, 2)); return o

def branch4():
    import branch4 as M
    np = M.np; L = lambda a: np.asarray(a, float).tolist(); N = M.load(); w = N['watch']; o = {}; s, q = M.deal16(M.NC, M.DEAL); S, O = np.array(s)[:, None], np.array(q)[:, None]; x = 2. * O[:, :, None] - 1; B = M.exact(O); e = M.both(N['ends'], O); h = np.array([k[0] for k in M.run(w, x)[1:]])[:, 0, 0]
    o['deal'] = [L(s), L(q)]; o['mem'] = L(h); o['guess'] = L(M.guess(w, O)[:, 0]); o['book'] = L(B[:, 0]); o['back'] = L(M.again(B)[:, 0]); o['ends'] = [L(e[0][:, 0]), L(e[1][:, 0]), L(e[2][:, 0])]; hit = lambda g: int(((g > .5) == (S > .5)).sum()); o['hit'] = [hit(O), hit(M.guess(w, O)), hit(B), hit(e[2]), hit(M.again(B))]
    d, k = [], 1.
    for v in h[::-1]: d.append(k); k *= (1 - v * v) * w['U'][0, 0]
    o['slope'] = L(d[::-1]); K = (0, 1, 20, 50, 100, 200, 400, 800, 1200, 2000); H = M.watch(at=K); o['five~'] = [[float(H[k][q].ravel()[0]) for q in 'WUbVc'] for k in K]
    S, O = M.dealer(1000, 200, M.Dice(900)); B = M.exact(O); acc = lambda g: round(float(((g > .5) == (S > .5)).mean()), 3); fine = lambda g: round(float(-(S * np.log2(g) + (1 - S) * np.log2(1 - g)).mean()), 3); o['avg'] = [acc(O), acc(M.guess(w, O)), acc(B), acc(M.both(N['ends'], O)[2]), acc(M.again(B))]; o['fine'] = [fine(M.guess(H[k], O)) for k in (0, 50, 100, 200, 400, 800, 1200, 2000)]; o['table'] = [[t, M.TABLE['rnn'][t], M.TABLE['lstm'][t]] for t in M.TABLE['rnn']]
    f = np.r_[1., M.Dice(12).u(39) < .5]; o['first'] = L(f); x = (2. * f - 1)[:, None, None]; y = x.copy(); y[0] *= -1; T = []
    for j, p in enumerate(N['first']): a, b = M.run(p, x), M.run(p, y); T.append([L([k[j][0] for k in a[1:]]), L([k[j][0] for k in b[1:]]), float((a[-1][0] @ p['V'] + p['c'])[0, 0]), float((b[-1][0] @ p['V'] + p['c'])[0, 0])])
    o['twice'] = T; o['spread'] = [M.flip(M.fresh('rnn', 1, 8, 1, M.Dice(1), .9), 40), M.flip(M.fresh('lstm', 1, 8, 1, M.Dice(1), 1., 5.), 40)]; x, C = M.night(1, 40, M.Dice(2)); G, R = N['guard']; o['night'] = L(C[:, 0]); o['listen'] = [[float(k[i][0, 0]) for i in (0, 1, 2, 3, 4, 5)] for k in M.run(G, x)[1:]]; o['plain'] = [L(k[0][0]) for k in M.run(R, x)[1:]]; o['inout'] = [[M.inout(G, n), M.inout(R, n)] for n in (5, 9, 10, 12, 15, 20, 30, 40, 80)]
    def go(P, a, most):                                             # 读一串，写一串，每一步的记忆和十一个字各几成
        E, W = P; z = np.zeros((1, 16)); K = M.run(E, np.eye(13)[a][:, None], (z, z)); s, q, w, p = K[-1][:2], 10, [], []
        for _ in range(most):
            s = M.run(W, np.eye(11)[[q]][None], s)[-1][:2]; v = (s[0] @ W['V'] + W['c'])[0]; v = np.exp(v - v.max()); p.append(L(v / v.sum())); q = int(v.argmax())
            if q == 10: break
            w.append(q)
        return [a, [[L(k[0][0]), L(k[1][0])] for k in K[1:]], p, w]
    o['relay'] = [go(N['numbers'], [M.CH.index(c) for c in M.say(n)], 6) for n in (325, 2026, 14, 4004, 9999, 600, 10)]; o['copy'] = [go(N['copies'], [int(c) for c in v], len(v) + 2) for v in ('2718', '31415926535')]; P = M.pairs(range(1, 10000)); o['bad'] = [n + 1 for n, (a, (_, b)) in enumerate(zip(M.write(*N['numbers'], P, 6), P)) if a != b]
    o['exact'] = [round(float(np.mean([a == b for a, (_, b) in zip(M.write(*N['copies'], Q, n + 2), Q)])), 3) for n in range(1, 13) for Q in [M.digits(M.Dice(500 + n), 1000, n, n)]]; o['cliff'] = [L(M.cliff(*q)) for q in ((.6, 1.8), (1.5, -2), (2.2, 1.2), (3.3, -.12), (3, .5), (2.6, -1))]; o['hike~'] = [L(M.hike(c)) for c in (0, .5)]; return o

def branch5():
    import branch5 as M
    np = M.np; L = lambda a: np.asarray(a, float).tolist(); X = M.letters(); S, G, M0, M1 = M.load(); F = M.rulers(X[:100], S, G); W = tuple(M.TURNS); R = ('px', 'num', 'cls', 'quiz'); o = {}; five = np.arange(5)
    def deal(t): c, w = M.table(t); return c, w, np.array([X[a, i] for a, b in zip(c, w) for i in b])
    c, w, D = deal(1379); V = {r: np.array([F[r][a, i] for a, b in zip(c, w) for i in b]) for r in R}; hit = lambda A, q: M.near(A, q).argmin(1); ref = M.spread(V['quiz']); y = np.repeat(five, 20); o['map'] = [L(ref if r == 'quiz' else M.turned(M.spread(V[r]), ref)) for r in R]; o['right'] = [int((hit(V[r][::20], V[r]) == y)[np.arange(100) % 20 > 0].sum()) for r in R]
    for r in R: o['see_' + r] = L(V[r])
    flat = lambda D: D.reshape(5, 20, 225); mean = lambda D, k: flat(D)[:, :k].mean(1); o['ask'] = L(M.near(mean(D, 1), D[[87]].reshape(1, -1))[0]); o['avg'] = [L(M.near(mean(D, k), D[[77]].reshape(1, -1))[0]) for k in range(1, 11)]; o['fifty'] = [[int((hit(flat(E)[:, :k].sum(1), flat(E)[:, 10:].reshape(50, -1) * k) == np.repeat(five, 10)).sum()) for k in range(1, 11)] for t in (1379, 2298, 1052, 5910, 2977, 4133, 2592) for E in [deal(t)[2]]]
    def lesson(D, m, k, seed): P, v = M.lesson(m, S, flat(D)[:, :k].reshape(-1, 15, 15), np.repeat(five, k), seed); return P, v, (M.look(P, D)[0] @ v[0] + v[1]).argmax(1)
    for m in W: P, v, p = lesson(D, m, 1, 1); o['net_' + m + '~'] = [L(np.ravel(a)) for a in P + v]; o['say_' + m] = [int((p == y)[np.arange(100) % 20 > 0].sum()), *p.tolist()]
    o['some'] = [[[int((lesson(E, m, k, s)[2] == y)[np.arange(100) % 20 >= 10].sum()) for k in (1, 2)] for m in W] for s, t in enumerate((9000, 9001, 9002)) for E in [deal(t)[2]]]
    H = M.drill(X[100:], 600, at=(0, 50, 100, 200, 300, 400, 500, 600)); o['drill~'] = [[L(np.ravel(a)) for a in H[n]] for n in (100, 600)]; o['live'] = [M.grade(M.look(P, X[:100].reshape(-1, 15, 15))[0].reshape(100, 20, -1)) for P in H.values()]; o['rule'] = [[M.grade(F[r], k) for k in (1, 2, 3, 5, 10)] for r in R]
    r = M.rng(5); Z = np.concatenate([np.rot90(X[100 + i % 100][M.pick(r, 20, 4)], i // 100, (1, 2)) for i in M.pick(r, 400, 5)]); f = M.look(G, Z)[0].reshape(5, 4, -1); h = np.zeros((5, 4), int); h[:, 1:] = M.near(f[:, 0], f[:, 1:].reshape(15, -1)).argmin(1).reshape(5, 3) == five[:, None]; o['quiz'] = [L(Z.reshape(20, -1)), h.ravel().tolist()]
    x, y, A, f = M.waves(M.Dice(77), 1000, 5); o['walk'] = [[round(float(M.miss(Q[s], A, f).mean()), 3) for s in (0, 1, 2, 3, 5, 10, 20)] for p in (M0, M1) for Q in [M.walk(p, x, y, 20)]]; Y = ('own', 'copy', 'mix', 'tie')
    o['bor'] = [[[b[k] for k in Y] for n in (3, 5, 10) for b in [M.borrow(c, n)]] for c in M.CASE]; o['lams'] = [[M.borrow(c, 3, lam=l)['tie'] for l in (.03, .1, .3, 1, 3, 10, 30, 100)] for c in M.CASE]; o['kaps'] = [[M.borrow(c, 3, κ=k)['mix'] for k in (.003, .01, .03, .1, .3, 1)] for c in M.CASE]; o['line'] = []
    for c in M.CASE:
        (x, y), _ = M.birds(c); T = []
        for h, n, k, l in ((19, 3, .1, 3), (46, 3, .03, 10), (52, 5, 1, .1), (33, 10, .3, 30)): i = M.pick(M.rng(h), 68, 68)[:n]; e = np.setdiff1d(np.arange(68), i); T.append([list(map(int, i)), *[[*L(q[m]), M.off(q[m], x[e], y[e]) * M.CASE[c][4]] for q in [M.ways(c, i, k, l)] for m in Y]])
        o['line'].append(T)
    o['wave'] = []
    for s in (17, 25, 27): x, y, A, f = M.waves(M.Dice(s), 1, 5); o['wave'].append([float(A[0]), float(f[0]), L(x.ravel()), L(y.ravel()), *[[[float(M.miss(q, A, f)[0]) for q in Q], L(M.bend(Q[7], np.array([[[-3.], [0.], [2.5]]]))[2].ravel())] for p in (M0, M1) for Q in [M.walk(p, x, y, 20)]]])
    d = M.near(M.look(G, np.r_[D[::20], X[17, :1]])[0], M.look(G, X[17, 2:3])[0])[0]; e = np.exp(d.min() - d); o['pad'] = [L(d), L(e / e.sum())]; return o

def branch6():
    import branch6 as M
    np = M.np; L = lambda a: np.asarray(a, float).ravel().tolist(); A, B = M.load(); W = M.fresh(M.Dice(1)); ph = lambda i: M.shoot(6000, 1, i)[0][0]; P = (514, 156, 191, 350, 349, 230, 144, 87); C = range(4); x = ph(514); o = {}
    o['photo'] = [L(ph(i)) for i in P]; o['snowy'] = [[int(p[0][0]), *L(X)] for i in C for X, _, p in [M.shoot(6001, 1, i, True)]]; X = M.shoot(6000, 60)[0]; o['score'] = [[L(q) for q in r] for r in zip(*(M.look(N, X)[0] for N in (A, B, W)))]; o['last'] = L(M.look(A, x[None])[1]); o['slope'] = [L(M.slope(N, x[None], c)[0]) for N, c in ((A, 0), (A, 1), (A, 2), (A, 3), (W, 1))]
    o['cover'] = [L(d) + L(m) for c in (0, 1) for m, d in [M.cover(A, x, c)]]; o['lime'] = [L(w) + [float(f)] + L(y) + L(K) for c, n in ((1, 20), (1, 200), (0, 100)) for w, y, K, _, f in [M.lime(A, x, c, n)]]; o['cam'] = [L(m) + [float(z)] for i in P for N in (A, B) for c in C for m, z in [M.cam(N, ph(i), c)]]
    o['fool'] = [[float(v) for q in l for v in q] + L(y) for i in (185, 14, 68, 178, 121, 73) for l, y in [M.fool(A, ph(i), 0)]]; o['nudge'] = [L(M.nudge(A, ph(185), 0, e)) for e in (.02, .06, .1)]; o['like'] = [list(q) for r in M.likes(A) for q in r[:3]]; o['from'] = []; H = M.maps(A, x[None])
    for s in (8, 20, 24, 31, 39):
        l, f = (1, s - 8) if s < 24 else (2, s - 24); a, b = divmod(int(H[l][0, f].argmax()), 12); u = H[0].reshape(1, 8, 12, 2, 12, 2).max((3, 5)) if l == 1 else H[1]; w = A[2 * l][:, f].reshape(-1, 3, 3); q = np.pad(u[0], ((0, 0), (1, 1), (1, 1)))[:, a:a + 3, b:b + 3]; o['from'].append([a, b, float(H[l][0, f, a, b]), *L((q * w).sum((1, 2)))])
    I, J = M.halves(1); O = M.forest(I, 1); q = M.vote(O, M.V[J]); Z = M.fake(I, 1); Y = M.vote(O, Z); fl = lambda T: [float(v) for t in T for v in (t[0], t[1], t[2], t[3], *t[4])]; o['school'] = [L(I), L(J), [len(T) for T in O], L(q), L(Z), L(Y), int((q.argmax(1) != M.SP[J]).sum())]; o['tree'] = []
    for a, b in ((M.V[I], M.ONE[I]), (Z, Y)):
        for c in (1, 2, 3, 4): T = M.small(a, b, c); s = M.ask(T, M.V[J])[0].argmax(1); o['tree'].append([int((s != M.SP[J]).sum()), int((s == q.argmax(1)).sum()), *fl(T)])
    o['hops'] = [sum(M.hops(O, M.V[j])) for j in J[:60]]; o['share'] = []
    for i in (260, 274, 51): c = int(M.vote(O, M.V[[i]])[0].argmax()); v, R, m = M.share(O, I, M.V[i], c); o['share'].append([c, *[v[s] for s in range(16)], *L(R), *L(m)])
    h = M.points(A)[0]; o['hit'] = [h[k] for k in ('blind', 'cover', 'slope', 'lime', 'cam')]; o['ins'] = [*M.inside(A), M.inside(W)[0]]; o['same'] = [M.shaky(A, n) for n in (20, 50, 100, 200)]; o['spots'] = [r[0] for r in M.spots(A)]; o['eps'] = [list(r[:3]) for r in M.fooled(A)]
    r = np.array([np.array([M.lesson(s, c)[:3] for s in range(100)]).mean(0) / 242 for c in (1, 2, 3, 4)]).round(3); o['cuts'] = [r[:, 1].tolist(), r[:, 2].tolist(), r[:, 0].tolist()]; o['work'] = M.shares(); o['exam'] = [round(float(M.test(N, *a)[0][:, 0].mean()), 4) for N in (A, B) for a in ((6001, 2000, True), (6000, 2000, False))]; return o

print(json.dumps({'0': layer0, '1': layer1, '2': layer2, '3': layer3, '4': layer4, '5': layer5, '6': layer6, '7': layer7, '8': layer8, '9': layer9, '10': layer10, '11': layer11, '12': layer12, '13': layer13, '14': layer14, '15': layer15, '16': layer16, '17': layer17, '18': layer18, 'b1': branch1, 'b2': branch2, 'b3': branch3, 'b4': branch4, 'b5': branch5, 'b6': branch6}[sys.argv[1]]()))
