"""panel.js 抄来的代码，一段段真的跑，跑出来的数和注释里 → 后面写的比。"""
import json, os, re, sys, warnings
import numpy as np
warnings.simplefilter('ignore')
CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'penguins.csv').replace('\\', '/')
URL = 'https://wuliubao.github.io/coin-to-graph/data/penguins.csv'       # 检查时不用联网，换成本地这一份
NUM = r'[−-]?\d+(?:\.\d+)?(?:e[-−+]?\d+)?'
total = bad = 0; L = json.load(sys.stdin)
for q in L:
    out = {}
    def show(*a): out.setdefault(sys._getframe(1).f_lineno, []).extend(np.concatenate([np.ravel(np.asarray(v, float)) for v in a]).tolist())
    try: exec(compile(q['c'].replace(URL, CSV), q['n'], 'exec'), {'print': show})
    except Exception as e: bad += 1; print('✗ 跑不了', q['n'], type(e).__name__, e); continue
    for k, line in enumerate(q['c'].split('\n'), 1):
        m = re.search(r'#.*?(→|大约)(.*)$', line)
        if 'print(' not in line or not m: continue
        want = re.findall(NUM, m.group(2).split('：')[0]); got = out.get(k, []); ok = len(want) == len(got); total += 1
        for s, g in zip(want, got):
            v = float(s.replace('−', '-'))
            ok &= abs(v - g) <= (.01 if m.group(1) == '大约' else .06 * abs(v) if 'e' in s else .5000001 * 10 ** -len(s.partition('.')[2]) + 1e-9)
        if not ok: bad += 1; print('✗', q['n'], '|', line.strip(), '| 跑出来', got)
print(f'{len(L)} 段代码，{total} 个输出，' + (f'{bad} 处不对' if bad else '全都对上')); sys.exit(bool(bad))
