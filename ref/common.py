"""几层都用的小工具。随机数和 nnviz.js 的 NV.rng、NV.gauss 一模一样（mulberry32 加 Box-Muller），
所以页面上抽到的硬币、企鹅，和这里抽到的是同一批。"""
import csv, math, os

M = 0xffffffff
def imul(a, b): return (a * b) & M

def rng(seed):                      # NV.rng：给一个种子，返回一个每次吐出 0 到 1 之间小数的函数
    s = [int(seed) & M]
    def f():
        s[0] = (s[0] + 0x6D2B79F5) & M
        t = s[0]
        t = imul(t ^ (t >> 15), 1 | t)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & M) ^ t
        return ((t ^ (t >> 14)) & M) / 4294967296
    return f

def gauss(r):                       # NV.gauss：标准正态
    u = 0
    while not u: u = r()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * r())

def pick(r, n, k):                  # PG.pick：n 个里不放回地抽 k 个
    a = list(range(n))
    for i in range(k):
        j = i + int(r() * (n - i))
        a[i], a[j] = a[j], a[i]
    return a[:k]

DIM = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
NAME = ['嘴长', '嘴厚', '鳍长', '体重']
SPECIES = ['Adelie', 'Chinstrap', 'Gentoo']

def penguins():                     # 四个尺寸都量到的 342 只，顺序和 data/penguins.js 去掉没量到的以后一样
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'penguins.csv')
    rows = [r for r in csv.DictReader(open(f, encoding='utf-8')) if r['body_mass_g'] != 'NA']
    return [dict(sp=SPECIES.index(r['species']), v=[float(r[k]) for k in DIM]) for r in rows]
