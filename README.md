# 从一枚硬币到概率图

一套用 three.js 做的机器学习基础交互课，做给没学过的人看。主角只有两个：一枚硬币，和 342 只真的企鹅。每一层只回答一个问题，只多一两个零件；画面能转、能拖、能调，公式和代码跟着一起变。

在线看：https://wuliubao.github.io/coin-to-graph/

整门课都从下面两行代码出发，每一层换掉其中一两个零件：

```python
w = solve(Φ.T @ K @ Φ + λ * I, Φ.T @ K @ y)    # 画线
b = 先验 * 似然;  b = b / b.sum()               # 改主意
```

## 目录

| 层 | 页面 | 这一层加了什么 | 两门课里对应的讲 |
| --- | --- | --- | --- |
| 第0层 | [一枚硬币](https://wuliubao.github.io/coin-to-graph/layer0-coin.html) | 抛 10 次出 7 次正面，它偏不偏，有几分把握？41 种偏法各立一根石柱：先验乘似然，除以总和，就是后验；抛一次改一次，上一次的后验是下一次的先验。先验那一排可以自己画。最后看 95% 的把握是什么意思，抛多少次才放心 | 基础课 [02 概率论](https://time.geekbang.org/column/article/1341)、[03 数理统计](https://time.geekbang.org/column/article/1498)<br>40 讲 [01 频率视角下的机器学习](https://time.geekbang.org/column/article/8530)、[02 贝叶斯视角下的机器学习](https://time.geekbang.org/column/article/8652)、[04 计算学习理论](https://time.geekbang.org/column/article/8837) |
| 第1层 | [一条直线](https://wuliubao.github.io/coin-to-graph/layer1-line.html) | 342 只企鹅从三座岛走到石板图上，横着是鳍长，往里是体重。先自己拖一条线，再一次解出来；换两个角度各看一遍：三维空间里的影子、站得最高的山脊；最后每次只抓 20 只重来 100 次，看这条线能信几分 | 基础课 [01 线性代数](https://time.geekbang.org/column/article/1340)、[03 数理统计](https://time.geekbang.org/column/article/1498)、[08 线性回归](https://time.geekbang.org/column/article/1865)<br>40 讲 [11 基础线性回归：一元与多元](https://time.geekbang.org/column/article/9789) |

后面还有 16 层、一个汇总层和 10 条支线，一路走到概率图和高斯过程。完整路线和每层的设计在 [docs/plan.md](docs/plan.md)。

两门课的目录也都标上了对应哪一层，可以来回查：[首页的对照](https://wuliubao.github.io/coin-to-graph/#courses)，或者 [docs/plan.md 最后一节](docs/plan.md#和两门课对照)。

内容范围参照王天一的《人工智能基础课》和《机器学习 40 讲》，讲法、画面、例子和代码是重新写的。同一套风格的另外两门课：[从 y = kx + b 到 Transformer](https://github.com/wuliubao/kxb-to-transformer)、[从多臂老虎机到 RLHF](https://github.com/wuliubao/bandit-to-rlhf)。

## 风格和组件库

环境借纪念碑谷的造型（悬浮石岛、台阶、石柱），计算用深色科幻风的方块墙、发光连线和飞行粒子。冰蓝是正、琥珀橙是负；三个品种的企鹅是冰蓝、紫、琥珀橙；薄荷绿是当前这一个。一只企鹅就是一行真数据，嘴、鳍、胖瘦按量到的尺寸画。

- `nnviz/`：nnviz v1.1.0，和 [wuliubao/skills](https://github.com/wuliubao/skills) 里的同一版
- `mvworld/`：mvworld v2.0.0，同上
- `pgviz/`：pgviz v0.1.0，这套课新做的零件：企鹅、石板坐标台、信念柱、硬币、山脊、量杯、两行代码条、小图表。`pgviz/route.js` 是整条路线，`pgviz/courses.js` 是两门课的目录和对应的层，每页和首页共用

## 本地运行

不需要构建。双击 HTML 文件就能看，也可以在仓库目录里起一个静态服务器：

```bash
python3 -m http.server 8000
```

然后打开 http://localhost:8000 。页面会从 CDN 加载 three.js r128、KaTeX 0.16.9 和 Google 字体，需要联网。

## 参考实现

`ref/` 里是每一层的 Python 参考实现（需要 NumPy）。随机数和页面里的 `NV.rng` 一模一样（mulberry32），抽到的硬币和企鹅是同一批，页面的 JS 逐行照着写。第0层比了 5,588 个数，最大相对差 4 × 10⁻¹⁶；第1层比了 1,643 个数，最大相对差 2 × 10⁻¹³。页面上的代码面板复制出去也能跑，跑出来就是页面上的数。

```bash
cd ref
python layer0.py   # 第0层：三种先验的后验，一次一次来和一起算，95% 的把握，Hoeffding 上限，三个小实验
python layer1.py   # 第1层：最小二乘、绝对值、最大似然，每次抓 10 到 100 只重来 1000 次，三个小实验
```

检查页面用的脚本（逐步截图、和 `ref/` 对数、把代码面板拿去真跑）在 [tools/](tools/README.md)。

## 数据

[帕尔默企鹅](https://allisonhorst.github.io/palmerpenguins/)，CC0。出处和引用见 [data/README.md](data/README.md)。
