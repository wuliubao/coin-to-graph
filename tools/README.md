# 检查用的脚本

页面本身不需要这些。改了页面以后，用它们看画面、对数。

先装一次：

```bash
npm i -g playwright && npx playwright install chromium   # 没有显卡也行，用软件渲染
cd tools
npm pack three@0.128.0 katex@0.16.9
mkdir -p vendor/three vendor/katex
tar xf three-0.128.0.tgz -C vendor/three && tar xf katex-0.16.9.tgz -C vendor/katex
cd ..
```

在仓库目录里运行（Python 部分需要 NumPy）：

```bash
node tools/shoot.js layer1-line.html out             # 每一步、每个小实验截一张图；手机尺寸在后面加 390 844 2
node tools/parity.js                                 # 页面里的 JS 和 ref/ 逐个数比
node tools/panel.js                                  # 把每个场景的代码面板抄出来真的跑，和注释里的数比
node tools/panel.js 3                                # 后面加数字，只查那一层；parity.js 也一样
```
