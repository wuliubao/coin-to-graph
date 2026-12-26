# 数据

`penguins.csv` 是帕尔默企鹅数据（344 只，8 列），原样来自 [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/)，CC0（公有领域）。
`penguins.js` 是同一份数据，去掉年份、换成数组，给页面直接用 `<script>` 加载（双击打开 HTML 也能读）。

- 数据集：Horst AM, Hill AP, Gorman KB (2020). palmerpenguins: Palmer Archipelago (Antarctica) penguin data. doi:10.5281/zenodo.3960218
- 原始研究：Gorman KB, Williams TD, Fraser WR (2014). Ecological sexual dimorphism and environmental variability within a community of Antarctic penguins (genus *Pygoscelis*). PLoS ONE 9(3): e90081. doi:10.1371/journal.pone.0090081

`digits.txt` 是手写数字，1,797 张，一行一张：第一个字是写的几，后面 64 个字是 8 × 8 格从左到右、从上到下每格多黑，0 到 g 是十七进制的 0 到 16。
`digits.js` 是同一份，给页面用 `<script>` 加载。第11层用。

- 数据集：Alpaydin E, Kaynak C (1998). Optical Recognition of Handwritten Digits. UCI Machine Learning Repository. doi:10.24432/C50P49 ，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- 这里是其中的测试集，和 scikit-learn 的 `load_digits` 一样，只换了写法，数没有改

`strokes.txt` 是支线2练好的 3,198 个数，一行一个：图章网络 874 个（24 枚 5 × 5 的图章、24 个常数、24 × 10 的合成表、10 个常数），直接画线 1,450 个（144 × 10，再加 10 个常数），打乱格子以后重新练的图章网络 874 个。
`strokes.js` 是同一份，给页面用。都是拿上面的手写数字练出来的，怎么练的在 `ref/branch2.py`。

`forger.txt` 是支线3练好的 37,896 个数，一行一个，依次是：直着压的平均图和两个方向；普通的自编码器（留 2 个数）、变分的（留 2 个）、普通的（留 10 个）、变分的（留 10 个，只要放大的一半）；擦噪点的网络；两排灯；绳子太紧时画的那张糊图。
`forger.js` 是同一份，给页面用。都是拿上面的手写数字练出来的，怎么练、怎么切在 `ref/branch3.py` 的 `save` 和 `load`。

`memory.txt` 是支线4练好的 8,369 个数，一行一个，依次是：猜庄家的五个数；两头各读一遍的两张；记头一枚的普通网络和 LSTM（隔 40 下）；守夜的 LSTM 和普通网络；念法写成数字的读、写两张；照着抄数字的读、写两张。
`memory.js` 是同一份，给页面用。硬币、动静、数字都是现造的，怎么练、怎么切在 `ref/branch4.py` 的 `save` 和 `load`。

`letters.txt` 是手写的字，200 个，每个 20 个人写，缩成 15 × 15 的黑白格子，涂了的是 1，一格一位，压成 base64：前 100 个是考的，后 100 个是平时练的。
`letters.js` 是同一份，给页面用。支线5用。

- 数据集：Lake BM, Salakhutdinov R, Tenenbaum JB (2015). Human-level concept learning through probabilistic program induction. Science 350(6266): 1332–1338. 原图在 [brendenlake/omniglot](https://github.com/brendenlake/omniglot)，MIT 许可，全文在 `omniglot-LICENSE.txt`
- 考的字从 evaluation 那 20 套字母里各抽 5 个，练的从 background 里抽（不要盲文）；每 7 × 7 个点里涂了三成以上，这一格就算涂了

`few.txt` 是支线5练好的 10,562 个数，一行一个，依次是：拿 964 个别的字分类练的三层图章、天天小考练的三层图章（各 4,800 个）；混在一起练的开头、专门练的开头（各 481 个，猜起伏的曲线用）。
`few.js` 是同一份，给页面用。怎么练、怎么切在 `ref/branch5.py` 的 `save` 和 `load`。

`glass.txt` 是支线6练好的 7,560 个数，一行一个：正常练的认照片网络 3,780 个，企鹅只在雪地上出现过的那张 3,780 个。照片是页面自己画的，没有用别处的图。
`glass.js` 是同一份，给页面用。照片怎么摆、网络怎么练、数怎么切，在 `ref/branch6.py` 的 `plan`、`train`、`save` 和 `load`。
