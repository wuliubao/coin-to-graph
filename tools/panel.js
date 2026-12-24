// 把每个场景的代码面板抄出来，交给 Python 真的跑一遍，跑出来的数要和绿色注释里写的一样。node tools/panel.js [第几层]
const {open}=require('./lib.js'),path=require('path'),{spawnSync}=require('child_process');
const PAGES={
  0:['layer0-coin.html',async({p,step,g,w,slide,drag,see})=>{
    const more=async k=>{for(let i=0;i<k;i++)await p.click('.ctrl [data-t="100"]')};
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    await step(1);await p.click('#bReset');await g('第1步 还没抛');await p.click('.ctrl [data-t="1"]');await g('第1步 抛 1 次');for(const k of ['fair','cheat']){await step(4);await p.click(`#own [data-p=${k}]`);await g('第4步 '+k)}
    await step(3);await see();
    const at=(i,f)=>p.evaluate(([i,f])=>{const v=new THREE.Vector3(ML0.TX(i/40),ML0.rowY.YP+f*ML0.rowY.HH,.17).project(ML0.S.camera),r=document.querySelector('#stage').getBoundingClientRect();return [r.left+(v.x+1)/2*r.width,r.top+(1-v.y)/2*r.height]},[i,f]);
    await drag(await at(6,.8),await at(20,.3));await drag(await at(34,.3),await at(40,.02));await g('第3步 自己画先验');
    await step(6);await p.click('#own [data-do=toss100]');await g('第6步 再抛 100');await step(4);await more(2);await g('第4步 210 次');await more(28);await g('第4步 3,010 次');await p.click('#bCoin');await p.click('.ctrl [data-t="10"]');await g('第4步 换一枚');await step(7);await slide('#sE',.1);await g('第7步 0.1');
    for(const k of ['bet','med','stub']){await p.click(`[data-try=${k}]`);await g('实验 '+k)}await p.click('#own [data-n="500"]');await g('实验 stub 500 次');await p.click('[data-try=med]');for(let i=1;i<3;i++){await p.click('#own [data-do=med]');await g(`实验 med 查 ${i} 次`)}}],
  1:['layer1-line.html',async({p,step,g,w,slide,drag,see,peng})=>{
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    await step(2);await slide('#sB',35);await g('第2步 斜率 35');await p.click('#own [data-do=solve]');await g('第2步 找最浅');
    await see();const [x,y]=await peng(await p.evaluate(()=>ML1.pick20(28)[3]));await drag([x,y+6],[x-25,y+55]);await g('第2步 拖一只企鹅');
    await step(3);await p.click('[data-l=abs]');await g('第3步 绝对值');await p.click('#bAgain');await g('第3步 绝对值，换 20 只');await step(4);await p.click('#own [data-do=solve]');await g('第4步 找影子');await step(5);await slide('#sB',40);await g('第5步 斜率 40');
    for(const [a,c] of [[0,3],[3,1],[1,2]]){await step(3);await p.click(`[data-x="${a}"]`);await p.click(`[data-y="${c}"]`);await g(`第3步 换轴 ${a}-${c}`)}
    await step(6);await p.click('#own [data-fan="100"]');await g('第6步 100 只');for(const k of ['odd','cov','swap']){await p.click(`[data-try=${k}]`);await g('实验 '+k)}await p.click('[data-try=odd]');await p.click('#own [data-do=abs]');await g('实验 odd 绝对值')}],
  2:['layer2-curve.html',async({p,step,g,w,slide,drag,see,peng})=>{
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    for(const k of [0,3,6,8]){await step(4);await slide('#sK',k);await g(`第4步 ${k} 次`)}
    for(const n of [20,40,100]){await step(4);await p.click(`.ctrl [data-n="${n}"]`);await g(`第4步 ${n} 只`)}
    await step(4);await p.click('#bAgain');await g('第4步 换一批');await step(6);await p.click('#bAgain');await g('第6步 换一批');await step(1);await p.click('.ctrl [data-peek="1"]');await g('第1步 叫出来');
    for(const k of [4,9]){await step(5);await p.click(`#own [data-k="${k}"]`);await g(`第5步 ${k} 次`)}
    for(const k of [1,2,4,6]){await step(4);await p.click('.ctrl [data-kind=hinge]');await slide('#sK',k);await g(`第4步 折线 ${k}`)}
    await step(2);await see();const [x,y]=await peng(await p.evaluate(()=>ML2.idx[2]));await drag([x,y+6],[x-30,y+40]);await g('第2步 拖一只企鹅');await slide('#sK',5);await g('第2步 拖完改 5 次');
    for(const k of ['many','exam','knot']){await p.click(`[data-try=${k}]`);await g('实验 '+k)}await p.click('#own [data-kind=poly]');await g('实验 knot 一整条')}],
  3:['layer3-ridge.html',async({p,step,g,w,slide})=>{
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    for(const l of ['0','0.0001','0.1','100']){await step(2);await p.click(`#own [data-lam="${l}"]`);await g('第2步 λ '+l)}await slide('#sL',-1.3);await g('第2步 λ 0.05');for(const n of [20,40]){await p.click(`.ctrl [data-n="${n}"]`);await g(`第2步 ${n} 只`)}
    for(const l of ['0.3','30']){await step(3);await p.click(`#own [data-lam="${l}"]`);await g('第3步 λ '+l)}await p.click('#bAgain');await g('第3步 换一批');for(const l of ['200','500','6000']){await step(4);await p.click(`#own [data-lam="${l}"]`);await g('第4步 λ '+l)}
    await step(5);await p.click('#own [data-kind=diamond]');await g('第5步 尖顶');await slide('#sL',3.5);await g('第5步 尖顶 λ 3200');await step(6);await slide('#sL',-1);await g('第6步 λ 0.1');await step(7);await p.click('#bAgain');await g('第7步 换一批');await p.click('.ctrl [data-n="20"]');await g('第7步 20 只');
    for(const k of ['twin','junk','med']){await p.click(`[data-try=${k}]`);await g('实验 '+k)}await p.click('[data-try=twin]');await p.click('#own [data-kind=diamond]');await g('实验 twin 菱形')}],
  4:['layer4-logistic.html',async({p,step,g,w,slide,drag,see})=>{
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    for(const u of ['bd','both']){await step(1);await p.click(`#own [data-use=${u}]`);await g('第1步 '+u)}await step(2);await p.click('.ctrl [data-lam="1"]');await g('第2步 λ 1');await p.click('.ctrl [data-use=bm]');await g('第2步 λ 1 只看体重');
    await step(4);await slide('#sG',4);await g('第4步 陡 4');await see();const [x,y]=await p.evaluate(()=>{const v=ML4.E.hd[1].position.clone().project(ML4.S.camera),r=document.querySelector('#stage').getBoundingClientRect();return [r.left+(v.x+1)/2*r.width,r.top+(1-v.y)/2*r.height]});await drag([x,y],[x-70,y+20]);await g('第4步 拖绿球');await p.click('#own [data-do=solve]');await g('第4步 找最浅');
    await step(5);for(let i=0;i<3;i++){await p.click('#own [data-do=one]');await g(`第5步 只解一遍 ${i+1}`)}
    for(const k of ['sep','bend','line']){await p.click(`[data-try=${k}]`);await g('实验 '+k)}await p.click('#own [data-do=big]');await g('实验 line 没有大个子');await p.click('[data-try=bend]');await p.click('#own [data-bend="1"]');await g('实验 bend 弯的');await p.click('[data-try=sep]');for(const l of ['0.1','1','10']){await p.click(`#own [data-lam="${l}"]`);await g('实验 sep λ '+l)}}],
  5:['layer5-bayes.html',async({p,step,g,w,slide,drag,see})=>{
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    const at=()=>p.evaluate(()=>{const v=ML5.E.new.top(0).project(ML5.S.camera),r=document.querySelector('#stage').getBoundingClientRect();return [r.left+(v.x+1)/2*r.width,r.top+(1-v.y)/2*r.height]});
    await step(2);await see();const [x,y]=await at();await drag([x,y+8],[x+70,y+50]);await g('第2步 拖新来的');await step(3);await slide('#sX',47);await slide('#sY',17);await g('第3步 47、17');await p.click('.ctrl [data-kind=lda]');await g('第3步 都一样');await p.click('.ctrl [data-kind=nb]');await g('第3步 正着摆');
    await step(4);await p.click('#own [data-kind=lda]');await g('第4步 都一样');await step(5);await p.click('#own [data-kind=qda]');await g('第5步 各不相同');for(const j of ['no','0','1']){await step(6);await p.click(`#own [data-isl="${j}"]`);await g('第6步 岛 '+j)}
    await step(7);await p.click('.ctrl [data-kind=nb]');await g('第7步 正着摆');await p.click('#own [data-do=gen]');await g('第7步 造 45 只');for(const k of ['veto','miss','few']){await p.click(`[data-try=${k}]`);await g('实验 '+k)}
    for(const q of ['1','10']){await p.click('[data-try=veto]');await p.click(`#own [data-plus="${q}"]`);await g('实验 veto 加 '+q)}for(const q of ['2','1']){await p.click('[data-try=miss]');await p.click(`#own [data-know="${q}"]`);await g('实验 miss '+q)}await p.click('.ctrl [data-kind=lda]');await g('实验 miss 都一样')}],
  6:['layer6-roc.html',async({p,step,g,w,slide,drag,see})=>{
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    const scr=f=>p.evaluate(f=>{const v=f==='gate'?new THREE.Vector3(ML6.E.gt.position.x,ML6.E.hh*.6,2.6):(()=>{const b=ML6.E.dot.mesh,m=new THREE.Matrix4();b.getMatrixAt(0,m);return new THREE.Vector3().setFromMatrixPosition(m).add(b.position)})(),r=document.querySelector('#stage').getBoundingClientRect();v.project(ML6.S.camera);return [r.left+(v.x+1)/2*r.width,r.top+(1-v.y)/2*r.height]},f);
    await step(4);await see();let [x,y]=await scr('gate');await drag([x,y],[x-60,y+4]);await g('第4步 拖石门');[x,y]=await scr('dot');await drag([x,y],[x+50,y-4]);await g('第4步 拖亮点');
    for(const t of ['0.5','0.7']){await step(3);await p.click(`#own [data-t="${t}"]`);await g('第3步 门 '+t)}for(const k of [0,57,166,333]){await step(2);await slide('#sT',k);await g('第2步 左边 '+k)}
    for(const u of ['bm','bd','rand']){await step(5);await p.click(`#own [data-use=${u}]`);await g('第5步 '+u);await step(4);await p.click(`.ctrl [data-use=${u}]`);await g('第4步 '+u)}await step(7);await p.click('.ctrl [data-use=bm]');await g('第7步 只看体重');
    for(const r of ['1','100']){await step(6);await p.click(`#own [data-r="${r}"]`);await g('第6步 比例 '+r)}await slide('#sR',.7);await g('第6步 比例 5');for(const c of ['0.1','10']){await step(7);await p.click(`#own [data-c="${c}"]`);await g('第7步 漏一个顶 '+c);await p.click('#own [data-do=calc]');await g('第7步 直接算 '+c)}await slide('#sC',.34);await g('第7步 漏一个顶 2.2');
    for(const k of ['sick','greedy','cross']){await p.click(`[data-try=${k}]`);await g('实验 '+k)}await p.click('[data-try=sick]');await p.click('#own [data-test="1"]');await g('实验 sick 真的查');for(const k of ['0','151']){await p.click('[data-try=greedy]');await p.click(`#own [data-k="${k}"]`);await g('实验 greedy '+k)}for(const f of ['0.1','0.4']){await p.click('[data-try=cross]');await p.click(`#own [data-f="${f}"]`);await g('实验 cross '+f)}}],
  7:['layer7-svm.html',async({p,step,g,w,slide,drag,see,peng})=>{
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    const at=(k,i=0)=>p.evaluate(([k,i])=>{const v=ML7.E[k].top(i).project(ML7.S.camera),r=document.querySelector('#stage').getBoundingClientRect();return [r.left+(v.x+1)/2*r.width,r.top+(1-v.y)/2*r.height]},[k,i]),sv=()=>p.evaluate(()=>ML7.R.sv.map(k=>ML7.Q.i[k]));
    await step(2);await p.click('#own [data-ang="45"]');await g('第2步 45 度');await p.click('#own [data-do=best]');await g('第2步 最宽');await slide('#sA',57);await g('第2步 57 度，修不了');await p.click('.ctrl [data-pair=cg]');await g('第2步 帽带和金图');await slide('#sA',25);await g('第2步 帽带和金图 25 度');
    await step(3);await see();let [x,y]=await peng((await sv())[0]);await drag([x,y+6],[x-14,y-16]);await g('第3步 拖阿德利');[x,y]=await peng((await sv())[1]);await drag([x,y+6],[x+12,y+22]);await g('第3步 再拖一只');await p.click('#own [data-only=all]');await p.click('#own [data-only=walk]');await g('第3步 随便走走');await p.click('#own [data-only=three]');await g('第3步 只留撑路的');await step(3);await p.click('.ctrl [data-pair=cg]');await g('第3步 帽带和金图');
    for(const c of ['0.01','100']){await step(4);await p.click(`#own [data-c="${c}"]`);await g('第4步 C '+c)}for(const v of [-1.3,.7,3]){await slide('#sC',v);await g('第4步 C 10^'+v)}for(const q of ['ag','cg']){await step(4);await p.click(`.ctrl [data-pair=${q}]`);await g('第4步 '+q)}
    for(const m of ['-1','3']){await step(5);await p.click(`#own [data-m="${m}"]`);await g('第5步 '+m)}await slide('#sM',4.2);await g('第5步 4.2');await step(6);await see();[x,y]=await at('nw');await drag([x,y+8],[x+150,y+60]);await g('第6步 拖新来的');for(const n of ['5','20']){await step(7);await p.click(`#own [data-few="${n}"]`);await g(`第7步 ${n} 只`)}
    await p.click('[data-try=stray]');await g('实验 stray');await see();[x,y]=await at('st');await drag([x,y+8],[x+10,y+24]);await g('实验 stray 拖近一点');await p.click('#own [data-c="1"]');await g('实验 stray 罚 1 份');for(const q of ['','far','odd']){await p.click('[data-try=guest]');await p.click(`#own [data-who="${q}"]`);await g('实验 guest '+q)}
    await p.click('[data-try=four]');await g('实验 four');for(const m of ['2','3']){await p.click(`#own [data-min="${m}"]`);await g(`实验 four 至少 ${m} 格`)}await see();[x,y]=await at('p4',1);await drag([x,y+8],[x-120,y+70]);await g('实验 four 拖一只');await p.click('#own [data-n="3"]');await p.click('#own [data-min="0"]');await g('实验 four 3 只')}],
  8:['layer8-near.html',async({p,step,g,w,slide,drag,see})=>{
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    const at=()=>p.evaluate(()=>{const v=ML8.E.nw.top(0).project(ML8.S.camera),r=document.querySelector('#stage').getBoundingClientRect();return [r.left+(v.x+1)/2*r.width,r.top+(1-v.y)/2*r.height]});
    for(const q of ['38.5,3600','44,3800']){await step(1);await p.click(`#own [data-at="${q}"]`);await g('第1步 站在 '+q)}await see();let [x,y]=await at();await drag([x,y+8],[x+90,y+50]);await g('第1步 拖新来的');await slide('#sX',46.5);await slide('#sY',4500);await g('第1步 46.5、4500');
    for(const k of ['1','15','51','151']){await step(2);await p.click(`#own [data-k="${k}"]`);await g(`第2步 问 ${k} 只`)}await slide('#sK',.6);await g('第2步 拖滑块');await step(3);await p.click('#own [data-unit="1"]');await g('第3步 统一单位');await p.click('#own [data-unit="0"]');await slide('#sK',.5);await g('第3步 原来的单位，多问几只');
    for(const h of ['1','10','100']){await step(4);await p.click(`#own [data-h="${h}"]`);await g(`第4步 窗口 ${h} 毫米`)}await step(4);await see();[x,y]=await at();await drag([x,y+6],[x+160,y+20]);await g('第4步 拖新来的');await slide('#sX',181);await slide('#sH',.62);await g('第4步 181 毫米，拖窗口');
    for(const k of ['dot','nine']){await step(5);await p.click(`#own [data-kind=${k}]`);await g('第5步 '+k)}await p.click('#own [data-kind=bell]');await slide('#sH',.7);await g('第5步 钟宽一点');
    await step(6);await p.click('#own [data-bent="0"]');await g('第6步 直路');await p.click('#own [data-bent="1"]');await p.click('#own [data-up="1"]');await slide('#sH',.4);await g('第6步 立起来，钟窄一点');for(const m of ['4','6','8']){await step(7);await p.click(`#own [data-m="${m}"]`);await g('第7步 第 '+m+' 档')}
    for(const k of ['narrow','xor','cube']){await p.click(`[data-try=${k}]`);await g('实验 '+k)}for(const h of ['0.3','1','5']){await p.click('[data-try=narrow]');await p.click(`#own [data-w="${h}"]`);await g('实验 narrow '+h)}await p.click('[data-try=xor]');await p.click('#own [data-lift="1"]');await g('实验 xor 抬起来');for(const q of ['0.01','0.5']){await p.click('[data-try=cube]');await p.click(`#own [data-p="${q}"]`);await g('实验 cube '+q)}}],
  9:['layer9-tree.html',async({p,step,g,w,slide,drag,see})=>{
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    const at=(a,b)=>p.evaluate(([a,b])=>{const {E,S,G,R}=ML9,i=E.pc.a.find(q=>{const x=E.T.X(a),z=E.T.Z(b);return x>=q.x0&&x<=q.x1&&z>=q.z0&&z<=q.z1}),v=new THREE.Vector3(E.T.X(a),i?i.h:0,E.T.Z(b)).project(S.camera),r=document.querySelector('#stage').getBoundingClientRect();return [r.left+(v.x+1)/2*r.width,r.top+(1-v.y)/2*r.height]},[a,b]);
    for(const k of ['0','1','2']){await step(1);await p.click(`#own [data-isl="${k}"]`);await g('第1步 岛 '+k)}await step(2);await see();await drag(await at(200,38),await at(192,36));await g('第2步 拖刀');await p.click('#own [data-dim="0"]');await g('第2步 切嘴长');await slide('#sT',46.05);await g('第2步 嘴长 46.05');await p.click('#own [data-do=best]');await g('第2步 挪到最省');
    for(const k of [0,1,3,12,26]){await step(3);await slide('#sK',k);await g(`第3步 切 ${k} 刀`)}await step(3);await p.click('#own [data-do=undo]');await p.click('#own [data-do=cut]');await p.click('#own [data-do=cut]');await g('第3步 再切一刀');
    await p.click('#own [data-do=hand]');await see();await drag(await at(198,38),await at(203.2,38));await g('第3步 自己切 1 刀');await p.click('#own [data-dir="0"]');await drag(await at(185,48),await at(185,44));await drag(await at(220,40),await at(220,46.3));await g('第3步 自己切 3 刀');for(const [a,b] of [[190,40],[190,50],[225,52]])await drag(await at(a,b),await at(a,b+1.2));await g('第3步 自己切 6 刀');await p.click('#own [data-do=undo]');await g('第3步 自己切，退一刀');
    for(const k of ['w0','w1','w2','bad','bad']){await step(4);await p.click(`#own [data-do=${k}]`);await g('第4步 '+k)}for(const k of ['2','5','10']){await step(5);await p.click(`#own [data-fee="${k}"]`);await g('第5步 第 '+k+' 档')}await slide('#sA',9);await g('第5步 收 15 比特');await slide('#sK',12);await g('第5步 切 12 刀');
    for(const k of ['1','20','60']){await step(6);await p.click(`#own [data-k="${k}"]`);await g(`第6步 切 ${k} 刀`)}await step(7);await p.click('#own [data-do=next]');await g('第7步 换一批');await p.click('#own [data-pile="1"]');await g('第7步 叠起来');
    for(const k of ['slant','cross','id']){await p.click(`[data-try=${k}]`);await g('实验 '+k)}await p.click('[data-try=slant]');await p.click('#own [data-rot="1"]');await g('实验 slant 转 45 度');await p.click('[data-try=cross]');await p.click('#own [data-auto="0"]');await g('实验 cross 切正中间');for(const k of ['fl','isl']){await p.click('[data-try=id]');await p.click(`#own [data-by=${k}]`);await g('实验 id '+k)}}],
  10:['layer10-forest.html',async({p,step,g,w,slide,drag,see})=>{
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    await step(1);await p.click('#own [data-do=next]');await g('第1步 再发一份');await slide('#sB',58);await g('第1步 第 58 份');
    const nw=()=>p.evaluate(()=>{const v=ML10.E.nw.top(0).project(ML10.S.camera),r=document.querySelector('#stage').getBoundingClientRect();return [r.left+(v.x+1)/2*r.width,r.top+(1-v.y)/2*r.height]});
    await step(2);await see();const [x,y]=await nw();await drag([x,y+8],[x-90,y+50]);await g('第2步 拖新来的');await slide('#sN',3);await g('第2步 7 棵');await slide('#sX',212);await slide('#sY',48.5);await slide('#sN',7);await g('第2步 31 棵，换个地方');
    await step(3);await slide('#sN',1);await g('第3步 3 棵');for(let i=0;i<3;i++){await p.click('#own [data-do=one]');await g('第3步 换一只 '+(i+1))}await slide('#sN',10);await g('第3步 换一只，100 棵');for(const m of ['0','2']){await step(4);await p.click(`#own [data-mode="${m}"]`);await g('第4步 第 '+m+' 种');await slide('#sN',5);await g('第4步 第 '+m+' 种，15 棵')}
    for(const v of [0,1,5,13]){await step(5);await slide('#sR',v);await g('第5步 第 '+v+' 档')}await step(5);await p.click('#own [data-do=more]');await g('第5步 再种一棵');for(const v of [0,1,2,7,50]){await step(6);await slide('#sR',v);await g(`第6步 ${v} 棵`)}await step(6);await p.click('#own [data-do=lessA]');await g('第6步 少种一棵');await step(7);await p.click('#own [data-row="1"]');await g('第7步 只切一刀');
    for(const k of ['jury','line','over']){await p.click(`[data-try=${k}]`);await g('实验 '+k)}for(const [a,c] of [['0.4','0'],['0.51','0.2'],['0.8','0.5']]){await p.click('[data-try=jury]');await p.click(`#own [data-p="${a}"]`);await p.click(`#own [data-c="${c}"]`);await g(`实验 jury ${a} ${c}`)}await p.click('[data-try=line]');await p.click('#own [data-kind=tree]');await g('实验 line 树');
    for(const s of ['0.1','1']){await p.click('[data-try=over]');await p.click(`#own [data-step="${s}"]`);await slide('#sR',12);await g('实验 over 步子 '+s)}}],
  11:['layer11-shadow.html',async({p,step,g,w,slide,drag,see})=>{
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    const at=f=>p.evaluate(f=>{const M=ML11,E=M.E,v=f==='line'?new THREE.Vector3().setFromMatrixPosition((m=>(E.hd.mesh.getMatrixAt(0,m),m))(new THREE.Matrix4())):f==='tip'?E.al.p.clone().setY(.5):E.ball.position.clone();v.project(M.S.camera);const r=document.querySelector('#stage').getBoundingClientRect();return [r.left+(v.x+1)/2*r.width,r.top+(1-v.y)/2*r.height]},f);
    for(const a of [0,20,135]){await step(1);await slide('#sA',a);await g(`第1步 ${a} 度`)}await step(1);await see();let [x,y]=await at('line');await drag([x,y],[x+20,y+90]);await g('第1步 拖绿线');await p.click('#own [data-on="1"]');await g('第1步 走到线上');
    await step(2);await p.click('#own [data-do=skew]');await g('第2步 重新摆歪');await p.click('#own [data-do=pull]');await g('第2步 拉一次');await slide('#sA',70);await g('第2步 从 70 度开始');await see();[x,y]=await at('tip');await drag([x,y],[x+110,y+60]);await g('第2步 拖箭头');for(let i=0;i<4;i++)await p.click('#own [data-do=pull]');await g('第2步 再拉 4 次');
    for(const k of ['thin','clear','wide']){await step(3);await p.click(`#own [data-do=${k}]`);await g('第3步 '+k)}await see();[x,y]=await at('ball');for(const [a,b] of [[60,40],[-90,70],[30,-120]]){await drag([x,y],[x+a,y+b]);await g(`第3步 拖企鹅团 ${a} ${b}`)}await slide('#sP',20);await slide('#sQ',-60);await g('第3步 滑块');
    for(const k of ['13','1','123','1234']){await step(4);await p.click(`#own [data-keep="${k}"]`);await g('第4步 留 '+k)}for(const k of [0,1,2,4,7,9]){await step(5);await slide('#sK',k);await g('第5步 第 '+k+' 档')}for(const k of ['flat','open']){await step(6);await p.click(`#own [data-way=${k}]`);await g('第6步 '+k)}
    for(const k of ['5','100']){await step(7);await p.click(`#own [data-perp="${k}"]`);await w(1500);await g('第7步 邻居 '+k)}for(let i=1;i<3;i++){await step(7);for(let j=0;j<i;j++)await p.click('#own [data-do=seed]');await w(1500);await g('第7步 换起点 '+i)}
    for(const k of ['unit','short','net']){await p.click(`[data-try=${k}]`);await w(800);await g('实验 '+k)}await p.click('#own [data-pull="0"]');await w(800);await g('实验 net 不跟');await p.click('[data-try=unit]');await p.click('#own [data-unit="1"]');await g('实验 unit 统一过');for(const k of ['4','10','12','20','30']){await p.click('[data-try=short]');await p.click(`#own [data-nb="${k}"]`);await w(500);await g('实验 short '+k)}}],
  12:['layer12-em.html',async({p,step,g,w,slide,drag,see})=>{
    for(let i=0;i<8;i++){await step(i);await g('第'+i+'步')}
    const at=(f,i)=>p.evaluate(([f,i])=>{const M=ML12,E=M.E,v=f==='top'?E.po[i].clone():(q=>new THREE.Vector3(q.x,q.r.position.y-.12,q.z+.5))(E.post[i]);v.project(M.S.camera);const r=document.querySelector('#stage').getBoundingClientRect();return [r.left+(v.x+1)/2*r.width,r.top+(1-v.y)/2*r.height]},[f,i]);
    await step(1);await p.click('#own [data-lab="0"]');await g('第1步 撕掉标签');await step(2);await p.click('#own [data-do=zero]');await g('第2步 从头来');for(let i=1;i<5;i++){await p.click('#own [data-do=half]');await g('第2步 走 '+i+' 个半步')}await slide('#sA',.35);await g('第2步 甲先猜 0.35');await p.click('#own [data-do=half]');await g('第2步 甲先猜 0.35 走半步');await slide('#sB',.9);await p.click('#own [data-do=half]');await p.click('#own [data-do=half]');await g('第2步 乙先猜 0.90');
    await step(2);await see();let [x,y]=await at('post',0);await drag([x,y],[x,y-30]);await g('第2步 拖绿环');for(const v of [0,3,3.5,7]){await step(3);await slide('#sT',v);await g('第3步 '+v+' 趟')}await p.click('#own [data-do=round]');await g('第3步 再来一趟');
    for(const v of [0,1,7,20]){await step(4);await slide('#sT',v);await g('第4步 '+v+' 趟')}await p.click('#own [data-do=step]');await p.click('#own [data-do=step]');await g('第4步 再走一趟');await step(4);await see();[x,y]=await at('top',0);await drag([x,y],[x+150,y+60]);await g('第4步 拖山顶');[x,y]=await at('top',2);await drag([x,y],[x-60,y-40]);await g('第4步 再拖一座');
    for(const v of [0,1,3]){await step(5);await slide('#sT',v);await g('第5步 '+v+' 趟')}await p.click('#own [data-do=kstep]');await g('第5步 走一趟');await step(5);await p.click('#own [data-soft="1"]');await g('第5步 几分像');await step(5);await see();[x,y]=await at('top',1);await drag([x,y],[x-150,y+30]);await g('第5步 拖中心');
    for(const k of [1,2,4,5,6]){await step(6);await p.click(`#own [data-k="${k}"]`);await g('第6步 '+k+' 座')}await step(7);await p.click('#own [data-tag="1"]');await g('第7步 真的品种');for(const k of ['same','stuck','moon']){await p.click(`[data-try=${k}]`);await g('实验 '+k)}
    for(const v of ['0.01','0.000001']){await p.click('[data-try=same]');await p.click(`#own [data-gap="${v}"]`);await g('实验 same 差 '+v)}await slide('#sT',9);await g('实验 same 百万分之一 9 趟');await p.click('[data-try=stuck]');for(let i=0;i<3;i++){await p.click('#own [data-do=again]');await g('实验 stuck 换三只 '+i)}await p.click('#own [data-do=good]');await g('实验 stuck 好起点');
    for(const v of [.8,1.3,1.6,3]){await p.click('[data-try=moon]');await slide('#sE',v);await g('实验 moon '+v+' 米')}for(const v of ['km','em']){await p.click('[data-try=moon]');await p.click(`#own [data-way=${v}]`);await g('实验 moon '+v)}}]
};
(async()=>{
  const out=[],E=[];
  for(const k in PAGES){
    if(process.argv[2]&&process.argv[2]!==k)continue;const [page,run]=PAGES[k],{b,p,errs,step,w}=await open(page,{rm:1}),ML='ML'+k;
    const g=async n=>{await w(200);out.push({n:`第${k}层 ${n}`,c:await p.evaluate(m=>window[m].code,ML)})};
    const slide=(s,v)=>p.evaluate(([s,v])=>{const e=document.querySelector(s);e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}))},[s,v]);
    const drag=async(a,c)=>{await p.mouse.move(...a);await p.mouse.down();await p.mouse.move(...c,{steps:10});await p.mouse.up()};
    const see=async()=>{await p.evaluate(()=>document.querySelector('#stage').scrollIntoView({block:'center'}));await w(1600)};
    const peng=i=>p.evaluate(([m,i])=>{const M=window[m],v=M.E.F.top(i).project(M.S.camera),r=document.querySelector('#stage').getBoundingClientRect();return [r.left+(v.x+1)/2*r.width,r.top+(1-v.y)/2*r.height]},[ML,i]);   // 第 i 只在屏幕上的位置
    await run({p,step,g,w,slide,drag,see,peng});E.push(...errs);await b.close();
  }
  console.log(E.length?['页面报错：',...E].join('\n'):'页面没有报错');const r=spawnSync('python3',[path.join(__dirname,'panel_run.py')],{input:JSON.stringify(out),stdio:['pipe','inherit','inherit']});process.exit(E.length?1:r.status);
})();
