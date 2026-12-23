// 页面里的 JS 和 ref/ 里的 Python 逐个数比。node tools/parity.js [第几层]
const {open}=require('./lib.js'),path=require('path'),{execFileSync}=require('child_process');
const PAGE={
  0:['layer0-coin.html',()=>{const M=ML0,o={};for(const k of ['flat','fair','cheat']){o['pri_'+k]=M.prior(k);for(const [h,t] of [[7,3],[65,45],[607,403],[0,0],[1,0],[0,3]]){const q=M.post(M.prior(k),h,t),[a,c]=M.band(q.b);o[`post_${k}_${h}_${t}`]=[...q.b,q.lz,M.mean(q.b),M.TH[a],M.TH[c]]}}
    for(let k=0;k<4;k++){const c=M.coinOf(k);o['coin'+k]=[c.th,...[...Array(1010)].map(()=>c.r()<c.th?1:0)]}
    o.ci=M.groups(NV.rng(8),.6,50,300);o.hoef=[.05,.1,.2].map(e=>M.hoef(e));o.need=[.05,.06,.08,.1,.15,.2].map(e=>M.need(.6,e));o.bet=M.bet(400000);return o}],
  1:['layer1-line.html',()=>{const M=ML1,D=M.D,x=D.map(d=>d.v[2]),y=D.map(d=>d.v[3]),o={},w=M.solve(x,y).w,s=M.stats(x,y,w);o.all=w;o.r2=s.r2;o.sd=s.s;o.sse=s.sse;o.sst=s.sst;
    const i=M.pick20(28),a=i.map(k=>x[k]),b=i.map(k=>y[k]);o.i20=i;o.w20=M.solve(a,b).w;o.lad20=M.lad(a,b);const q=M.stats(a,b,o.w20);o.sse20=q.sse;o.sst20=q.sst;
    const c=b.slice();c[a.indexOf(Math.min(...a))]=10000;o.odd=M.solve(a,c).w;o.oddlad=M.lad(a,c);
    for(const n of [10,20,50,100]){const r=NV.rng(2);o['fan'+n]=[...Array(100)].map(()=>{const v=M.resample(r,n,x,y);return [v.w[0],v.w[1],v.lo,v.hi]})}
    {const r=NV.rng(2);let k=0;for(let j=0;j<1000;j++){const v=M.resample(r,20,x,y);if(v.lo<w[1]&&w[1]<v.hi)k++}o.cov1000=k}
    o.bill=M.solve(D.map(d=>d.v[0]),D.map(d=>d.v[1])).w;o.swap=1/M.solve(y,x).w[1];const t=[10,332,154];o.tri=M.solve(t.map(k=>x[k]),t.map(k=>y[k])).w;o.ll=M.LL(w);return o}],
  // 次数高的时候方程组快要解不开了，两边最后几位会不一样：名字带 ~ 的放宽到百万分之一，带 ≈ 的放宽到千分之一
  2:['layer2-curve.html',()=>{const M=ML2,o={},K=[...Array(10).keys()];for(const n of [12,20,40,100]){const i=M.drawN(NV.rng(829),n),e=K.map(k=>M.fit(i,k));o['i'+n]=i;o['e'+n]=e.slice(0,6).map(q=>[q.tr,q.te]);o['e'+n+'~']=e.slice(6).map(q=>[q.tr,q.te]);o['w'+n]=e.slice(0,5).map(q=>q.w)}
    const i=M.drawN(NV.rng(829),12);o['w9~']=M.fit(i,9).w;o.hinge=[1,2,3,4,5,6].map(k=>{const q=M.fit(i,k,'hinge');return [q.tr,q.te,...q.p]});o.loo=[0,1,2,3,4].map(k=>[...M.loo(i,k).m.map(q=>q.e),M.loo(i,k).v]);o['loo~']=[5,6,7].map(k=>M.loo(i,k).v);
    o.bv=K.map(k=>M.biasVar(k));const D=M.days(32);o.days=D;o['curve~']=[1,4,9].map(k=>M.GG.map(g=>M.smoother(k).at(g,D[0])));const x=M.exam(47);o.exa=x.a;o.exb=x.b;o.exj=x.j;
    o['learn~']=M.learn([12,40,100],[1,3,9],40,3);const m=M.many(NV.rng(1),60);o.many1=m.map(q=>q[0][0]);o['many9≈']=[.05,.5,.95].map(u=>PG.quant(m.map(q=>q[1][0]),u));return o}],
  3:['layer3-ridge.html',()=>{const M=ML3,o={},i=M.drawN(NV.rng(829),12),L=M.LAMS,C=L.map(l=>M.curve(i,l));o.i=i;o.w=C.slice(3).map(c=>[...c.w,c.m,c.tr,c.te]);o['w~']=C.slice(1,3).map(c=>[c.tr,c.te]);o.loo=L.slice(4).map(l=>M.loo(i,l));o['loo~']=L.slice(2,4).map(l=>M.loo(i,l));o.ev=L.slice(3).map(l=>M.evidence(i,l));
    o.post=M.bundle(i,1,1);o.spread=[175,200,225,235].map(x=>M.spread(i,1,x));const c=M.clues(i),t=M.clues(i,5);o.Z=c.Z;o.tb=t.b;o.round=[0,.3,1,3,10,30].map(l=>M.ridge(c.Z,c.y,l));o['dia~']=[200,500,1000,3000,6000].map(l=>M.lasso(c.Z,c.y,l));o['twin~']=[M.ridge(t.Z,t.y,0),M.ridge(t.Z,t.y,3),M.lasso(t.Z,t.y,1000)];
    const j=M.junk(8);o['junk~']=j.ws;o['junkte~']=j.te;return o}],
  4:['layer4-logistic.html',()=>{const M=ML4,o={},D=M.D,R=D.filter(p=>p.sex>=0),z=a=>{const m=PG.mean(a),s=PG.sd(a);return a.map(v=>(v-m)/s)},one=(...c)=>c[0].map((_,i)=>[1,...c.map(q=>q[i])]),y=R.map(p=>p.sex),a=z(R.map(p=>p.v[3])),b=z(R.map(p=>p.v[1]));
    for(const [k,A] of [['bm',one(a)],['bd',one(b)],['both',one(a,b)]]){const h=M.fit(A,y);o['h_'+k]=h;o['c_'+k]=h.map(w=>M.cost(A,y,w));o['e_'+k]=h.map(w=>M.wrong(A,y,w))}
    const S=D.filter(p=>p.sp!==1),A=one(z(S.map(p=>p.v[3])),z(S.map(p=>p.v[1]))),t=S.map(p=>p.sp===0?1:0);o['sep~']=M.fit(A,t);o.sep1=M.fit(A,t,1);const u=z(D.map(p=>p.v[0])),v=z(D.map(p=>p.v[1])),c=D.map(p=>p.sp===1?1:0),C=u.map((q,i)=>[1,q,v[i],q*q,v[i]*v[i],q*v[i]]);o.line=M.fit(one(u,v),c)[12];o.curve=M.fit(C,c,0,25)[25];o.curveErr=M.wrong(C,c,o.curve);
    o.g=M.giants();const q=M.land(6);o.land=q;o.pois=M.pfit(q);return o}],
  5:['layer5-bayes.html',()=>{const M=ML5,o={},A=[44.5,18.6],B=[49,18.5],W=M.direct();for(const k of ['qda','lda','nb']){const H=M.hills(M.X2,M.SP,k);o['H_'+k]=[H.mu,H.C,H.pi];o['h_'+k]=[...M.height(A,H),...M.height(B,H)];o['b_'+k]=M.posterior(M.height(A,H),H);o['w_'+k]=[M.wrong(M.X2,M.SP,H),M.wrong(M.X4,M.SP,M.hills(M.X4,M.SP,k))]}
    const H=M.hills(M.X2,M.SP),h=M.height(A,H),v=M.height(B,H);o.count=M.COUNT;o.isl=[0,1,2].map(j=>[0,1].map(q=>M.posterior(h,H,j,q)));o.veto=[0,1,10].map(q=>M.posterior(v,H,1,q));o.W=W.W;o.werr=W.err;o.one=[0,1].map(j=>[M.posterior(M.height([A[j]],M.flat(H,[j])),H)]);
    o.loo=[null,0,1,2,3].map(m=>M.loo('lda',m));o.few=[3,10,50].map(m=>M.few(m,20,1));o.make=M.make(H,15,4);return o}],
  6:['layer6-roc.html',()=>{const M=ML6,o={},Q=M.QS.both,U=['both','bm','bd','rand'],W=[.5,.3,.7].map(t=>M.at(Q,t));for(const u of U){const q=M.QS[u];o['p_'+u]=M.SC[u];o['i_'+u]=q.i;o['cut_'+u]=q.cut;o['t_'+u]=q.t;o['roc_'+u]=M.roc(q).map(v=>v.slice(0,2));o['auc_'+u]=M.auc(q)}
    o.cells=W.map(k=>M.cells(Q,k));o.rates=W.map(k=>[1,20,100].map(r=>M.rates(Q,k,r)));o.cheap=[.1,1,2,5,10].map(c=>{const k=M.cheap(Q,c);return [k,M.bill(Q,k,c)]});o.allow=['bm','bd','both'].map(u=>[.05,.1,.2,.3,.4,.5].map(f=>M.allow(M.QS[u],f)[1]));
    const L=M.pairs(NV.rng(M.PAIR),1000);o.pairs=L;o.hi=U.map(u=>L.filter(([a,b])=>M.SC[u][a]>M.SC[u][b]).length);o.sick=M.sick().map(Number);return o}]
};
(async()=>{let fail=0;for(const k in PAGE){if(process.argv[2]&&process.argv[2]!==k)continue;
  const P=JSON.parse(execFileSync('python3',[path.join(__dirname,'parity_ref.py'),k],{maxBuffer:1e9})),{b,p}=await open(PAGE[k][0],{rm:1}),o=await p.evaluate(PAGE[k][1]);await b.close();
  let n=0,bad=0,mx=0,my=0;const cmp=(u,v,at)=>{if(Array.isArray(u)){if(!v||u.length!==v.length){bad++;console.log('长度不同',at);return}u.forEach((q,i)=>cmp(q,v[i],at+'.'+i));return}n++;const e=u===v?0:Math.abs(u-v)/Math.max(1,Math.abs(u)),lo=/[~≈]/.test(at);if(lo)my=Math.max(my,e);else mx=Math.max(mx,e);if(!(e<=(at.includes('≈')?1e-3:lo?1e-6:1e-9))&&bad++<10)console.log('不同',at,u,v)};
  for(const q in P)cmp(P[q],o[q],q);fail+=bad;console.log(`第${k}层：比了 ${n} 个数，最大相对差 ${mx.toExponential(1)}${my?`（次数高的 ${my.toExponential(1)}）`:''}，${bad?bad+' 个不同':'全都一样'}`)}process.exit(fail?1:0)})();
