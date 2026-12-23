// 页面里的 JS 和 ref/ 里的 Python 逐个数比。node tools/parity.js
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
    o.bill=M.solve(D.map(d=>d.v[0]),D.map(d=>d.v[1])).w;o.swap=1/M.solve(y,x).w[1];const t=[10,332,154];o.tri=M.solve(t.map(k=>x[k]),t.map(k=>y[k])).w;o.ll=M.LL(w);return o}]
};
(async()=>{let fail=0;for(const k in PAGE){
  const P=JSON.parse(execFileSync('python3',[path.join(__dirname,'parity_ref.py'),k],{maxBuffer:1e9})),{b,p}=await open(PAGE[k][0],{rm:1}),o=await p.evaluate(PAGE[k][1]);await b.close();
  let n=0,bad=0,mx=0;const cmp=(u,v,at)=>{if(Array.isArray(u)){if(!v||u.length!==v.length){bad++;console.log('长度不同',at);return}u.forEach((q,i)=>cmp(q,v[i],at+'.'+i));return}n++;const e=u===v?0:Math.abs(u-v)/Math.max(1,Math.abs(u));mx=Math.max(mx,e);if(!(e<=1e-9)&&bad++<10)console.log('不同',at,u,v)};
  for(const q in P)cmp(P[q],o[q],q);fail+=bad;console.log(`第${k}层：比了 ${n} 个数，最大相对差 ${mx.toExponential(1)}，${bad?bad+' 个不同':'全都一样'}`)}process.exit(fail?1:0)})();
