// 每一步、每个小实验各截一张图，顺便看有没有报错、有没有横向滚动
// node tools/shoot.js layer1-line.html out [宽 高 倍数]     手机：390 844 2
const {open}=require('./lib.js'),fs=require('fs'),path=require('path');
const [,,page,out='out',w,h,dpr]=process.argv;
(async()=>{
  fs.mkdirSync(out,{recursive:true});const {b,p,errs,step,w:wait}=await open(page,{w:+w||1360,h:+h||900,dpr:+dpr||1}),name=path.basename(page,'.html').split('-')[0];
  const shot=async n=>{await (await p.$('.stage')).screenshot({path:path.join(out,`${name}-${n}.png`)});console.log(n,await p.textContent('#st'))};
  await p.evaluate(()=>document.querySelector('.main').scrollIntoView());await wait(8000);await shot('s0');
  const n=await p.$$eval('#dots button',a=>a.length);for(let i=1;i<n;i++){await step(i);await wait(9500);await shot('s'+i)}
  for(const k of await p.$$eval('[data-try]',a=>a.map(e=>e.dataset.try))){await p.click(`[data-try=${k}]`);await wait(6000);await shot('x-'+k)}
  console.log('内容宽',await p.evaluate(()=>document.documentElement.scrollWidth+' / '+innerWidth));console.log(errs.length?['报错：',...new Set(errs)].join('\n'):'没有报错');await b.close();process.exit(errs.length?1:0);
})();
