/* pgviz.js v0.3 — 「从一枚硬币到概率图」这套课的公共零件
 * 企鹅、石板坐标台、光带和棍子、能弯的光带、小球、山脊地形、量杯、信念柱、成绩架、一片石柱、硬币、两行代码条、小图表、一页课的骨架、路线。
 * 依赖：three.js r128、nnviz.js（舞台、标签、粒子、方块墙）、mvworld.js（石头造型）。企鹅数据在 data/penguins.js。
 * 部件都画在 NV.stage 上，用 S.show(分组) 控制出场，写法和另外两个库一样。
 *
 *   const S = NV.stage(el, {floor:-3}); MV.view(S, 'raised', {fov:30});
 *   const T = PG.table(S, {group:'tab', w:9, d:6.7, ax:PG.AX[2], az:PG.AX[3]});   // 石板坐标台：横着鳍长，竖着体重
 *   const F = PG.flock(S, {group:'peng', data:PG.data()});                         // 每只企鹅一行数据，四个尺寸长在身上
 *   F.walk(i, [T.at(181, 3750)]);                                                  // 走到图上自己的位置
 *   S.fly(PG.fit(S, [T.box], PG.dir(.1, .8, 1)));                                  // 镜头：把三维外框正好装进画面
 */
(function(root){
'use strict';
const PG={version:'0.3.0'};
const V3=(x,y,z)=>new THREE.Vector3(x,y,z);
const ease=k=>k<=0?0:k>=1?1:1-(1-k)**3;
const clamp=(v,a,b)=>v<a?a:v>b?b:v;
PG.clamp=clamp;

/* ---------- 数据和算式 ---------- */
PG.SP=['阿德利','帽带','金图'];
PG.IS=['托格森岛','比斯科岛','梦岛'];
PG.COL=[0x3FB6F2,0xA78BFA,0xF58A3C];          // 三个品种：冰蓝、紫、琥珀橙
// 四个尺寸的坐标轴：lo 到 hi，每 step 一格；div、big 是换大单位写刻度（体重用公斤）；pad 把往里那条轴的字再往左挪一点，drop 把横着那条的字再往外挪一点
PG.AX=[
  {k:0,name:'嘴长',unit:'毫米',lo:30,hi:62,step:5},
  {k:1,name:'嘴厚',unit:'毫米',lo:12,hi:23,step:2},
  {k:2,name:'鳍长',unit:'毫米',lo:168,hi:236,step:10},
  {k:3,name:'体重',unit:'克',lo:2400,hi:6600,step:1000,div:1000,big:'公斤'}
];
// 四个尺寸都量到的 342 只：{i 编号, sp 品种, isl 岛, sex 雌 0 雄 1 没记 -1, v:[嘴长, 嘴厚, 鳍长, 体重]}
PG.data=()=>(root.PENGUINS||[]).filter(r=>r[2]!==null).map((r,i)=>({i,sp:r[0],isl:r[1],sex:r[6],v:r.slice(2,6)}));
// n 个里不放回地抽 k 个（和 ref/common.py 的 pick 一样）
PG.pick=(r,n,k)=>{const a=[...Array(n).keys()];for(let i=0;i<k;i++){const j=i+Math.floor(r()*(n-i));[a[i],a[j]]=[a[j],a[i]]}return a.slice(0,k)};
// 解方程组 A w = c（高斯消去，选主元）
PG.lin=(A,c)=>{
  const n=c.length,M=A.map((r,i)=>[...r,c[i]]);
  for(let i=0;i<n;i++){
    let p=i;for(let r=i+1;r<n;r++)if(Math.abs(M[r][i])>Math.abs(M[p][i]))p=r;
    [M[i],M[p]]=[M[p],M[i]];if(!M[i][i])return null;
    for(let r=i+1;r<n;r++){const f=M[r][i]/M[i][i];for(let k=i;k<=n;k++)M[r][k]-=f*M[i][k]}
  }
  const w=new Array(n);for(let i=n-1;i>=0;i--){let s=M[i][n];for(let k=i+1;k<n;k++)s-=M[i][k]*w[k];w[i]=s/M[i][i]}
  return w;
};
// 第一行代码：w = solve(Φ.T @ K @ Φ + λ * I, Φ.T @ K @ y)。Phi 每行一个样本；K 是每个样本的分量（不给就全是 1）
PG.solve=(Phi,y,K,lam=0)=>{
  const p=Phi[0].length,A=[...Array(p)].map(()=>new Array(p).fill(0)),c=new Array(p).fill(0);
  Phi.forEach((f,i)=>{const k=K?K[i]:1;for(let a=0;a<p;a++){c[a]+=k*f[a]*y[i];for(let b=0;b<p;b++)A[a][b]+=k*f[a]*f[b]}});
  for(let a=0;a<p;a++)A[a][a]+=lam;
  return {w:PG.lin(A,c),A,c};
};
// 对称正定的 A = L Lᵀ；fsub 解 L x = b，bsub 解 Lᵀ x = b
PG.chol=A=>{const n=A.length,L=A.map(r=>r.map(()=>0));for(let i=0;i<n;i++)for(let j=0;j<=i;j++){let s=A[i][j];for(let k=0;k<j;k++)s-=L[i][k]*L[j][k];L[i][j]=i===j?Math.sqrt(s):s/L[j][j]}return L};
PG.fsub=(L,b)=>{const n=b.length,x=new Array(n);for(let i=0;i<n;i++){let s=b[i];for(let k=0;k<i;k++)s-=L[i][k]*x[k];x[i]=s/L[i][i]}return x};
PG.bsub=(L,b)=>{const n=b.length,x=new Array(n);for(let i=n-1;i>=0;i--){let s=b[i];for(let k=i+1;k<n;k++)s-=L[k][i]*x[k];x[i]=s/L[i][i]}return x};
PG.dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s};
PG.mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
PG.sd=a=>{const m=PG.mean(a);return Math.sqrt(a.reduce((s,v)=>s+(v-m)**2,0)/a.length)};
// 分位数，和 np.quantile 一样在两个数中间插值
PG.quant=(a,q)=>{const s=[...a].sort((x,y)=>x-y),h=q*(s.length-1),i=Math.floor(h);return s[i]+(h-i)*((i+1<s.length?s[i+1]:s[i])-s[i])};
// 写数：th 是 4,202；sh 是写短一点 35 万；gram 是 372 克、7.4 公斤、3.9 吨
PG.th=v=>(v<-.5?'−':'')+Math.round(Math.abs(v)).toLocaleString('en-US');
PG.sh=v=>{const a=Math.abs(v),g=v<0?'−':'',f=(q,u)=>g+(q<9.95?q.toFixed(1):Math.round(q).toLocaleString('en-US'))+u;return a<9999.5?PG.th(v):a<1e8?f(a/1e4,'万'):f(a/1e8,'亿')};
PG.gram=v=>{const a=Math.abs(v),g=v<0?'负 ':'',f=q=>q<9.95?q.toFixed(1):Math.round(q).toLocaleString('en-US');return a<999.5?`${g}${Math.round(a)} 克`:a<999500?`${g}${f(a/1e3)} 公斤`:a<1e12?`${g}${f(a/1e6)} 吨`:`${g}多得写不下`};

/* ---------- 镜头：把几个三维外框正好装进画面 ---------- */
PG.dir=(x,y,z)=>V3(x,y,z).normalize();
PG.b3=(x0,x1,y0,y1,z0,z1)=>({x0,x1,y0,y1,z0,z1});
// m：四周留白占画面的比例 {l, r, t, b}，k 再放远一点。左上角有小图的步骤把 l 调大
PG.fit=(S,boxes,dir,m={})=>{
  const tv=Math.tan(S.camera.fov*Math.PI/360),th=tv*(S.camera.aspect||1.6);
  const z=dir.clone().normalize(),x=V3(0,1,0).cross(z).normalize(),y=z.clone().cross(x);
  const nr=S.W&&S.W<520,g=(k,d)=>m[k]===undefined?d:nr&&k==='l'?Math.min(m[k],.06):m[k],l=-1+2*g('l',.035),r=1-2*g('r',nr?.11:.035),b=-1+2*g('b',.05),t=1-2*g('t',.08);
  const u={x0:1e9,x1:-1e9,y0:1e9,y1:-1e9,z0:1e9,z1:-1e9};
  boxes.forEach(q=>{for(const a of 'xyz'){u[a+'0']=Math.min(u[a+'0'],q[a+'0']);u[a+'1']=Math.max(u[a+'1'],q[a+'1'])}});
  const c=V3((u.x0+u.x1)/2,(u.y0+u.y1)/2,(u.z0+u.z1)/2),p=V3();
  let A=-1e9,B=1e9,C=-1e9,D=1e9,Z=0;
  boxes.forEach(q=>{for(let i=0;i<8;i++){
    p.set(i&1?q.x1:q.x0,i&2?q.y1:q.y0,i&4?q.z1:q.z0).sub(c);const px=p.dot(x),py=p.dot(y),pz=p.dot(z);
    A=Math.max(A,px+pz*th*r);B=Math.min(B,px+pz*th*l);C=Math.max(C,py+pz*tv*t);D=Math.min(D,py+pz*tv*b);Z=Math.max(Z,pz);
  }});
  const d=Math.max((A-B)/(th*(r-l)),(C-D)/(tv*(t-b)),Z+1.2)*(m.k||1);
  const ox=((A-d*th*r)+(B-d*th*l))/2,oy=((C-d*tv*t)+(D-d*tv*b))/2,tg=c.clone().addScaledVector(x,ox).addScaledVector(y,oy);
  return {p:tg.clone().addScaledVector(z,d),t:tg};
};

/* ---------- 拖动：抓住部件时先把镜头控制关掉 ---------- */
// o.pick(e) 返回抓到的东西或 null；o.move(h, e)；o.end(h)
PG.drag=(S,o)=>{
  let h=null;const el=S.renderer.domElement;
  S.wrap.addEventListener('pointerdown',e=>{
    if(e.target!==el||e.button>0)return;h=o.pick(e);
    if(h){S.controls.enabled=false;S.tw=null;S.moved=true;if(el.setPointerCapture)try{el.setPointerCapture(e.pointerId)}catch(_){}el.style.cursor='grabbing';if(o.start)o.start(h,e)}
  },true);
  S.wrap.addEventListener('pointermove',e=>{if(h)o.move(h,e);else if(e.target===el&&e.pointerType==='mouse'&&!e.buttons)el.style.cursor=o.pick(e)?'grab':''},true);
  const up=()=>{if(!h)return;const k=h;h=null;S.controls.enabled=true;el.style.cursor='';if(o.end)o.end(k)};
  addEventListener('pointerup',up);addEventListener('pointercancel',up);
  return {get on(){return !!h}};
};
const RAY=new THREE.Raycaster(),MP=new THREE.Vector2(),PL=new THREE.Plane();
// 鼠标指到的那条线和平面的交点：默认水平面 y = h；也可以给法线和平面上一点
PG.hit=(S,e,h=0,n,at)=>{
  const r=S.wrap.getBoundingClientRect();MP.set((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1);RAY.setFromCamera(MP,S.camera);
  if(n)PL.setFromNormalAndCoplanarPoint(n,at);else PL.set(V3(0,1,0),-h);
  return RAY.ray.intersectPlane(PL,V3());
};

/* ---------- 企鹅：九个部件，各一个 InstancedMesh；342 只一次画完 ---------- */
// 几个小几何体拼成一个（眼睛两只、脚两只）
function join(gs){
  const pos=[],nor=[];gs.forEach(g=>{const q=g.index?g.toNonIndexed():g;pos.push(...q.attributes.position.array);nor.push(...q.attributes.normal.array)});
  const b=new THREE.BufferGeometry();b.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));b.setAttribute('normal',new THREE.Float32BufferAttribute(nor,3));return b;
}
// o：group、data（PG.data() 的一部分）、size（一单位高的企鹅缩成多大，.38）、seed、st（按哪群企鹅的平均和标准差定胖瘦，默认自己这群）
PG.flock=(S,o)=>{
  const D=o.data,n=D.length,id=o.group,H=o.size||.38,rr=NV.rng(o.seed||7),C=NV.colors();
  const ball=new THREE.SphereGeometry(.5,12,8),mid=new THREE.SphereGeometry(.5,10,7),thin=new THREE.SphereGeometry(.5,8,5),cone=new THREE.ConeGeometry(.5,1,7);cone.rotateX(Math.PI/2);cone.translate(0,0,.5);
  const eye=x=>{const g=new THREE.SphereGeometry(.032,5,4);g.translate(x,0,0);return g},foot=x=>{const g=new THREE.BoxGeometry(.2,.07,.28);g.translate(x,0,0);return g};
  const mk=g=>{const m=new THREE.InstancedMesh(g,new THREE.MeshLambertMaterial({color:0xffffff}),n);m.frustumCulled=false;for(let i=0;i<n;i++)m.setColorAt(i,C.ice);return m};
  const K=['body','belly','head','face','beak','fl','fr','feet','eyes'],ms={body:mk(ball),belly:mk(ball),head:mk(mid),face:mk(mid),beak:mk(cone),fl:mk(thin),fr:mk(thin),feet:mk(join([foot(-.13),foot(.13)])),eyes:mk(join([eye(-.12),eye(.12)]))};
  S.add(id,...K.map(k=>ms[k]));
  // 点得到的外框：看不见，只给鼠标用
  const hit=new THREE.InstancedMesh(new THREE.BoxGeometry(.75,1.45,.7).translate(0,.72,0),new THREE.MeshBasicMaterial({visible:false}),n);hit.frustumCulled=false;hit.userData.flock=1;S.add(id,hit);
  // 四个尺寸的平均和标准差：长在身上时按“比平均大几个标准差”
  const st=o.st||[0,1,2,3].map(k=>{const m=D.reduce((s,p)=>s+p.v[k],0)/n;return [m,Math.sqrt(D.reduce((s,p)=>s+(p.v[k]-m)**2,0)/n)||1]});
  const F={n,D,H,st,ms,hit,meshes:[hit],s:[],grow:1},o3=new THREE.Object3D(),M=new THREE.Matrix4(),R=new THREE.Matrix4(),tc=new THREE.Color();o3.rotation.order='YXZ';
  const loc=K.map(()=>[...Array(n)].map(()=>new THREE.Matrix4()));
  const base=K.map(()=>[...Array(n)].map(()=>new THREE.Color()));
  // 按四个尺寸定身材
  F.shape=(i,v)=>{
    const z=k=>clamp((v[k]-st[k][0])/st[k][1],-2.6,2.6+(k===3?4:0)),w=.62+.13*z(3),h=1+.05*z(3),bl=Math.max(.13,.30+.09*z(0)),bd=.17+.045*z(1),fl=.62+.10*z(2);
    const put=(k,px,py,pz,sx,sy,sz,rz=0)=>{o3.position.set(px,py,pz);o3.rotation.set(0,0,rz);o3.scale.set(sx,sy,sz);o3.updateMatrix();loc[k][i].copy(o3.matrix)};
    put(0,0,.07+h/2,0,w,h,w*.86);put(1,0,.05+h*.47,w*.15,w*.8,h*.84,w*.66);put(2,0,h+.13,.02,.5,.46,.48);put(3,0,h+.1,.11,.36,.3,.34);
    put(4,0,h+.12,.22,bd,bd,bl);put(5,-w*.52,.12+h*.56,0,.11,fl,.26,-.3);put(6,w*.52,.12+h*.56,0,.11,fl,.26,.3);
    put(7,0,.035,w*.22,w/.62,1,1);put(8,0,h+.19,.235,1,1.1,.8);F.s[i].dirty=true;
  };
  const ST=new THREE.Color(0x3C4862),WH=new THREE.Color(0xF3F7FD),YE=new THREE.Color(0xFFC46B),EY=new THREE.Color(0x0B1220);
  F.color=(i,hex)=>{const c=tc.set(hex);[0,2].forEach(k=>base[k][i].copy(c));[5,6].forEach(k=>base[k][i].copy(c).multiplyScalar(.72));F.s[i].cd=true};
  D.forEach((p,i)=>{
    F.s.push({p:V3(0,0,0),yaw:0,rest:.1+(rr()-.5)*.6,k:1,kT:1,lift:0,liftT:0,dim:0,dimT:0,path:null,roll:0,bob:0,dirty:true,cd:true});
    F.shape(i,p.v);[1,3].forEach(k=>base[k][i].copy(WH));[4,7].forEach(k=>base[k][i].copy(YE));base[8][i].copy(EY);F.color(i,PG.COL[p.sp]);F.s[i].yaw=F.s[i].rest;
  });
  F.put=(i,p)=>{const s=F.s[i];s.path=null;s.p.copy(p);s.roll=s.bob=0;s.yaw=s.rest;s.dirty=true;return F};
  // 沿 pts 走过去：v 每秒走多远，或直接给 dur
  F.walk=(i,pts,w={})=>{
    const s=F.s[i];if(NV.RM)return F.put(i,pts[pts.length-1]);
    const ps=[s.p.clone(),...pts],L=[0];for(let k=1;k<ps.length;k++)L.push(L[k-1]+ps[k].distanceTo(ps[k-1]));
    const len=L[L.length-1];if(len<1e-3)return F.put(i,pts[pts.length-1]);
    s.path={ps,L,len,t:NV.clock()+(w.delay||0),d:w.dur||Math.max(.35,len/(w.v||4.5)),ph:rr()*6};return F;
  };
  F.dim=(i,on,now,gone)=>{const s=F.s[i];s.dimT=on?(gone?s.dimT:.88):0;s.kT=on?(gone?0:.9):F.grow;if(now||NV.RM){s.dim=s.dimT;s.k=s.kT;s.dirty=s.cd=true}};   // on 变成石头色；gone 整只收起来；F.grow 是亮着的那些画多大
  F.lift=(i,y,now)=>{const s=F.s[i];s.liftT=y;if(now||NV.RM){s.lift=y;s.dirty=true}};
  F.look=(i,o,now)=>{const s=F.s[i];if(o.k!==undefined)s.kT=o.k;if(o.dim!==undefined)s.dimT=o.dim;if(o.lift!==undefined)s.liftT=o.lift;if(now||NV.RM){s.k=s.kT;s.dim=s.dimT;s.lift=s.liftT;s.dirty=s.cd=true}};   // 直接给大小、多暗、抬多高：k 是 0 就看不见
  F.busy=()=>F.s.some(s=>s.path);
  F.top=i=>{const s=F.s[i];return V3(s.p.x,s.p.y+s.lift+1.35*H*s.k,s.p.z)};
  F.pick=e=>{const h=S.pick(e,[hit]);return h?h.instanceId:-1};
  function mat(i){
    const s=F.s[i],q=H*s.k;o3.position.set(s.p.x,s.p.y+s.lift+s.bob,s.p.z);o3.rotation.set(s.pitch||0,s.yaw,s.roll);o3.scale.setScalar(q);o3.updateMatrix();R.copy(o3.matrix);
    for(let k=0;k<K.length;k++){M.multiplyMatrices(R,loc[k][i]);ms[K[k]].setMatrixAt(i,M)}
    hit.setMatrixAt(i,R);
  }
  S.onFrame((now,dt)=>{
    const g=S.groups[id];if(!g||!g.vis)return;let m=false,c=false;const f=NV.RM?1:Math.min(1,dt*7);
    for(let i=0;i<n;i++){
      const s=F.s[i],p=s.path;
      if(p){
        const u=(now-p.t)/p.d;
        if(u>=0){
          const e=clamp(u<.5?2*u*u:1-(-2*u+2)**2/2,0,1),a=e*p.len;let k=1;while(k<p.L.length-1&&p.L[k]<a)k++;
          const q=(a-p.L[k-1])/Math.max(1e-6,p.L[k]-p.L[k-1]),A=p.ps[k-1],B=p.ps[k];s.p.lerpVectors(A,B,clamp(q,0,1));
          const ph=a*8+p.ph;s.bob=Math.abs(Math.sin(ph))*.05;s.roll=Math.sin(ph)*.13;
          const want=Math.atan2(B.x-A.x,B.z-A.z);let dy=want-s.yaw;dy=Math.atan2(Math.sin(dy),Math.cos(dy));s.yaw+=dy*Math.min(1,dt*10);
          if(u>=1){s.p.copy(p.ps[p.ps.length-1]);s.path=null;s.roll=s.bob=0}
          s.dirty=true;
        }
      }else if(Math.abs(s.yaw-s.rest)>.004){let dy=s.rest-s.yaw;dy=Math.atan2(Math.sin(dy),Math.cos(dy));s.yaw=Math.abs(dy)<.01?s.rest:s.yaw+dy*f;s.dirty=true}
      if(s.lift!==s.liftT){s.lift=Math.abs(s.liftT-s.lift)<.002?s.liftT:s.lift+(s.liftT-s.lift)*Math.min(1,f*1.6);s.dirty=true}
      if(s.k!==s.kT){s.k=Math.abs(s.kT-s.k)<.004?s.kT:s.k+(s.kT-s.k)*f;s.dirty=true}
      if(s.dim!==s.dimT){s.dim=Math.abs(s.dimT-s.dim)<.01?s.dimT:s.dim+(s.dimT-s.dim)*f;s.cd=true}
      if(s.dirty){mat(i);s.dirty=false;m=true}
      if(s.cd){for(let k=0;k<K.length;k++)ms[K[k]].setColorAt(i,tc.copy(base[k][i]).lerp(k===8?EY:ST,s.dim));s.cd=false;c=true}
    }
    if(m){K.forEach(k=>ms[k].instanceMatrix.needsUpdate=true);hit.instanceMatrix.needsUpdate=true}
    if(c)K.forEach(k=>ms[k].instanceColor.needsUpdate=true);
  });
  return F;
};

/* ---------- 石板坐标台：一块带刻度的石板，横着一个尺寸，竖着（往里）一个尺寸 ---------- */
// o：group、x y z（中心，y 是台面高度）、w d（有刻度的范围有多大）、ax az（PG.AX 里的一条轴）
PG.table=(S,o)=>{
  const id=o.group,x=o.x||0,y=o.y||0,z=o.z||0,w=o.w||9,d=o.d||6.7,MX=14;
  const I=MV.island(S,{group:id,x,y:y-.05,z,w:w+.34,d:d+.34,top:'body'});
  const T={x,y,z,w,d,ax:o.ax,az:o.az,I,box:PG.b3(x-w/2-1.1,x+w/2+.3,y-.5,y+.9,z-d/2-.3,z+d/2+1)};
  T.X=v=>x-w/2+(v-T.ax.lo)/(T.ax.hi-T.ax.lo)*w;
  T.Z=v=>z+d/2-(v-T.az.lo)/(T.az.hi-T.az.lo)*d;                  // 往里是大的
  T.at=(a,b,dy=0)=>V3(T.X(a),y+dy,T.Z(b));
  T.inv=p=>[clamp(T.ax.lo+(p.x-x+w/2)/w*(T.ax.hi-T.ax.lo),T.ax.lo,T.ax.hi),clamp(T.az.lo+(z+d/2-p.z)/d*(T.az.hi-T.az.lo),T.az.lo,T.az.hi)];
  // 刻度之间铺成一块块石板，缝就是刻度线
  const tl=new THREE.InstancedMesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshLambertMaterial({color:0xffffff}),MX*MX);tl.frustumCulled=false;const c1=new THREE.Color(MV.palette.top),c2=new THREE.Color(MV.palette.top2);for(let i=0;i<MX*MX;i++)tl.setColorAt(i,c1);S.add(id,tl);
  const lx=[...Array(MX)].map(()=>S.label('',[0,0,0],{group:id,cls:'sm',when:()=>false})),lz=[...Array(MX)].map(()=>S.label('',[0,0,0],{group:id,cls:'sm',when:()=>false}));
  const tx=S.label('',[x,y-.1,z+d/2+1.05],{group:id}),tz=S.label('',[x-w/2-1.15,y,z],{group:id}),M=new THREE.Matrix4();
  const ticks=a=>{const t=[];for(let v=Math.ceil(a.lo/a.step)*a.step;v<=a.hi+1e-9;v+=a.step)t.push(v);return t};
  T.set=(ax,az)=>{
    T.ax=ax;T.az=az;const A=ticks(ax),B=ticks(az),pd=az.pad||0,dp=ax.drop||0;let k=0;
    const wr=(a,v,last)=>String(a.div?v/a.div:v).replace('-','−')+(last?' '+(a.big||a.unit):'');
    const xs=[ax.lo,...A.filter(v=>v>ax.lo+1e-9&&v<ax.hi-1e-9),ax.hi],zs=[az.lo,...B.filter(v=>v>az.lo+1e-9&&v<az.hi-1e-9),az.hi];
    for(let i=0;i+1<xs.length;i++)for(let j=0;j+1<zs.length;j++){const x0=T.X(xs[i]),x1=T.X(xs[i+1]),z0=T.Z(zs[j]),z1=T.Z(zs[j+1]);M.makeScale(Math.max(.01,x1-x0-.035),.07,Math.max(.01,z0-z1-.035)).setPosition((x0+x1)/2,y-.035,(z0+z1)/2);tl.setMatrixAt(k,M);tl.setColorAt(k++,(i+j)%2?c2:c1)}
    A.forEach((v,i)=>{lx[i].p.set(T.X(v),y-.05-dp*.4,z+d/2+.5+dp);lx[i].el.textContent=wr(ax,v,i===A.length-1);lx[i].when=null;lx[i].minPPU=i%2&&A.length>5?31:0});
    B.forEach((v,i)=>{lz[i].p.set(x-w/2-.55-pd*.5,y,T.Z(v));lz[i].el.textContent=wr(az,v,i===B.length-1);lz[i].when=null;lz[i].minPPU=i%2&&B.length>5?31:0});
    for(let i=A.length;i<MX;i++)lx[i].when=()=>false;for(let i=B.length;i<MX;i++)lz[i].when=()=>false;
    tl.count=k;tl.instanceMatrix.needsUpdate=true;tl.instanceColor.needsUpdate=true;
    tx.el.innerHTML=`<b>${ax.name} →</b>`;tz.el.innerHTML=`<b>${az.name}</b>`;tz.p.x=x-w/2-1.15-pd;tx.p.z=z+d/2+1.05+dp;
    return T;
  };
  return T.set(T.ax,T.az);
};

/* ---------- 光带、棍子：两点之间的方条，一批一起画 ---------- */
// o：group、n（最多几根）、size（粗细）、color、opacity、add（叠加发光）
PG.bars=(S,o)=>{
  const n=o.n||1,m=new THREE.MeshBasicMaterial({color:0xffffff,transparent:o.opacity!==undefined||!!o.add,opacity:o.opacity===undefined?1:o.opacity,depthWrite:!o.add&&o.opacity===undefined});
  if(o.add)m.blending=THREE.AdditiveBlending;
  const q=new THREE.InstancedMesh(new THREE.BoxGeometry(1,1,1),m,n);q.frustumCulled=false;const c0=new THREE.Color(o.color===undefined?0xffffff:o.color);for(let i=0;i<n;i++)q.setColorAt(i,c0);q.count=0;S.add(o.group,q);
  const Z=V3(0,0,1),dv=V3(),mid=V3(),qt=new THREE.Quaternion(),sc=V3(),M=new THREE.Matrix4(),tc=new THREE.Color();
  const B={mesh:q,n,size:o.size||.03};
  B.set=(i,a,b,col,sz)=>{
    const s=sz===undefined?B.size:sz;dv.copy(b).sub(a);const L=dv.length();mid.copy(a).add(b).multiplyScalar(.5);if(L>1e-6)qt.setFromUnitVectors(Z,dv.multiplyScalar(1/L));else qt.identity();
    q.setMatrixAt(i,M.compose(mid,qt,sc.set(s,s,Math.max(L,1e-4))));if(col!==undefined)q.setColorAt(i,tc.set(col));return B;
  };
  B.end=k=>{q.count=k;q.instanceMatrix.needsUpdate=true;if(q.instanceColor)q.instanceColor.needsUpdate=true;return B};
  return B;
};
// 能弯的光带：台面上的一条曲线，f(横) 给出往里多少。冲出台面的部分剪掉，换曲线时慢慢变过去
// o：group、m（分几段）、size、color、opacity、y（离台面多高）、ext（许它冲出台面多远，按整个量程的比例）
PG.ribbon=(S,o)=>{
  const m=o.m||140,B=PG.bars(S,{group:o.group,n:m,size:o.size||.09,color:o.color===undefined?0x00F2A9:o.color,opacity:o.opacity,add:o.add}),ext=o.ext===undefined?.05:o.ext;
  const R={B,y:o.y===undefined?.07:o.y,T:null,cur:new Float64Array(m+1),tgt:new Float64Array(m+1),live:false,on:null},a=V3(),b=V3();
  const X=j=>R.lo+(R.hi-R.lo)*j/m;
  R.at=x=>{const u=clamp((x-R.lo)/(R.hi-R.lo)*m,0,m),j=Math.min(m-1,Math.floor(u));return R.cur[j]+(u-j)*(R.cur[j+1]-R.cur[j])};   // 正在画的那条线在 x 处多高
  R.paint=()=>{
    const T=R.T;if(!T)return;const r=T.az.hi-T.az.lo,lo=T.az.lo-ext*r,hi=T.az.hi+ext*r;let k=0;
    for(let j=0;j<m;j++){
      let x0=X(j),x1=X(j+1),v0=R.cur[j],v1=R.cur[j+1];if(Math.max(v0,v1)<lo||Math.min(v0,v1)>hi)continue;
      const cut=(xa,va,xb,vb)=>{const t=va>hi?(hi-va)/(vb-va):va<lo?(lo-va)/(vb-va):0;return [xa+(xb-xa)*t,va+(vb-va)*t]},p=cut(x0,v0,x1,v1),q=cut(x1,v1,x0,v0);
      B.set(k++,a.set(T.X(p[0]),T.y+R.y,T.Z(p[1])),b.set(T.X(q[0]),T.y+R.y,T.Z(q[1])));
    }
    B.end(k);if(R.on)R.on();
  };
  R.set=(T,f,now)=>{
    const r=T.az.hi-T.az.lo;if(R.T!==T||R.lo!==T.ax.lo||R.hi!==T.ax.hi)now=true;R.T=T;R.lo=T.ax.lo;R.hi=T.ax.hi;
    for(let j=0;j<=m;j++){const v=f(X(j));R.tgt[j]=clamp(isFinite(v)?v:1e9,T.az.lo-2.5*r,T.az.hi+2.5*r)}
    if(now||NV.RM){R.cur.set(R.tgt);R.live=false;R.paint()}else R.live=true;return R;
  };
  S.onFrame((t,dt)=>{
    const g=S.groups[o.group];if(!R.live||!g||!g.vis)return;const k=Math.min(1,dt*8),e=(R.T.az.hi-R.T.az.lo)*1e-3;let d=0;
    for(let j=0;j<=m;j++){const v=(R.tgt[j]-R.cur[j])*k;R.cur[j]+=v;d=Math.max(d,Math.abs(R.tgt[j]-R.cur[j]))}
    if(d<e){R.cur.set(R.tgt);R.live=false}R.paint();
  });
  return R;
};
// 一批小球。L.set(i, 位置, 颜色, 多大)
PG.balls=(S,o)=>{
  const q=new THREE.InstancedMesh(new THREE.SphereGeometry(o.r||.12,o.seg||14,o.seg?o.seg-4:10),o.glow?new THREE.MeshBasicMaterial({color:0xffffff,transparent:o.opacity!==undefined,opacity:o.opacity===undefined?1:o.opacity}):new THREE.MeshLambertMaterial({color:0xffffff,emissive:0xffffff,emissiveIntensity:.18}),o.n);
  q.frustumCulled=false;const c0=new THREE.Color(o.color===undefined?0xF0F9FF:o.color),M=new THREE.Matrix4(),tc=new THREE.Color();for(let i=0;i<o.n;i++)q.setColorAt(i,c0);q.count=0;S.add(o.group,q);
  return {mesh:q,n:o.n,set(i,p,col,k=1){q.setMatrixAt(i,M.makeScale(k,k,k).setPosition(p.x,p.y,p.z));if(col!==undefined)q.setColorAt(i,tc.set(col))},end(k){q.count=k;q.instanceMatrix.needsUpdate=true;q.instanceColor.needsUpdate=true}};
};
// 躺在台面上的小方块（误差的平方）：o.n 个
PG.tiles=(S,o)=>{
  const q=new THREE.InstancedMesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshBasicMaterial({color:0xffffff,transparent:true,opacity:o.opacity||.26,depthWrite:false}),o.n);q.frustumCulled=false;for(let i=0;i<o.n;i++)q.setColorAt(i,NV.colors().ice);q.count=0;S.add(o.group,q);
  const M=new THREE.Matrix4(),tc=new THREE.Color();
  return {mesh:q,set(i,x,y,z,w,d,col){M.makeScale(Math.max(w,1e-4),.02,Math.max(d,1e-4)).setPosition(x,y,z);q.setMatrixAt(i,M);if(col!==undefined)q.setColorAt(i,tc.set(col))},end(k){q.count=k;q.instanceMatrix.needsUpdate=true;q.instanceColor.needsUpdate=true}};
};
// 细曲线：n 条，每条最多 m 个点。L.set(i, 点数组, 颜色)
PG.curves=(S,o)=>{
  const n=o.n,m=o.m,pos=new Float32Array(n*(m-1)*6),col=new Float32Array(n*(m-1)*6),g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.BufferAttribute(pos,3));g.setAttribute('color',new THREE.BufferAttribute(col,3));
  const ls=new THREE.LineSegments(g,new THREE.LineBasicMaterial({vertexColors:true,transparent:true,opacity:o.opacity||.6,blending:THREE.AdditiveBlending,depthWrite:false}));ls.frustumCulled=false;S.add(o.group,ls);
  const tc=new THREE.Color();
  return {ls,set(i,pts,c,k=1){tc.set(c).multiplyScalar(k);const b=i*(m-1)*6;for(let s=0;s<m-1;s++){const p=pts[Math.min(s,pts.length-1)],q=pts[Math.min(s+1,pts.length-1)];pos.set([p.x,p.y,p.z,q.x,q.y,q.z],b+s*6);col.set([tc.r,tc.g,tc.b,tc.r,tc.g,tc.b],b+s*6)}},end(){g.attributes.position.needsUpdate=true;g.attributes.color.needsUpdate=true}};
};
// 箭头：从 a 指到 b
PG.arrow=(S,o)=>{
  const m=new THREE.MeshBasicMaterial({color:o.color===undefined?0x00F2A9:o.color,transparent:o.opacity!==undefined,opacity:o.opacity===undefined?1:o.opacity}),r=o.r||.045;
  const sh=new THREE.Mesh(new THREE.CylinderGeometry(1,1,1,12),m),hd=new THREE.Mesh(new THREE.ConeGeometry(1,1,18),m);S.add(o.group,sh,hd);
  const up=V3(0,1,0),d=V3(),q=new THREE.Quaternion();
  return {m,set(a,b){d.copy(b).sub(a);const L=Math.max(1e-4,d.length()),h=Math.min(L*.5,r*6.5);d.multiplyScalar(1/L);q.setFromUnitVectors(up,d);sh.quaternion.copy(q);hd.quaternion.copy(q);sh.scale.set(r,L-h,r);sh.position.copy(a).addScaledVector(d,(L-h)/2);hd.scale.set(r*2.5,h,r*2.5);hd.position.copy(a).addScaledVector(d,L-h/2)}};
};

/* ---------- 地形：台面上的一片山，高低由 f(横, 竖) 决定 ---------- */
// o：group、table、nx nz（格子数）、opacity、low color（最低和最高处的颜色，默认石头色和冰白）。G.set(f)：f(a, b) 返回高度，颜色看高度 / top
PG.terrain=(S,o)=>{
  const T=o.table,nx=o.nx||48,nz=o.nz||48,g=new THREE.PlaneGeometry(1,1,nx,nz),p=g.attributes.position,c=new Float32Array(p.count*3),top=o.top||1.4;
  g.setAttribute('color',new THREE.BufferAttribute(c,3));
  const ms=new THREE.Mesh(g,new THREE.MeshLambertMaterial({vertexColors:true,side:THREE.DoubleSide,transparent:true,opacity:o.opacity||.62,emissive:0x0B1A33,emissiveIntensity:.6}));ms.frustumCulled=false;ms.renderOrder=1;S.add(o.group,ms);
  const A=new THREE.Color(o.low===undefined?0x2A3A5C:o.low),B=new THREE.Color(o.color===undefined?0xBFE3FF:o.color),tc=new THREE.Color();
  return {mesh:ms,set(f){
    for(let j=0,k=0;j<=nz;j++)for(let i=0;i<=nx;i++,k++){
      const a=T.ax.lo+(T.ax.hi-T.ax.lo)*i/nx,b=T.az.lo+(T.az.hi-T.az.lo)*(1-j/nz),h=f(a,b);
      p.setXYZ(k,T.X(a),T.y+.015+h,T.Z(b));tc.copy(A).lerp(B,clamp(h/top,0,1));c[k*3]=tc.r;c[k*3+1]=tc.g;c[k*3+2]=tc.b;
    }
    p.needsUpdate=true;g.attributes.color.needsUpdate=true;g.computeVertexNormals();
  }};
};

// 等高线：台面上 f(a, b) = lv 的地方，一小格一小格找，返回一段段 [a0, b0, a1, b1]
PG.contour=(T,f,lv=0,nx=64,nz=48)=>{
  const X=i=>T.ax.lo+(T.ax.hi-T.ax.lo)*i/nx,Z=j=>T.az.lo+(T.az.hi-T.az.lo)*j/nz,v=[...Array(nz+1)].map((_,j)=>[...Array(nx+1)].map((_,i)=>f(X(i),Z(j))-lv)),R=[];
  const tri=(p,q,r)=>{const c=[];[[p,q],[q,r],[r,p]].forEach(([u,w])=>{if(u[2]>0!==w[2]>0){const t=u[2]/(u[2]-w[2]);c.push(u[0]+(w[0]-u[0])*t,u[1]+(w[1]-u[1])*t)}});if(c.length===4)R.push(c)};
  for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){const a=[X(i),Z(j),v[j][i]],b=[X(i+1),Z(j),v[j][i+1]],c=[X(i),Z(j+1),v[j+1][i]],d=[X(i+1),Z(j+1),v[j+1][i+1]],s=(a[2]>0)+(b[2]>0)+(c[2]>0)+(d[2]>0);if(s===0||s===4)continue;tri(a,b,d);tri(a,d,c)}
  return R;
};

/* ---------- 量杯：一根玻璃柱，装着“误差平方的总和”；绿圈是最少能到哪 ---------- */
PG.gauge=(S,o)=>{
  const id=o.group,at=o.at,H=o.h||3,W=o.w||.62,G={v:0,cur:0,best:0,scale:o.scale||1},C=NV.colors();
  const shell=new THREE.Mesh(new THREE.BoxGeometry(W,H,W),new THREE.MeshBasicMaterial({color:0x7DD3FC,transparent:true,opacity:.07,depthWrite:false}));shell.position.set(at.x,at.y+H/2,at.z);
  const ed=new THREE.LineSegments(new THREE.EdgesGeometry(shell.geometry),new THREE.LineBasicMaterial({color:0x334155}));ed.position.copy(shell.position);
  const fill=new THREE.Mesh(new THREE.BoxGeometry(1,1,1).translate(0,.5,0),new THREE.MeshLambertMaterial({color:0xDCEBFA,emissive:0x8FB4D8,emissiveIntensity:.35}));fill.position.copy(at);
  const rm=new THREE.MeshBasicMaterial({color:0x00F2A9}),ring=new THREE.Group(),t=.045,w=W+.16;[[0,w/2,w,t],[0,-w/2,w,t],[w/2,0,t,w],[-w/2,0,t,w]].forEach(([x,z,a,b])=>ring.add(MV.boxMesh(a,t,b,rm,x,0,z)));ring.position.copy(at);
  S.add(id,shell,ed,fill,ring);
  G.tag=S.label('',[at.x,at.y+H+.38,at.z],{group:id});G.low=S.label('',[at.x+W/2+.75,at.y,at.z],{group:id,cls:'ac'});
  G.set=(v,now)=>{G.v=v;if(now)G.cur=v;return G};
  G.min=v=>{G.best=v;const y=at.y+H*clamp(v/G.scale,0,1);ring.position.y=y;G.low.p.y=y;return G};
  S.onFrame((now,dt)=>{G.cur=NV.RM?G.v:G.cur+(G.v-G.cur)*Math.min(1,dt*12);const h=Math.max(.004,H*clamp(G.cur/G.scale,0,1));fill.scale.set(W*.86,h,W*.86)});
  return G;
};

/* ---------- 信念柱：一排柱子，一格一种可能，高低是把握 ---------- */
// o：group、x（中心）、y（底）、z、w（总宽）、k（几格）、h（最高的那格画多高）、depth、color（默认冰白）
PG.belief=(S,o)=>{
  const id=o.group,MXK=o.k||41,h=o.h||1.3,w=o.w||8,x=o.x||0,y=o.y||0,z=o.z||0,dp=o.depth||.3,C=NV.colors(),ink=o.color===undefined?C.ice:new THREE.Color(o.color);
  const shelf=new THREE.Group();shelf.position.set(x,y,z);shelf.add(MV.boxMesh(w+.3,.1,dp+.28,MV.mat('top'),0,-.05,0),MV.boxMesh(w*.985,.12,dp+.12,MV.mat('body'),0,-.16,0));S.add(id,shelf);
  const q=new THREE.InstancedMesh(new THREE.BoxGeometry(1,1,1).translate(0,.5,0),NV.litMat(),MXK);q.frustumCulled=false;for(let i=0;i<MXK;i++)q.setColorAt(i,C.ice);S.add(id,q);
  const B={mesh:q,k:MXK,x,y,z,w,h,v:new Float64Array(MXK),cur:new Float64Array(MXK),tgt:new Float64Array(MXK),scale:1,on:null,top:-1,gap:.86,sweep:null},M=new THREE.Matrix4(),tc=new THREE.Color();
  q.userData.belief=B;
  B.px=i=>x-w/2+(i+.5)*w/B.k;                                  // 第 i 格的横坐标
  B.pos=(i,f)=>V3(B.px(i),y+(f===undefined?B.tgt[i]*h:f),z);     // 第 i 格的柱顶，粒子和连线用
  B.cells=k=>{B.k=k;q.count=k;B.cur.fill(0);return B};
  // vals：每格多少；scale：多大算满高（不给就按最大的那格）；on(i) 为 false 的格子压暗；top 是要标绿的格子
  B.set=(vals,s={})=>{
    let mx=0;for(let i=0;i<B.k;i++){B.v[i]=vals[i];mx=Math.max(mx,vals[i])}
    B.scale=s.scale||mx||1;B.on=s.on||null;B.top=s.top===undefined?-1:s.top;
    for(let i=0;i<B.k;i++)B.tgt[i]=Math.min(1.12,vals[i]/B.scale);
    if(s.now||NV.RM)for(let i=0;i<B.k;i++)B.cur[i]=B.tgt[i];
    B.sweep=s.sweep&&!NV.RM?{t:NV.clock()+(s.delay||0),d:s.sweep}:null;
    return B;
  };
  S.onFrame((now,dt)=>{
    const g=S.groups[id];if(!g||!g.vis)return;const f=NV.RM?1:Math.min(1,dt*(o.speed||9)),cw=w/B.k*(B.k<8?.4:B.gap);
    for(let i=0;i<B.k;i++){
      let t=B.tgt[i];if(B.sweep){const u=(now-B.sweep.t)/B.sweep.d;if(i/B.k>u)t=0;else if(u>1.05)B.sweep=null}
      B.cur[i]+=(t-B.cur[i])*f;const a=Math.max(0,B.cur[i]);
      M.makeScale(cw,Math.max(.012,a*h),dp).setPosition(B.px(i),y,z);q.setMatrixAt(i,M);
      if(i===B.top)tc.copy(C.acc);else{tc.copy(ink).multiplyScalar(.2+(B.k<8?.5:.68)*Math.sqrt(Math.min(1,a)));if(B.on&&!B.on(i))tc.multiplyScalar(.28)}
      q.setColorAt(i,tc);
    }
    q.instanceMatrix.needsUpdate=true;q.instanceColor.needsUpdate=true;
  });
  return B;
};

/* ---------- 成绩架：前后两排柱子，一格一种选法（曲线几次、λ 多大），柱子多高就是一般差多少 ---------- */
// o：x（中心）、k（几格）、w、scale（多少画满高）、h、group（格子名字、绿牌和点选用的分组）、heads（每格的名字）、
//    rows:{分组: {at: 0 前排 1 后排, color, tint 数字的颜色}}、few(k, b) 窄屏上哪些格子写数、fmt(v) 写数的办法
PG.shelf=(S,o)=>{
  const K=o.k||10,x=o.x||0,w=o.w||8.6,h=o.h||1.35,P=[[.5,-4.5],[1.35,-5.75]],id=o.group,F={K,rows:{},cur:0},cw=w/K,TALL=PG.tall(),fm=o.fmt||(v=>v>=9999.5?PG.sh(v):String(Math.round(v)));
  const back=Object.keys(o.rows).find(g=>o.rows[g].at===1);
  for(const g in o.rows){
    const q=o.rows[g],[y,z]=P[q.at],b=PG.belief(S,{group:g,k:K,x,y,z,w,h,depth:.46,color:q.color});b.gap=.5;b.tint=q.tint||'';b.vals=[];
    b.lb=[...Array(K)].map(()=>S.label('',[0,-99,0],{group:g,cls:'num',minPPU:TALL?20:24,when:()=>false}));b.nm=S.label('',[x-w/2-.95,y+.35,z],{group:g,cls:'side'});F.rows[g]=b;
  }
  const px=k=>x-w/2+(k+.5)*cw,gm=new THREE.MeshBasicMaterial({color:0x00F2A9}),mk=P.map(([y,z])=>MV.boxMesh(cw*.9,.035,.62,gm,0,y+.01,z));S.add(id,mk[0]);S.add(back||id,mk[1]);
  F.dl=o.heads.map((t,k)=>S.label(t,[px(k),P[0][0]-.28,P[0][1]+.5],{group:id,cls:'sm'}));
  const hb=F.mesh=new THREE.InstancedMesh(new THREE.BoxGeometry(cw,2.6,2.2),new THREE.MeshBasicMaterial({visible:false}),K),m4=new THREE.Matrix4();hb.frustumCulled=false;for(let k=0;k<K;k++)hb.setMatrixAt(k,m4.makeTranslation(px(k),1.6,-5.1));S.add(id,hb);
  F.box=PG.b3(x-w/2-1.4,x+w/2+.2,.2,3.15,-6.1,-4);F.front=PG.b3(x-w/2-1.4,x+w/2+.2,.2,2.3,-4.9,-4);F.px=px;
  F.pick=e=>{if(!S.visible(id))return -1;const q=S.pick(e,[hb]);return q?q.instanceId:-1};
  // 换一排的数：null 的格子空着；name 是这一排的名字
  F.set=(g,vals,name)=>{const b=F.rows[g];b.vals=vals;b.set(vals.map(v=>v===null||!isFinite(v)?0:v),{scale:o.scale||1000});if(name!==undefined)b.nm.el.innerHTML=name;
    b.lb.forEach((l,k)=>{const v=vals[k],ok=v!==null&&isFinite(v);l.el.textContent=ok?fm(v):'';l.el.style.color=b.tint;l.when=()=>ok&&(!TALL||!o.few||o.few(k,b))})};
  F.mark=k=>{F.cur=k;mk.forEach(m=>m.position.x=px(k));F.dl.forEach((l,j)=>l.el.className='lb '+(j===k?'ac':'sm'))};
  S.onFrame(()=>{for(const g in F.rows)if(S.group(g).vis){const b=F.rows[g];b.lb.forEach((l,k)=>l.p.set(px(k),b.y+b.cur[k]*b.h+.2,b.z+.2))}});
  return F;
};

/* ---------- 一片石柱：nx × nz 根，每根多高、什么颜色由 set 给。当碗、当山、当一群模型都行 ---------- */
// o：group、nx nz、w d（一共多宽多深）、x y z（中心，y 是底）、gap（柱子占格子的几成）、opacity、speed；给了 table 就铺满那张石板图，F.a(i)、F.b(j) 是格子中心对应的数
PG.field=(S,o)=>{
  const id=o.group,T=o.table,nx=o.nx,nz=o.nz,n=nx*nz,w=o.w||(T?T.w:8),d=o.d||(T?T.d:6),x=o.x===undefined?(T?T.x:0):o.x,y=o.y===undefined?(T?T.y:0):o.y,z=o.z===undefined?(T?T.z:0):o.z,gx=(o.gap||.86)*w/nx,gz=(o.gap||.86)*d/nz;
  const q=new THREE.InstancedMesh(new THREE.BoxGeometry(1,1,1).translate(0,.5,0),new THREE.MeshLambertMaterial({color:0xffffff,transparent:o.opacity!==undefined,opacity:o.opacity===undefined?1:o.opacity}),n);q.frustumCulled=false;
  const F={mesh:q,n,nx,nz,x,y,z,w,d,cur:new Float64Array(n),tgt:new Float64Array(n)},M=new THREE.Matrix4(),c0=new THREE.Color(0x36415A),C=[...Array(n)].map(()=>c0.clone()),K=[...Array(n)].map(()=>c0.clone());let live=false;
  for(let i=0;i<n;i++)q.setColorAt(i,c0);S.add(id,q);q.userData.field=F;
  F.px=i=>x-w/2+(i+.5)*w/nx;F.pz=j=>z+d/2-(j+.5)*d/nz;F.a=i=>T.ax.lo+(T.ax.hi-T.ax.lo)*(i+.5)/nx;F.b=j=>T.az.lo+(T.az.hi-T.az.lo)*(j+.5)/nz;   // j 从近到远
  F.top=(i,j,dy=0)=>V3(F.px(i),y+F.tgt[j*nx+i]+dy,F.pz(j));
  const paint=()=>{for(let j=0,k=0;j<nz;j++)for(let i=0;i<nx;i++,k++){M.makeScale(gx,Math.max(.004,F.cur[k]),gz).setPosition(F.px(i),y,F.pz(j));q.setMatrixAt(k,M);q.setColorAt(k,C[k])}q.instanceMatrix.needsUpdate=true;q.instanceColor.needsUpdate=true};
  // f(i, j) 返回 [多高, 颜色]
  F.set=(f,now)=>{for(let j=0,k=0;j<nz;j++)for(let i=0;i<nx;i++,k++){const v=f(i,j);F.tgt[k]=Math.max(0,v[0]);K[k].set(v[1])}if(now||NV.RM){F.cur.set(F.tgt);C.forEach((c,k)=>c.copy(K[k]));paint();live=false}else live=true;return F};
  S.onFrame((t,dt)=>{const g=S.groups[id];if(!live||!g||!g.vis)return;const e=Math.min(1,dt*(o.speed||6));let m=0;for(let k=0;k<n;k++){const v=F.tgt[k]-F.cur[k];m=Math.max(m,Math.abs(v));F.cur[k]+=v*e;C[k].lerp(K[k],e)}if(m<.002){F.cur.set(F.tgt);C.forEach((c,k)=>c.copy(K[k]));live=false}paint()});
  return F;
};

/* ---------- 硬币：从机器里弹出来，翻几圈，落到左边（正）或右边（反）的台子上 ---------- */
// o：group、from（弹出来的地方）、at:[正面台子中心, 反面台子中心]、cap（每边最多画几枚）
PG.coins=(S,o)=>{
  const id=o.group,cap=o.cap||100,r=.21,th=.065,C=NV.colors(),PER=10,COLS=5;
  const face=(ch,bg,fg)=>{const cv=document.createElement('canvas');cv.width=cv.height=128;const x=cv.getContext('2d');x.fillStyle=bg;x.fillRect(0,0,128,128);x.strokeStyle=fg;x.lineWidth=6;x.beginPath();x.arc(64,64,52,0,7);x.stroke();x.fillStyle=fg;x.font='900 66px "Noto Sans SC","Noto Sans CJK SC",sans-serif';x.textAlign='center';x.textBaseline='middle';x.fillText(ch,64,68);const t=new THREE.CanvasTexture(cv);t.center.set(.5,.5);t.rotation=Math.PI/2;return t};
  const lam=(c,m)=>new THREE.MeshLambertMaterial({color:c,map:m||null,emissive:c,emissiveIntensity:m?.12:.18});
  const geo=new THREE.CylinderGeometry(r,r,th,28);
  const mk=(ch,bg,side)=>{const t=face(ch,bg,'#0B1220'),m=new THREE.InstancedMesh(geo,[lam(side),lam(0xffffff,t),lam(0xffffff,t)],cap);m.frustumCulled=false;m.count=0;S.add(id,m);return m};
  const ms=[mk('正','#7CCBF7',0x38BDF8),mk('反','#F9A866',0xF97316)],K={n:[0,0],unit:1,fly:[]},o3=new THREE.Object3D();
  const ORD=[2,1,3,0,4];                                            // 从中间那摞开始摆
  K.spot=(side,j)=>{const c=Math.floor(j/PER),A=o.at[side];return V3(A.x+(ORD[c%COLS]-(COLS-1)/2)*(r*2+.06),A.y+th/2+(j%PER)*(th+.006),A.z+(.5-Math.floor(c/COLS))*(r*2+.1))};
  const setAt=(side,j,p,rx=0,ry=0)=>{o3.position.copy(p);o3.rotation.set(rx,ry,0);o3.scale.setScalar(1);o3.updateMatrix();ms[side].setMatrixAt(j,o3.matrix)};
  // 直接摆好：h 次正面、t 次反面。太多时一枚代表 10 次、100 次
  K.set=(h,t)=>{K.fly.length=0;K.unit=1;while(Math.max(h,t)/K.unit>cap)K.unit*=10;K.n=[Math.round(h/K.unit),Math.round(t/K.unit)];[0,1].forEach(s=>{for(let j=0;j<K.n[s];j++)setAt(s,j,K.spot(s,j));ms[s].count=K.n[s];ms[s].instanceMatrix.needsUpdate=true})};
  // 抛一枚：side 0 正 1 反；落地以后算进去
  K.toss=(side,w={})=>{const j=K.n[side];if(j>=cap)return;K.n[side]++;if(NV.RM){setAt(side,j,K.spot(side,j));ms[side].count=K.n[side];ms[side].instanceMatrix.needsUpdate=true;return}
    K.fly.push({side,j,s:NV.clock()+(w.delay||0),d:w.dur||.62,h:w.h===undefined?1.5:w.h,spin:w.spin===undefined?3:w.spin,on:false});setAt(side,j,V3(0,-99,0));ms[side].count=K.n[side];ms[side].instanceMatrix.needsUpdate=true};
  S.onFrame(now=>{
    if(!K.fly.length)return;
    K.fly=K.fly.filter(f=>{const u=(now-f.s)/f.d;if(u<0)return true;const b=K.spot(f.side,f.j),k=Math.min(1,u),p=o.from.clone().lerp(b,k);p.y+=Math.sin(Math.PI*k)*f.h*(1-.35*k);setAt(f.side,f.j,p,k<1?k*Math.PI*2*f.spin:0,0);return u<1});
    ms.forEach(m=>m.instanceMatrix.needsUpdate=true);
  });
  K.busy=()=>K.fly.length>0;
  return K;
};

/* ---------- 两行代码条：代码面板顶上永远是这两行，这一层换掉的零件亮起来 ---------- */
// o：line 1 或 2（这一层用哪行，3 是两行都用）、on:['Φ','y']（亮起来的零件）、note1 note2（行尾说明）
PG.two=(el,o)=>{
  const on=new Set(o.on||[]),tk=s=>s.replace(/Φ|K|λ|\by\b|先验|似然|b\.sum\(\)/g,m=>on.has(m)||(m==='b.sum()'&&on.has('分母'))?`<i>${m}</i>`:m);
  const L=[['w = solve(Φ.T @ K @ Φ + λ * I, Φ.T @ K @ y)','画线',o.note1],['b = 先验 * 似然; b = b / b.sum()','改主意',o.note2]];
  el.innerHTML=L.map(([c,n,t],k)=>`<div class="l${(o.line||3)&(k+1)?' on':''}"><code>${tk(c)}</code><span><b>${n}</b>${t?'　'+t:''}</span></div>`).join('');
};

/* ---------- 代码面板：复制出去就能跑，跑出来就是页面上的数 ---------- */
// L：[[代码, 注释, 是不是现在算的, 名字], ...]；on：要高亮的名字；btn：复制按钮
PG.code=(el,L,on,o={})=>{NV.code(el,L,L.map((l,i)=>on.includes(l[3])?i:-1).filter(i=>i>=0),o);el.dataset.src=L.map(l=>l[0]+(l[1]?(l[0]?'  ':'')+l[1]:'')).join('\n')};
PG.copy=(btn,el)=>btn.addEventListener('click',async()=>{
  const t=el.dataset.src||el.textContent,back=btn.textContent;let ok=false;
  try{await navigator.clipboard.writeText(t);ok=true}catch(_){const a=document.createElement('textarea');a.value=t;a.style.cssText='position:fixed;opacity:0';document.body.append(a);a.select();try{ok=document.execCommand('copy')}catch(e){}a.remove()}
  btn.textContent=ok?'复制好了':'复制不了，手动选吧';setTimeout(()=>btn.textContent=back,1600);
});

/* ---------- 小图表：左上角的小图，前后各层共用 ---------- */
// 按显示宽度画，字号不跟着缩。o：w、h（宽 280 时的高）、x:[lo,hi] y:[lo,hi]、log（横轴取对数）、xt yt（刻度：数或 [值, 文字]）、grid、
//    lines:[{p:[[x,y],...], c, w, dash, o, fill}]、bars:[{x0,x1,y,c,o}]、vs:[{x,c,dash,t}]、dots:[{x,y,c,r}]、segs:[{x0,x1,y,c,w}]
PG.chart=(svg,o)=>{
  const W=o.w||svg.clientWidth||280,H=Math.round((o.h||130)*clamp(W/280,.7,1)),l=o.l===undefined?34:o.l,r=W-(o.r||12),b=H-(o.b===undefined?17:o.b),t=o.t||10,lg=o.log?Math.log:v=>v;
  const X=v=>l+(lg(v)-lg(o.x[0]))/(lg(o.x[1])-lg(o.x[0]))*(r-l),Y=v=>b-(clamp(v,Math.min(o.y[0],o.y[1]),Math.max(o.y[0],o.y[1]))-o.y[0])/(o.y[1]-o.y[0])*(b-t),f=v=>v.toFixed(1);
  let h=`<line x1="${l}" x2="${r}" y1="${b}" y2="${b}" stroke="#334155"/>`;
  (o.yt||[]).forEach(q=>{const [v,s]=Array.isArray(q)?q:[q,q];h+=`<text x="${l-4}" y="${f(Y(v)+3)}" text-anchor="end" fill="#64748B">${s}</text>`;if(o.grid)h+=`<line x1="${l}" x2="${r}" y1="${f(Y(v))}" y2="${f(Y(v))}" stroke="#1E293B"/>`});
  (o.xt||[]).forEach(q=>{const [v,s]=Array.isArray(q)?q:[q,q];const e=X(v)>r-16&&String(s).length>3;h+=`<text x="${f(e?W-3:clamp(X(v),l+4,r-2))}" y="${H-3}" text-anchor="${e?'end':'middle'}" fill="#64748B">${s}</text>`});
  (o.bars||[]).forEach(q=>h+=`<rect x="${f(X(q.x0)+.4)}" y="${f(Y(q.y))}" width="${f(Math.max(.6,X(q.x1)-X(q.x0)-.8))}" height="${f(Math.max(0,b-Y(q.y)))}" fill="${q.c}" fill-opacity="${q.o===undefined?.8:q.o}"/>`);
  (o.lines||[]).forEach(q=>{if(!q.p.length)return;const p=q.p.map(([x,y])=>f(X(x))+','+f(Y(y))).join(' ');if(q.fill)h+=`<polygon points="${f(X(q.p[0][0]))},${b} ${p} ${f(X(q.p[q.p.length-1][0]))},${b}" fill="${q.c}" fill-opacity="${q.fill}"/>`;h+=`<polyline points="${p}" fill="none" stroke="${q.c}" stroke-width="${q.w||1.6}" stroke-opacity="${q.o===undefined?1:q.o}" stroke-linejoin="round"${q.dash?` stroke-dasharray="${q.dash}"`:''}/>`});
  (o.segs||[]).forEach(q=>h+=`<line x1="${f(X(q.x0))}" x2="${f(X(q.x1))}" y1="${f(Y(q.y))}" y2="${f(Y(q.y))}" stroke="${q.c}" stroke-width="${q.w||1}"/>`);
  (o.vs||[]).forEach(q=>{h+=`<line x1="${f(X(q.x))}" x2="${f(X(q.x))}" y1="${t}" y2="${b}" stroke="${q.c}" stroke-width="${q.w||1.4}"${q.dash?` stroke-dasharray="${q.dash}"`:''}/>`;if(q.t)h+=`<text x="${f(clamp(X(q.x)+(q.dx||4),l,r-4))}" y="${t+(q.dy||8)}" fill="${q.c}" text-anchor="${q.a||'start'}">${q.t}</text>`});
  (o.dots||[]).forEach(q=>h+=`<circle cx="${f(X(q.x))}" cy="${f(Y(q.y))}" r="${q.r||3.4}" fill="${q.c}"/>`);
  svg.setAttribute('viewBox',`0 0 ${W} ${H}`);svg.innerHTML=h;
};

/* ---------- 一页课的骨架：步骤、小实验、讲解面板、代码面板、镜头都在这里接好，页面只管写内容和画面 ---------- */
// o：n 第几层；steps、exps；groups 全部分组，base 里的一开始就在、不用等；
//    build() 建 3D，返回舞台；enter(步骤, {anim, intro, exp}) 换场景：改设置、摆企鹅；draw() 重画跟着设置变的东西；ui() 读数和控件；
//    code() 代码行；two() 两行代码条；own:{名字: () => HTML} 讲解面板里的按钮；inset(名字, svg, 文字元素) 左上角的小图；stop() 停掉正在放的动画
// 一步：{t 标题, on 出场的分组, cam() 取景, d 讲解, f() 式子, fw 往后看, code 要高亮的代码（名字数组或函数）, own, inset}；小实验多写 no 第几个、step 挂在哪一步
PG.tall=()=>document.querySelector('#stage').clientWidth<520;             // 窄屏：右边的东西挪到下面
PG.lesson=o=>{
  const $=s=>document.querySelector(s),X={cur:0,exp:null,S:null,ctl:null},timers=[],val=v=>typeof v==='function'?v():v,TALL=PG.tall();let first=true,last=0,pend=0;
  X.sc=()=>X.exp?o.exps[X.exp]:o.steps[X.cur];
  X.is=k=>X.exp===k||!X.exp&&X.cur===k;                                    // 现在是不是第 k 步，或名叫 k 的小实验
  X.at=(f,s)=>timers.push(setTimeout(f,s*1000));
  X.clear=()=>{timers.forEach(clearTimeout);timers.length=0;if(o.stop)o.stop()};
  X.vis=g=>!!X.S&&X.S.group(g).vis;
  X.formulas=()=>{$('#sf').innerHTML=X.sc().f().filter(t=>t&&t.say!=='').map(t=>t.eq?`<div class="eq">${t.eq}</div>`:t.say!==undefined?`<div class="say">${t.say}</div>`:`<div>${NV.tex(t)}</div>`).join('')};
  X.inset=()=>{const k=X.S&&val(X.sc().inset),el=$('#inset');el.hidden=!k;if(k)o.inset(k,$('#insetSvg'),$('#insetT'))};
  X.panel=()=>{
    last=NV.clock();const s=X.sc();$('#cnt').textContent=X.exp?`小实验 ${s.no} / ${Object.keys(o.exps).length}`:X.cur?`第 ${X.cur} 步 / 共 ${o.steps.length-1} 步`:'总览';
    $('#st').textContent=s.t;$('#sd').textContent=val(s.d);X.formulas();
    const w=$('#own');w.hidden=!s.own;if(s.own){const h=o.own[s.own]();if(w.dataset.h!==h){w.innerHTML=h;w.dataset.h=h}}
    $('#fw').innerHTML='<b>往后看：</b>';$('#fw').append(val(s.fw));
    PG.code($('#code'),o.code(),val(s.code),{alignTo:'commented',maxCol:TALL?24:46});PG.two($('#two'),o.two());
  };
  // 重画一遍；拖滑块时讲解面板隔一会儿才跟一次，停下来以后一定补上
  X.refresh=force=>{o.draw();X.inset();o.ui();if(force||NV.clock()-last>.12)X.panel();else if(!pend)pend=setTimeout(()=>{pend=0;X.panel()},140)};
  X.shows=anim=>{const on=val(X.sc().on),base=o.base||[];o.groups.forEach(g=>{const v=X.S.group(g).vis;if(!on.includes(g)){X.S.show(g,false);return}if(!v)X.S.show(g,true,!anim?-1:(base.includes(g)?0:.5)+(o.delay&&o.delay(g)||0))})};
  const land=(anim,intro)=>{if(X.S){X.S.clearSparks();X.shows(anim);if(o.after)o.after(X.sc(),{anim,intro});X.S.fly(X.sc().cam())}X.refresh(true);first=false};
  X.go=(i,{anim})=>{X.clear();X.cur=i;X.exp=null;const intro=i===0&&first&&!NV.RM&&!!X.S;o.enter(X.sc(),{anim:anim||intro,intro});land(anim||intro,intro)};
  X.goExp=k=>{X.clear();X.ctl.setPlay(false);X.exp=k;X.cur=o.exps[k].step;o.enter(X.sc(),{anim:true,exp:k});land(true);$('#stage').scrollIntoView({behavior:NV.RM?'auto':'smooth',block:'center'})};
  X.again=()=>X.exp?X.goExp(X.exp):X.ctl.go(X.cur);
  X.start=()=>{
    try{if(root.THREE&&THREE.OrbitControls&&root.NV&&root.MV){X.S=o.build();X.S.refit=()=>X.sc().cam();$('#load').remove()}}catch(e){X.S=null;console.error(e)}
    if(!X.S)$('#load').textContent='3D 视图加载失败，公式、代码和读数仍可使用。';
    X.ctl=NV.steps({steps:o.steps,dots:$('#dots'),prev:$('#prev'),next:$('#next'),play:$('#play'),onGo:X.go,dwell:o.dwell||13});
    PG.route($('#route'),o.n);PG.copy($('#copy'),$('#code'));X.ctl.start();
    $('#ov').addEventListener('click',()=>{X.ctl.setPlay(false);X.ctl.go(0)});const r=$('#bReset');if(r)r.addEventListener('click',X.again);
    document.querySelectorAll('[data-try]').forEach(b=>b.addEventListener('click',()=>X.goExp(b.dataset.try)));return X;
  };
  return X;
};

/* ---------- 路线：18 层加汇总层和支线，做好的能点。内容在 pgviz/route.js，每页和首页共用。here 是这一页的编号：层写数字，支线写 id ---------- */
PG.route=(el,here)=>{
  const e=NV.esc,all=[...(root.ROUTE||[]),...(root.BRANCH?[{h:'支线：可以穿插着做',items:root.BRANCH}]:[])];
  el.innerHTML=all.map(g=>`<h3>${e(g.h)}</h3>`+g.items.map(i=>{
    const at=i.n===here||i.id!==undefined&&i.id===here,n=typeof i.n==='number'?`第${i.n}层`:i.n,b=`<b>${n}</b><span><i>${e(i.t)}</i>：${e(i.q)}<em>${e(i.d)}${at?'（这一页）':''}</em><em>${root.ROUTE.lec(i)}</em></span>`;
    return at?`<p class="here">${b}</p>`:i.href?`<a href="${i.href}">${b}</a>`:`<p class="soon">${b}</p>`}).join('')).join('');
};

root.PG=PG;
})(typeof window!=='undefined'?window:this);
