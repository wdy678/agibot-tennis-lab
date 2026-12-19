import * as THREE from 'three';
import {OrbitControls} from './vendor/OrbitControls.js';
const $=id=>document.getElementById(id);
try{
const res=await fetch('./replay.json');if(!res.ok)throw Error('无法读取仿真数据');const data=await res.json();
const stage=$('stage'),renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setClearColor(0xedf2f7);renderer.outputColorSpace=THREE.SRGBColorSpace;stage.prepend(renderer.domElement);
const scene=new THREE.Scene();scene.add(new THREE.HemisphereLight(0xffffff,0x8b9cae,2.3));const light=new THREE.DirectionalLight(0xffffff,2.4);light.position.set(2,-1,4);scene.add(light);
const camera=new THREE.PerspectiveCamera(40,1,.005,20);camera.up.set(0,0,1);const orbit=new OrbitControls(camera,renderer.domElement);orbit.enableDamping=true;orbit.zoomToCursor=true;orbit.minDistance=.07;orbit.maxDistance=6;
const grid=new THREE.GridHelper(3,30,0xaebfce,0xd7e0e8);grid.rotation.x=Math.PI/2;grid.position.z=.001;scene.add(grid);
const meshes=data.geoms.map(g=>{let geo;if(g.vertices){geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(g.vertices.flat(),3));geo.setIndex(g.faces.flat());geo.computeVertexNormals();}else if(g.type===2)geo=new THREE.SphereGeometry(g.size[0],32,20);else if(g.type===5){geo=new THREE.CylinderGeometry(g.size[0],g.size[0],2*g.size[1],24);geo.rotateX(Math.PI/2);}else if(g.type===6)geo=new THREE.BoxGeometry(...g.size.map(x=>x*2));else geo=new THREE.SphereGeometry(.001,8,6);
 const color=g.ball?0xe49a34:new THREE.Color(...g.rgba.slice(0,3));const mesh=new THREE.Mesh(geo,new THREE.MeshStandardMaterial({color,roughness:.67,metalness:.04,side:THREE.DoubleSide}));scene.add(mesh);return mesh;});
const ballIndex=data.geoms.findIndex(g=>g.ball);let clip,t=2.8,playing=false,end=4,last=performance.now(),trail,refLine,ring,oldTrail;
const names={vertical_finer:'优化释放 · 0.25 ms（默认）',vertical_fine:'优化释放 · 0.5 ms 复核',vertical_finest:'优化释放 · 0.125 ms 复核',slow_sdk_finer:'减速版 · 0.25 ms 复核',slow_sdk_fine:'减速版 · 0.5 ms 复核',slow_sdk:'减速版 · 2 ms 初测',original:'仿真原速 · 0.5 ms 对照'};
for(const id of ['vertical_finer','vertical_fine','vertical_finest','slow_sdk_finer','slow_sdk_fine','slow_sdk','original']){const opt=document.createElement('option');opt.value=id;opt.textContent=names[id];$('clip').append(opt);}
const fmt=(x,n=2)=>x==null?'未发生':Number(x).toFixed(n);
function metric(label,value,unit=''){return `<div class="metric"><span>${label}</span><strong>${value} <small>${unit}</small></strong></div>`;}
function view(kind){let tar,pos;if(kind==='full'){tar=[.12,.02,.95];pos=[2.4,2.5,1.85];}else if(kind==='hand'){tar=clip.metrics.reference_xyz_m;pos=[tar[0]+.31,tar[1]+.34,tar[2]-.13];}else{const p=clip.metrics.reference_xyz_m;tar=[p[0],p[1],p[2]-.70];pos=[p[0]+2.25,p[1]+1.6,p[2]+.35];}orbit.target.set(...tar);camera.position.set(...pos);orbit.update();}
function select(id){clip=data.clips.find(c=>c.id===id);end=clip.metrics.first_nonhand_contact?.time_s??6;t=2.8;playing=false;$('play').textContent='播放释放';$('time').max=end;$('time').step=clip.metrics.physics_dt_s;$('csv').href=`./${id}_ball.csv`;
 for(const o of [trail,refLine,ring,oldTrail])if(o){scene.remove(o);o.geometry.dispose();o.material.dispose();}
 const pts=clip.signals.filter((r,i)=>r[0]>=3&&r[0]<=end&&i%Math.max(1,Math.round(.002/clip.metrics.physics_dt_s))===0).map(r=>new THREE.Vector3(r[1],r[2],r[3]));
 trail=new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),new THREE.LineBasicMaterial({color:0x13866a}));trail.userData.start=3;trail.userData.step=.002;scene.add(trail);
 const previous=data.clips.find(c=>c.id==='slow_sdk_finer');const oldPoints=previous.signals.filter((r,i)=>r[0]>=3&&r[0]<=previous.metrics.first_nonhand_contact.time_s&&i%8===0).map(r=>new THREE.Vector3(r[1],r[2],r[3]));oldTrail=new THREE.Line(new THREE.BufferGeometry().setFromPoints(oldPoints),new THREE.LineDashedMaterial({color:0xc97827,dashSize:.008,gapSize:.004,transparent:true,opacity:.8}));oldTrail.computeLineDistances();scene.add(oldTrail);
 const p=clip.metrics.reference_xyz_m;refLine=new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...p),new THREE.Vector3(p[0],p[1],0)]),new THREE.LineDashedMaterial({color:0x54a9c5,dashSize:.025,gapSize:.016}));refLine.computeLineDistances();scene.add(refLine);
 ring=new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(Array.from({length:64},(_,i)=>new THREE.Vector3(p[0]+.01*Math.cos(i/64*Math.PI*2),p[1]+.01*Math.sin(i/64*Math.PI*2),p[2]-.2))),new THREE.LineBasicMaterial({color:0x54a9c5}));scene.add(ring);
 const m=clip.metrics;$('metrics').innerHTML=metric('实际脱离时刻',fmt(m.detachment_s,4),'s')+metric('离手横向速度',fmt(m.lateral_speed_m_s,3),'m/s')+metric('下落 20 cm 偏差',fmt(m.lateral_error_20cm_mm,2),'mm');
 $('event').textContent=`3 秒持球${m.hold_ok?'成功':'失败'}，最大位移 ${fmt(m.hold_max_drift_mm)} mm。落地前${m.a3_ball_contact_before_floor?'碰到 A3':'未碰到 A3 或球拍'}；${m.hand_recontact_after_release?'有二次碰手':'没有二次碰手'}。`;
 $('state').textContent=`物理步长 ${m.physics_dt_s*1000} ms · 自由球`;
 const fine=data.clips.find(c=>c.id==='vertical_finer').metrics,other=data.clips.find(c=>c.id==='vertical_fine').metrics,finest=data.clips.find(c=>c.id==='vertical_finest').metrics;$('convergence').textContent=`优化版数值复核：0.5 / 0.25 / 0.125 ms 步长的 20 cm 偏差分别为 ${fmt(other.lateral_error_20cm_mm)} / ${fmt(fine.lateral_error_20cm_mm)} / ${fmt(finest.lateral_error_20cm_mm)} mm。不是实机精度保证。`;
 update();}
const qa=new THREE.Quaternion(),qb=new THREE.Quaternion();
function update(){const i=Math.min(Math.floor(t/data.pose_dt),clip.poses.length-1),j=Math.min(i+1,clip.poses.length-1),alpha=(t-i*data.pose_dt)/data.pose_dt;
 meshes.forEach((mesh,k)=>{const a=clip.poses[i][k],b=clip.poses[j][k];mesh.position.set(a[0]+alpha*(b[0]-a[0]),a[1]+alpha*(b[1]-a[1]),a[2]+alpha*(b[2]-a[2]));qa.set(a[4],a[5],a[6],a[3]);qb.set(b[4],b[5],b[6],b[3]);mesh.quaternion.copy(qa).slerp(qb,alpha);});
 const dt=clip.metrics.physics_dt_s,si=Math.min(Math.floor(t/dt),clip.signals.length-1),sj=Math.min(si+1,clip.signals.length-1),f=(t-si*dt)/dt,a=clip.signals[si],b=clip.signals[sj];const xyz=[1,2,3].map(k=>a[k]+f*(b[k]-a[k]));meshes[ballIndex].position.set(...xyz);
 oldTrail.visible=$('compare').checked&&clip.id!=='slow_sdk_finer';trail.visible=$('trail').checked;trail.geometry.setDrawRange(0,Math.max(0,Math.min(trail.geometry.attributes.position.count,Math.floor((t-3)/.002)+1)));
 $('time').value=t;$('clock').textContent=`${t.toFixed(4)} / ${end.toFixed(3)} s`;
 const detached=clip.metrics.detachment_s!=null&&t>=clip.metrics.detachment_s;let phase=t<3?'保持握球':detached?'自由下落':'张指 / 接触中';if(t>=end-.00001)phase='首次接触地面';if(!clip.metrics.hold_ok&&t<3)phase='持球阶段失稳';$('phase').textContent=phase;
 const v=Math.hypot(a[4],a[5]);$('live').textContent=`球心高度 ${xyz[2].toFixed(3)} m · 横向速度 ${v.toFixed(3)} m/s · 手部接触 ${Math.round(a[7])} 处`;
}
$('clip').onchange=()=>{select($('clip').value);};$('time').oninput=()=>{playing=false;$('play').textContent='继续播放';t=+$('time').value;update();};
$('play').onclick=()=>{if(t>=end)t=2.8;playing=!playing;$('play').textContent=playing?'暂停':'继续播放';};$('restart').onclick=()=>{t=0;playing=true;$('play').textContent='暂停';};
for(const [id,key] of [['detach','detachment_s'],['plane','plane_time_s']])$(id).onclick=()=>{const time=clip.metrics[key];if(time!=null){playing=false;t=time;$('play').textContent='继续播放';update();}};
for(const id of ['full','hand','drop'])$(id).onclick=()=>view(id);
$('ghost').onchange=()=>meshes.forEach((m,i)=>{if(!data.geoms[i].ball){m.material.transparent=$('ghost').checked;m.material.opacity=$('ghost').checked?.23:1;m.material.depthWrite=!$('ghost').checked;}});
$('trail').onchange=update;$('compare').onchange=update;
const ray=new THREE.Raycaster(),pointer=new THREE.Vector2();renderer.domElement.ondblclick=e=>{const r=renderer.domElement.getBoundingClientRect();pointer.set((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1);ray.setFromCamera(pointer,camera);const hit=ray.intersectObjects(meshes);if(hit.length)orbit.target.copy(hit[0].point);};
function resize(){const w=stage.clientWidth,h=stage.clientHeight;renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();}new ResizeObserver(resize).observe(stage);resize();select('vertical_finer');view('full');
function tick(now){const delta=Math.min((now-last)/1000,.1);last=now;if(playing){t=Math.min(end,t+delta*+$('speed').value);if(t>=end){playing=false;$('play').textContent='重播释放';}update();}orbit.update();renderer.render(scene,camera);requestAnimationFrame(tick);}requestAnimationFrame(tick);

const c=data.comparison;$('improvement').innerHTML=`<b>20 cm 偏差减少 ${fmt(c.reduction_percent,0)}%</b><br>旧版 ${fmt(c.baseline.lateral_error_20cm_mm)} → 新版 ${fmt(c.optimized.lateral_error_20cm_mm)} mm`;
$('robustness').textContent=`12 组相同小扰动：平均偏差 ${fmt(c.perturbations.baseline.error_mean_mm)} → ${fmt(c.perturbations.optimized.error_mean_mm)} mm，新版最大 ${fmt(c.perturbations.optimized.error_max_mm)} mm。球心各轴 ±0.2 mm、主动关节 ±0.002 rad；未扰动摩擦或质量。`;
const svg=$('chart');const base=data.clips.find(x=>x.id==='slow_sdk_finer'),best=data.clips.find(x=>x.id==='vertical_finer');
let markup='<rect width="236" height="228" rx="10" fill="#fffffff2"/><text x="14" y="22" font-size="12" fill="#29485d">优化前后 · 前 20 cm 下落</text>';
for(let x=0;x<=20;x+=5){let px=35+x*8;markup+=`<path d="M${px} 40V176" stroke="#dde5eb"/><text x="${px}" y="192" text-anchor="middle" font-size="10" fill="#61798c">${x}</text>`;}
for(let y=0;y<=20;y+=10){let py=40+y*6.8;markup+=`<path d="M35 ${py}H195" stroke="#dde5eb"/><text x="27" y="${py+3}" text-anchor="end" font-size="10" fill="#61798c">${y}</text>`;}
for(const [x,color] of [[base,'#c97827'],[best,'#13866a']]){const p=x.metrics.reference_xyz_m;const points=x.signals.filter((r,i)=>r[0]>=3&&r[0]<=x.metrics.plane_time_s&&i%8===0).map(r=>`${35+Math.hypot(r[1]-p[0],r[2]-p[1])*1000*8},${40+(p[2]-r[3])*100*6.8}`);markup+=`<polyline points="${points.join(' ')}" fill="none" stroke="${color}" stroke-width="2.5"/>`;}
markup+='<text x="14" y="211" font-size="10" fill="#61798c">横向偏差 mm / 下落 cm · 比例放大</text>';svg.innerHTML=markup;
document.body.dataset.ready='true';
}catch(e){$('error').textContent=String(e)+'\n请通过本地服务器打开本页。';$('phase').textContent='载入失败';console.error(e);}
