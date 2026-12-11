"use strict";
const key=document.querySelector('meta[name="minigo-api-key"]').content;
const session=(()=>{
  const fresh=crypto.randomUUID();
  try{
    const reload=performance.getEntriesByType("navigation")[0]?.type==="reload";
    const value=(reload&&sessionStorage.getItem("minigo-tab"))||fresh;
    sessionStorage.setItem("minigo-tab",value);return value;
  }catch{return fresh}
})();
const $=id=>document.getElementById(id);
function put(node,value){
  const next=String(value);
  if(node.textContent===next)return;
  if(node.firstChild?.nodeType===3&&node.childNodes.length===1)node.firstChild.data=next;
  else node.textContent=next;
}
function prop(node,key,value){if(node[key]!==value)node[key]=value}
const dashboard=document.querySelector(".dashboardNav");
new ResizeObserver(()=>document.documentElement.style.setProperty("--dashboard-height",dashboard.offsetHeight+"px")).observe(dashboard);
let game=null,busy=false,running=false,trainingChanging=null,watchTimer,trainTimer,job={},benchmark=false,trainNext=false,cores=1;
const COLS="ABCDEFGHJKLMNOPQRST";
let trainingView=false,replay=null,replayStep=0,replayPaused=false,replayId=0,queuedReplay=null;
let lanes=[],laneIndex=0,liveView=false,liveId=null,liveSnapshot=null,replayFetched=0,livePage=0;
function showLive(data){
  if(!liveView||!data)return;
  liveSnapshot=data;
  livePage=data.page??0;
  const id=data.id+":"+livePage;
  if(liveId!==id||lanes.length!==data.lanes.length){
    liveId=id;setupLanes({lanes:data.lanes},true);
  }
  for(const [i,r] of data.lanes.entries()){
    const l=lanes[i];
    const frame=r.game_id+":"+r.moves;
    if(l.painted!==frame)paintLane(l,Array.from(r.board,v=>v==="0"?0:Number(v)-2),frame);
    const title=((data.offset??0)+i+1)+" 路"+(r.saved?" · 棋谱 #"+r.version:"");
    put(l.title,title);prop(l.button,"title",title);
    put(l.sub,r.moves+" 手 · 已存 "+r.played+" 局"+(r.saved?" · 结束":r.interrupted?" · 中断未保存":r.done?" · 正在保存":r.moves?"":r.active?" · 开局中":" · 等待"));
  }
}
function replayLength(){return replay?Math.max(replay.moves.length,...lanes.map(l=>l.moves.length)):0}
function setupLanes(data,live=false){
  laneIndex=0;
  lanes=(live?(data.lanes||[]):data.lanes?.length?data.lanes:[data]).map((l,i)=>{
    const button=document.createElement(live?"div":"button"),title=document.createElement("strong"),sub=document.createElement("small"),canvas=document.createElement("canvas");
    button.className="lane";title.textContent=((l.lane??i)+1)+" 路"+(l.version?" · #"+l.version:"");button.title="第 "+((l.lane??i)+1)+" 路"+(l.version?" · 第 "+l.version+" 局":"");
    canvas.width=canvas.height=190;
    button.append(title);button.append(canvas);button.append(sub);
    if(!live)button.onclick=()=>{laneIndex=i;replayGame();render()};
    return {...l,title,sub,button,canvas,buffer:new Int8Array(361),at:-1,painted:-1};
  });
  $("lanesGrid").classList.toggle("many",lanes.length>16);
  $("lanesGrid").replaceChildren(...lanes.map(l=>l.button));
}
function laneBoard(l,step){
  if(l.frames)return Array.from(l.frames[step],v=>v==="0"?0:Number(v)-2);
  if(l.at>step){l.buffer.fill(0);l.at=0}
  if(l.at<0)l.at=0;
  while(l.at<step){for(const [i,v] of l.deltas[l.at])l.buffer[i]=v;l.at++}
  return l.buffer;
}
function paintLane(l,b,at){
  if(l.painted===at)return;
  l.painted=at;
  const c=l.canvas.getContext("2d");if(!c)return;
  c.fillStyle="#eaf2fe";c.fillRect(0,0,190,190);
  c.beginPath();c.strokeStyle="#506990";c.lineWidth=.65;
  for(let n=0;n<19;n++){let x=5+n*10;c.moveTo(5,x);c.lineTo(185,x);c.moveTo(x,5);c.lineTo(x,185)}
  c.stroke();
  for(let i=0;i<361;i++){
    const v=b[i];if(!v)continue;
    c.beginPath();c.arc(5+i%19*10,5+Math.floor(i/19)*10,4.35,0,Math.PI*2);
    c.fillStyle=v===1?"#16233c":"#fff";c.fill();c.strokeStyle=v===1?"#0c172d":"#7b8faf";c.stroke();
  }
}
function resultName(g){return g.winner===1?"黑胜":g.winner===-1?"白胜":g.winner===null||(g.winner===0&&g.moves.length>=750&&!g.moves.slice(-2).every(m=>m[1]===361))?"达到手数上限，未判胜负":"和棋"}
function replayGame(){
  const target=lanes[laneIndex]||replay;
  for(const [i,l] of lanes.entries()){
    const at=Math.min(replayStep,l.moves.length),done=at===l.moves.length;
    l.button.classList.toggle("selected",i===laneIndex);
    paintLane(l,laneBoard(l,at),at);
    put(l.sub,at+"/"+l.moves.length+" 手"+(done?(" · "+resultName(l)):""));
  }
  const at=Math.min(replayStep,target.moves.length);
  const m=target.moves[at-1], done=at===target.moves.length, last=m?.[1];
  const coord=last===361?"停一手":last===undefined?"":COLS[last%19]+(Math.floor(last/19)+1);
  const win=resultName(target);
  const note="第 "+target.version+" 局训练 · "+at+" / "+target.moves.length+" 手"+(done?" · "+win:coord?" · "+(m[0]===1?"黑 ":"白 ")+coord:"");
  game={mode:"training",board:laneBoard(target,at),last,done,note,saved:done?target.saved:null};
}
function clearRoute(){cells.forEach(cell=>delete cell.dataset.route);}
function goLabel(k){return k===361?"停一手":COLS[k%19]+(Math.floor(k/19)+1);}
async function animateSearch(before,after){
  const search=after.search;
  if(!search?.examples?.length||!$("routeAnimation").checked||window.matchMedia("(prefers-reduced-motion: reduce)").matches)return;
  game={...before,search};render();
  try{
    for(const [i,seq] of search.examples.entries()){
      clearRoute();
      for(const [j,k] of seq.entries())if(k<361&&j<3&&!cells[k].dataset.route)cells[k].dataset.route=String(j+1);
      put($("routeInfo"),"搜索回放 "+(i+1)+" / "+search.examples.length+"： "+seq.map(goLabel).join(" → "));
      await new Promise(resolve=>setTimeout(resolve,220));
    }
  }finally{clearRoute();}
}
function applyReplay(data){
  replay=data;replayId=data.version;queuedReplay=null;replayStep=0;
  setupLanes(data);replayGame();
}
function acceptReplay(data){
  if(!trainingView||liveView||!data||data.version<=Math.max(replayId,queuedReplay?.version??0))return;
  if(replay&&(replayPaused||replayStep<replayLength()))queuedReplay=data;
  else applyReplay(data);
}
for(let i=0;i<19;i++){const c=document.createElement("span"),r=document.createElement("span");c.textContent=COLS[i];r.textContent=i+1;$("cols").append(c);$("rows").append(r)}
const cells=Array.from({length:361},(_,i)=>{const b=document.createElement("button");b.type="button";b.className="point";if([3,9,15].includes(i%19)&&[3,9,15].includes(Math.floor(i/19)))b.classList.add("star");b.addEventListener("click",()=>Array.isArray(game?.dead)?act("mark-dead",{move:i}):act("move",{move:i,think:$("think").checked,rank_all:$("rankAll").checked}));$("board").append(b);return b});
function speeds(){
  const perf=job.speed;
  if(!perf?.latest){
    put($("latestSpeed"),"等待当前模式的测速数据。");
    prop($("speedTable"),"hidden",true);
    delete $("speedTable").dataset.last;
    return;
  }
  const x=perf.latest;
  put($("latestSpeed"),(x.partial?"停训收尾（不计平均）：":x.continuous?"最近时段：":"旧版批次：")+x.batch+" 局 / "+x.seconds+" 秒 · "+x.rate+" 局/分钟"+(x.valid_rate==null?"":" · 有结果 "+x.valid_rate+" 局/分钟"));
  const entries=Object.entries(perf.valid_modes||perf.modes||{});
  prop($("speedTable"),"hidden",Boolean(!entries.length));
  const key=JSON.stringify(entries);
  if($("speedTable").dataset.last===key)return;
  $("speedTable").dataset.last=key;
  $("speedTable").replaceChildren(...entries.map(([mode,rates])=>{
    const d=document.createElement("div"),v=document.createElement("b"),caption=document.createElement("span");
    d.className="stat";
    v.textContent=(rates.reduce((a,b)=>a+b,0)/rates.length).toFixed(1);
    caption.textContent=mode+" 路 · "+rates.length+(perf.continuous?" 个时段有效局均值":" 批旧版均值")+"（局/分钟）";
    d.append(v);d.append(caption);return d;
  }));
}
function render(){
  speeds();
  const bar=$("quickBar"), actions=$("trainingActions"), replayTools=$("replayControls");
  prop(bar,"hidden",Boolean(!trainingView));
  $("workspace").classList.toggle("monitor",trainingView&&!liveView);
  $("workspace").classList.toggle("live-monitor",liveView);
  prop($("focusBoard"),"hidden",liveView);
  prop($("liteLiveWrap"),"hidden",!liveView);
  prop($("zoomLink"),"hidden",liveView);
  prop($("gameActions"),"hidden",Boolean(trainingView||game?.mode==="watch"));
  const actionHome=trainingView?bar:$("trainingHome");
  const controlHome=trainingView?bar:$("replayHome");
  if(actions.parentNode!==actionHome)actionHome.append(actions);
  if(replayTools.parentNode!==controlHome)controlHome.append(replayTools);
  const p=game?.mode==="play";
  const scoring=p&&Array.isArray(game.dead);
  const dead=new Set(scoring?game.dead:[]);
  $("play").classList.toggle("active",p);
  $("watch").classList.toggle("active",game?.mode==="watch"&&!trainingView);
  $("trainingView").classList.toggle("active",trainingView&&!liveView);
  $("liveView").classList.toggle("active",liveView);
  prop($("replayControls"),"hidden",Boolean(!trainingView||liveView||!replay));
  put($("pauseReplay"),replayPaused?"继续":"暂停");
  prop($("parallelPanel"),"hidden",Boolean(!trainingView));
  prop($("lanesGrid"),"hidden",Boolean(liveView?!liveSnapshot:!replay));
  const liveTotal=liveSnapshot?.total_lanes??lanes.length;
  const pageSize=liveSnapshot?.page_size??64, offset=liveSnapshot?.offset??0;
  prop($("lanePager"),"hidden",!liveView||liveTotal<=pageSize);
  prop($("lanePrev"),"disabled",offset===0);
  prop($("laneNext"),"disabled",offset+lanes.length>=liveTotal);
  put($("laneRange"),"第 "+(offset+1)+"–"+(offset+lanes.length)+" 路 / 共 "+liveTotal+" 路");
  put($("lanesTitle"),lanes.length?(liveView?liveTotal+" 路训练 · 已存 "+(liveSnapshot?.saved_total??0)+" 局":lanes.length+" 路实际训练棋局"):(liveView?"等待训练棋局…":"暂无训练回放"));
  put($("lanesNote"),liveView?"各路独立轮换。画面实时更新，可能跳过几手。":"点小棋盘放大。可调速或拖动进度回看。");
  prop($("replaySeek"),"max",String(trainingView&&!liveView?replayLength():0));
  prop($("replaySeek"),"value",String(trainingView&&!liveView?replayStep:0));
  for(const id of ["play","watch","liveView","trainingView","fresh"])prop($(id),"disabled",Boolean(busy));
  prop($("pass"),"hidden",Boolean(scoring));
  prop($("pass"),"disabled",Boolean(busy||!p||game.done||scoring));
  prop($("confirmScore"),"hidden",!scoring);
  prop($("confirmScore"),"disabled",busy);
  prop($("thinkingControls"),"hidden",Boolean(!p||scoring));
  prop($("think"),"disabled",Boolean(busy));
  prop($("rankAll"),"disabled",Boolean(busy||!$("think").checked));
  prop($("routeAnimation"),"disabled",Boolean(busy));
  if(p){
    const t=game.search;
    for(const [id,value] of [["legalMetric",t?.legal],["candidateMetric",t?.candidates],["routeMetric",t?.distinct],["replyMetric",t?.traced_replies]])put($(id),value??"—");
    put($("searchInfo"),busy&&$("think").checked?"正在推演走法…":t?"模拟 "+t.simulations+" 次 · "+t.ms+" 毫秒":"只影响人机对弈，不影响自动训练。");
    if(!busy)put($("routeInfo"),t?"AI 选了 "+goLabel(t.chosen)+"。轮到你时，共有 "+t.next_legal+" 个合法选择（含停一手）。":"先在棋盘上落一颗黑子。");
  }
  const stopping=trainingChanging==="train-stop"||(!running&&job.busy&&job.kind==="train");
  put($("train"),stopping?"正在停止…":trainingChanging==="train-start"?"正在开始…":running?"停止自动训练":"开始自动训练");
  prop($("train"),"disabled",Boolean(trainingChanging||stopping||job.busy&&job.kind!=="train"));
  for(const id of ["bench","kataReview","kataBench","strength","endgame","kataTeach","kataStrength","kataTerritory","gumbelCheck","rescueBuild"])prop($(id),"disabled",Boolean(busy||job.busy||running||trainingChanging));
  const xStrength=job.strength;
  const sp=job.strength_progress;
  if(job.kind==="strength"&&job.busy)put($("strengthResult"),"在同样开局和搜索设置下换色对测…"+(sp?" "+sp[0]+"/"+sp[1]+" 局":""));
  else if(job.kind==="strength"&&job.error)put($("strengthResult"),job.error);
  else if(xStrength){
    const x=xStrength;
    put($("strengthResult"),[x.version+" 局版 vs 固定基准 "+x.baseline_version+" 局版", x.won+" 胜 / "+x.lost+" 负 / "+x.draw+" 和 / "+x.timeout+" 未判 · "+x.games.length+" 局", "黑白各半 · 每手 "+x.visits+" 次试算 · 小样本，不等于真人段位"].join("\n"));
  }
  if(job.kind==="endgame"&&job.busy)put($("endgameResult"),"正在重放最近的训练棋谱…");
  else if(job.kind==="endgame"&&job.error)put($("endgameResult"),job.error);
  else if(job.endgame){
    const y=job.endgame;
    put($("endgameResult"),"抽查 "+y.games+" 局 · 双方停手 "+y.ended+" 局 · 中位 "+y.median_moves+" 手 · 最长 "+y.longest+" 手 · 填已活单眼 "+y.eyes+" 次"+(y.invalid?" · 无法重放 "+y.invalid+" 局":""));
  }
  const lead=n=>n===0?"黑白相当":(n>0?"黑":"白")+"领先 "+Math.abs(n).toFixed(1);
  if(job.kind==="kata-review"&&job.busy)put($("kataResult"),"KataGo 正在分析最近一盘人机棋谱…");
  else if(job.kind==="kata-bench"&&job.busy)put($("kataResult"),"现役 MiniGo 正和 KataGo 换色对弈，两局结束后出结果…");
  else if(job.kind==="kata-review"&&job["kata-review"]&&!job.error){
    const x=job["kata-review"];
    const rows=x.swings.map(y=>y.before+"–"+y.after+" 手："+(y.change>=0?"黑":"白")+"方形势改善 "+Math.abs(y.change).toFixed(1)+" 分；末端 "+lead(y.lead)+(y.hint==="—"?"":"；区间起点建议 "+y.next+"下 "+y.hint));
    put($("kataResult"),[x.file,"抽查 "+x.points+" 个局面 · 每局面最多 "+x.visits+" 次试算 · 末盘估计 "+lead(x.ending),...rows].join("\n"));
  }else if(job.kind==="kata-bench"&&job["kata-bench"]&&!job.error){
    const x=job["kata-bench"];
    put($("kataResult"),["MiniGo 现役 "+x.version+" 局版（不改模型，不能换算真人段位）",...x.games.map(y=>"MiniGo 执"+y.color+" · "+y.moves+" 手 · "+(y.result==null?"未分胜负":y.result>0?"MiniGo 胜":y.result<0?"KataGo 胜":"和棋")+" · 黑 "+y.black+"／白 "+y.white)].join("\n"));
  }else if((job.kind==="kata-review"||job.kind==="kata-bench")&&job.error)put($("kataResult"),job.error);
  const coaching=job.kind==="kata-teach"||job.kind==="kata-strength";
  if(coaching&&job.busy){
    const c=job.coach_progress;
    put($("coachResult"),(job.kind==="kata-teach"?"KataGo 分析走错的局面…":"教学候选与原模型换色对测…")+(c?" "+c[0]+"/"+c[1]:""));
  }else if(coaching&&job.error)put($("coachResult"),job.error);
  else if(job["kata-teach"]){
    const t=job["kata-teach"], x=job["kata-strength"];
    put($("coachResult"),["源模型 "+t.version+" 局版 · 教学 "+t.train+" 个局面 · 独立棋谱验证 "+t.validation+" 个局面",
      "验证中，老师推荐点的概率 "+t.before.mass+"% → "+t.after.mass+"%；首选命中 "+t.before.hits+" → "+t.after.hits+"（不是棋力胜率）",
      x&&x.version===t.version&&(x.coach_id??null)===(t.id??null)?"候选对原模型："+x.won+" 胜 / "+x.lost+" 负 / "+x.draw+" 和 / "+x.timeout+" 未判":"尚未对测实验候选。","未替换现役。"].join("\n"));
  }
  const ep=job.experiment_progress;
  const tag=ep?" "+ep[0]+"/"+ep[1]:"";
  if(job.kind==="gumbel-check"&&job.busy)put($("gumbelResult"),"相同模型和搜索预算，正在换色对测…"+tag);
  else if(job.kind==="gumbel-check"&&job.error)put($("gumbelResult"),job.error);
  else if(job["gumbel-check"]){
    const g=job["gumbel-check"];
    put($("gumbelResult"),"Gumbel · "+g.version+" 局版同模型 · "+g.won+" 胜 / "+g.lost+" 负 / "+g.draw+" 和 / "+g.timeout+" 未判 · 每次抽样 "+(g.visits??8)+" 次试算");
  }
  if(job.kind==="kata-territory"&&job.busy)put($("territoryResult"),"KataGo 正在标注领地和估计目差…"+tag);
  else if(job.kind==="kata-territory"&&job.error)put($("territoryResult"),job.error);
  else if(job["kata-territory"]){
    const z=job["kata-territory"];
    put($("territoryResult"),["领地目差实验候选 · "+z.train+" 个训练 / "+z.validation+" 个留出局面",
    "相对 KataGo：领地平均误差 "+z.ownership_neutral+" → "+z.ownership_mae+"（前者为全猜中立）",
    "目差平均误差 "+z.area_mae+" → "+z.lead_mae+" 目（前者为当前盘面数子；越低越好）","未替换现役，不代表棋力提升。"].join("\n"));
  }
  const bank=job.rescue_summary,rq=job.rescue_progress;
  const rescueBusy=job.kind==="rescue-build"||job.kind==="rescue-check";
  prop($("rescueCheck"),"disabled",Boolean(!bank||busy||job.busy||running||trainingChanging));
  if(rescueBusy&&job.busy)put($("rescueResult"),(job.kind==="rescue-build"?"扫描棋谱、双预算复核…":"训练对照并换色对测…")+(rq?.[1]?" "+rq[0]+"/"+rq[1]:""));
  else if(rescueBusy&&job.error)put($("rescueResult"),job.error);
  else if(bank){
    const summary=["扫描 "+bank.scanned+" 盘 · KataGo 复核 "+bank.reviewed+" 题 · 通过 "+bank.train+" 道训练题／"+bank.validation+" 道验证题"];
    for(const e of bank.example)summary.push("第 "+e.turn+" 手下了 "+e.missed+"，对手 "+e.reply+" 吃 "+e.stones+" 子；试救 "+e.save+"，KataGo 保守估计好 "+e.gain+" 目。");
    const v=job.rescue_report;
    if(v?.bank===bank.id){
      summary.push("留出题首选命中 "+v.control.hits+" → "+v.mixed_policy.hits+"／"+v.test+"；原策略对照 "+v.games.won+" 胜 "+v.games.lost+" 负 "+v.games.draw+" 和 "+v.games.timeout+" 未判。");
      if(v.games.won<=v.games.lost||v.mixed_policy.hits<=v.control.hits)summary.push("本轮未证明变强，建议保持混题关闭。");
    }
    summary.push("验证题不进入日常训练；不会替换现役。");
    put($("rescueResult"),summary.join("\n"));
  }
  const countLocked=Boolean(running||job.busy||trainingChanging);
  const preset=$("lanes"), custom=$("customLanes");
  if(job.kind==="train"&&job.busy&&job.workers&&trainingChanging!=="train-start"){
    if(Array.from(preset.options).some(o=>o.value===String(job.workers)))prop(preset,"value",String(job.workers));
    else{prop(preset,"value","custom");prop(custom,"value",String(job.workers));}
  }
  prop(preset,"disabled",countLocked);
  prop(custom,"disabled",countLocked);
  prop($("customWrap"),"hidden",preset.value!=="custom");
  const requested=Number(preset.value==="custom"?custom.value:preset.value);
  for(const [id,flag] of [["gumbelTraining","gumbel"],["cacheTraining","cache"],["rescueTraining","rescue"]]){
    if(job.kind==="train"&&job.busy)prop($(id),"checked",Boolean(job[flag]));
    prop($(id),"disabled",countLocked||(id==="rescueTraining"&&!bank));
  }
  const wave=$("waveTraining");
  const waveEligible=Number.isInteger(requested)&&requested>=32&&job.device==="mps"&&job.workers_mode==="process";
  if(job.kind==="train"&&job.busy)prop(wave,"checked",Boolean(job.wave));
  else if(!waveEligible&&!trainingChanging)prop(wave,"checked",false);
  prop(wave,"disabled",countLocked||!waveEligible);
  const capacity=job.capacity??64;
  const cooperative=capacity===1024&&requested>=(job.cooperative_from??65)&&requested<=1024;
  prop($("laneLimit"),"hidden",!(cooperative||Number.isInteger(requested)&&requested>capacity&&requested<=1024));
  put($("laneLimit"),cooperative?"高并发模式：多盘同时在局，由少量进程交错推进；路数更多不一定更快。":"本机同时推进最多 "+capacity+" 局，其余路排队轮换；运行中不能改路数。");
  put($("coreInfo"),(job.workers_mode==="process"?"CPU 多进程 · ":"CPU 多线程 · ")+"评估 "+(job.device||"检测中").toUpperCase()+(job.learner_device?" · "+job.learner_device.toUpperCase()+" 后台学习":"")+" · 已更新 "+(job.model_updates||0)+" 次"+(job.loss==null?"":" · 最近训练损失 "+job.loss)+(job.teacher_samples?" · 已用教师样本 "+job.teacher_samples+" 次":"")+(job.rescue_samples?" · 已学漏救错题 "+job.rescue_samples+" 次":"")+(job.infer_batch?" · 平均每批 "+job.infer_batch+" 个棋盘":"")+(job.inference?.boards?" · 评分排队均值 "+job.inference.queue_ms+" ms":"")+(job.cache&&job.inference?.cache_requests?" · 评分复用 "+(job.inference.cache_hits+job.inference.cache_joined)+"/"+job.inference.cache_requests:"")+(job.wave_width>1?" · 搜索合批 "+(job.inference?.waves||0)+" 批":"")+" · 对弈快照 "+(job.preview_version||0)+" 局 · 现役 "+(job.champion_version||0)+" 局版");
  const f=job.inference;
  put($("perfInfo"),f?.boards&&f?.cpu_boards!=null?"累计评分：CPU "+f.cpu_boards+" 盘 · MPS "+f.mps_boards+" 盘 · 每批评分 "+f.forward_ms+" ms · 每次学习 "+f.learn_ms+" ms · 每批存档 "+f.save_ms+" ms"+(job.native_rules?" · CPU 快速查气":""):"等待本轮训练统计。");
  if(job.bench){const b=job.bench;put($("rating"),["候选快照："+b.version+" 局","对 PyTorch 现役（"+b.baseline_version+" 局版）："+b.baseline+"（12 局）","对初始 PyTorch（0 局版）："+b.initial+"（12 局）","黑白各半；不能换算真人段位。"].join("\n"));$("rating").style.whiteSpace="pre-line";}
  if(job.gate){put($("gate"),"最近晋级赛：候选 "+job.gate.version+" 局版 · "+job.gate.result+(job.gate.promoted?" · 已晋级":" · 维持现役"));}
  const q=job.qualification, gateText=q?" · 晋级赛 "+q.lanes+" 路 · "+q.completed+"/"+q.total+(q.waiting?" · 候选排队 "+q.waiting:""):"";
  if(stopping)put($("notice"),"正在停止，剩 "+(job.lanes_active||0)+" 局收尾，待保存 "+(job.pending_save||0)+" 局。未完成的晋级赛下次重跑。");
  else if(job.busy&&!$("notice").classList.contains("error"))put($("notice"),job.kind!=="train"?"后台分析正在运行，棋盘仍可使用。":"连续自我对弈 · "+(job.lanes_active||0)+"/"+(job.workers||1)+" 路 · 待保存 "+(job.pending_save||0)+" 局"+gateText);
  if(liveView)return;
  cells.forEach((b,i)=>{
    const v=game?.board[i]??0, code=COLS[i%19]+(Math.floor(i/19)+1);
    prop(b,"disabled",Boolean(busy||!p||game.done||(scoring?!v:!!v)));
    b.classList.toggle("last",i===game?.last);
    const marked=dead.has(i),sameStone=b.dataset.stone===String(v);
    if(!sameStone||marked!==b.classList.contains("dead")){
      b.classList.toggle("dead",marked);
      b.setAttribute("aria-label",code+(v===1?" 黑棋":v===-1?" 白棋":" 空位")+(marked?" · 死子":""));
    }
    if(sameStone)return;
    b.dataset.stone=String(v);
    b.classList.toggle("occupied",!!v);b.title=code;
    if(v){const s=document.createElement("span");s.className="stone "+(v===1?"black":"white");b.replaceChildren(s)}else b.replaceChildren();
  });
  if(game){put($("status"),game.note);put($("file"),game.saved?"棋谱已保存：训练数据 / 棋谱 / "+game.saved:"");}
}
let replayTimer;
function resetReplayTimer(){clearTimeout(replayTimer);replayTimer=undefined;}
function scheduleReplay(){
  if(!trainingView||liveView||replayPaused||replayTimer!==undefined)return;
  if(queuedReplay&&replayStep>=replayLength()){applyReplay(queuedReplay);render();}
  if(!replay||replayStep>=replayLength())return;
  const ms=Number($("replaySpeed").value),frames=ms<16?Math.ceil(28/ms):1;
  replayTimer=setTimeout(()=>{
    replayTimer=undefined;
    if(!trainingView||liveView||replayPaused)return;
    replayStep=Math.min(replayLength(),replayStep+frames);
    replayGame();render();scheduleReplay();
  },ms*frames);
}
function loops(){
  clearTimeout(watchTimer);clearTimeout(trainTimer);
  if(!trainingView||liveView)resetReplayTimer();
  if(liveView){
    const delay=document.hidden?1200:$("liteLive").checked?1000:150;
    if(job.busy||running||benchmark)trainTimer=setTimeout(tick,delay);
    return;
  }
  if(trainingView){
    scheduleReplay();
    if(job.busy||running||benchmark)trainTimer=setTimeout(tick,420);
    return;
  }
  const watching=game?.mode==="watch"&&!watchPaused;
  const waiting=running||job.busy||benchmark;
  if(watching&&waiting){trainNext=!trainNext;watchTimer=setTimeout(trainNext?tick:()=>game.done?act("new",{mode:"watch"}):act("step"),game.done?1100:240);}
  else if(watching)watchTimer=setTimeout(()=>game.done?act("new",{mode:"watch"}):act("step"),game.done?1500:260);
  else if(waiting)trainTimer=setTimeout(tick,400);
}
function tick(){
  if(trainingChanging)return;
  if(benchmark&&!job.busy&&!running){benchmark=false;return act("bench")}
  if(trainingView&&!liveView&&running&&Date.now()-replayFetched>2500){replayFetched=Date.now();return act("training-replay");}
  return liveView&&!document.hidden?act("training-live",{page:livePage}):act("progress");
}
let pending=null,watchPaused=false;
const backgroundActions=new Set(["progress","training-live","train-start","train-stop","training-replay","bench","kata-review","kata-bench","strength","endgame","kata-teach","kata-strength","kata-territory","gumbel-check","rescue-build","rescue-check","step"]);
async function whenIdle(fn){
  if(busy)return;
  if(pending)await pending;
  if(!pending&&!busy)return fn();
}
function act(action,extra={}){
  if(pending)return backgroundActions.has(action)?pending:whenIdle(()=>act(action,extra));
  const foreground=!backgroundActions.has(action);
  busy=foreground;
  if(foreground)render();
  pending=request(action,extra,foreground);
  return pending;
}
async function request(action,extra,foreground){
  try{
    const r=await fetch("/",{method:"POST",headers:{"Content-Type":"application/json","X-MiniGo-Key":key},body:JSON.stringify({action,session,...extra})});
    const v=await r.json();if(!r.ok)throw Error(v.error||"操作没有成功。");
    if(v.game&&!trainingView){
      if(action==="move"&&v.before_ai&&v.game.search)await animateSearch(v.before_ai,v.game);
      game=v.game;
    }
    if(v.live)showLive(v.live);
    if(v.replay&&!liveView)acceptReplay(v.replay);
    if(action==="training-replay"&&!v.replay&&!running)put($("notice"),"还没有棋谱。先完成一局实时训练，再回来回放。");
    if(v.total!==undefined)put($("total"),v.total);
    if(v.cores!==undefined)cores=v.cores;
    if(v.job){const wasBusy=job.busy;job=v.job;running=Boolean(job.auto);if(job.error&&["train-start","progress","training-live","bench","kata-review","kata-bench","strength","endgame","kata-teach","kata-strength","kata-territory","gumbel-check","rescue-build","rescue-check"].includes(action)){throw Error(job.error)}if(!job.busy&&(wasBusy||action==="train-stop")){
      if(!running||job.kind!=="train")put($("notice"),job.kind!=="train"&&action!=="train-stop"?"分析或棋力测试完成。":job.batch?"自动训练已停止。本轮已保存 "+job.batch+" 局。":"自动训练已停止。");
      if(trainingView&&!liveView&&job.kind==="train"){
        const rr=await fetch("/",{method:"POST",headers:{"Content-Type":"application/json","X-MiniGo-Key":key},body:'{"action":"training-replay"}'});
        if(!rr.ok)throw Error("无法读取刚结束的训练棋谱。");
        acceptReplay((await rr.json()).replay);
      }
    }}
    if(action==="move"&&!job.busy)put($("notice"),"模型和棋谱只存在这台 Mac 上。");
    $("notice").classList.remove("error");
  }catch(e){if(action==="train-start")running=false;if(action==="step"||action==="new"&&game?.mode==="watch")watchPaused=true;put($("notice"),e.message);$("notice").classList.add("error")}
  finally{pending=null;if(foreground)busy=false;render();loops()}
}
function gameMode(mode){return whenIdle(()=>{trainingView=false;liveView=false;replay=null;replayPaused=false;watchPaused=false;return act("new",{mode})})}
$("play").onclick=()=>gameMode("play");
$("watch").onclick=()=>gameMode("watch");
$("fresh").onclick=()=>gameMode(trainingView?"play":game?.mode||"play");
$("liveView").onclick=()=>whenIdle(()=>{
  liveView=true;trainingView=true;lanes=[];liveId=null;liveSnapshot=null;livePage=0;
  game={mode:"training",board:Array(361).fill(0),note:"等待实际训练开始…",done:false};
  return act("training-live",{page:livePage})
});
function changeLivePage(delta){return whenIdle(()=>{
  const max=Math.floor(((liveSnapshot?.total_lanes??1)-1)/(liveSnapshot?.page_size??64));
  livePage=Math.min(max,Math.max(0,livePage+delta));
  return act("training-live",{page:livePage});
});}
$("liteLive").onchange=loops;
document.addEventListener("visibilitychange",()=>{
  if(!liveView)return;
  if(!document.hidden&&!pending&&!trainingChanging)tick();else loops();
});
$("lanePrev").onclick=()=>changeLivePage(-1);
$("laneNext").onclick=()=>changeLivePage(1);
$("lanes").onchange=render;
$("customLanes").oninput=render;
$("trainingView").onclick=()=>whenIdle(()=>{
  resetReplayTimer();
  liveView=false;trainingView=true;replay=null;queuedReplay=null;lanes=[];replayId=0;replayPaused=false;
  game={mode:"training",board:Array(361).fill(0),note:"正在准备真实训练棋谱…",done:false};
  return act("training-replay")
});
$("pauseReplay").onclick=()=>{replayPaused=!replayPaused;resetReplayTimer();render();scheduleReplay()};
$("replaySpeed").onchange=()=>{resetReplayTimer();scheduleReplay()};
$("replaySeek").title="拖动选手数；只影响回放，不影响自动训练";
$("replaySeek").oninput=()=>{if(replay){replayStep=Number($("replaySeek").value);replayPaused=true;resetReplayTimer();replayGame();render()}};
$("think").onchange=render;
$("pass").onclick=()=>act("move",{move:361,think:$("think").checked,rank_all:$("rankAll").checked});
$("confirmScore").onclick=()=>act("confirm-score");
$("rescueBuild").onclick=()=>whenIdle(()=>act("rescue-build"));
$("rescueCheck").onclick=()=>whenIdle(()=>act("rescue-check"));
$("kataTerritory").onclick=()=>whenIdle(()=>act("kata-territory"));
$("gumbelCheck").onclick=()=>whenIdle(()=>act("gumbel-check"));
$("kataTeach").onclick=()=>whenIdle(()=>act("kata-teach"));
$("kataStrength").onclick=()=>whenIdle(()=>act("kata-strength"));
$("endgame").onclick=()=>whenIdle(()=>act("endgame"));
$("strength").onclick=()=>whenIdle(()=>act("strength"));
$("kataReview").onclick=()=>whenIdle(()=>act("kata-review"));
$("kataBench").onclick=()=>whenIdle(()=>act("kata-bench"));
$("bench").onclick=()=>{benchmark=true;put($("notice"),"准备测棋力…");if(!busy)loops()};
$("train").onclick=async()=>{
  if(trainingChanging)return;
  const action=running?"train-stop":"train-start";
  const custom=$("customLanes");
  const count=Number($("lanes").value==="custom"?custom.value:$("lanes").value);
  if(action==="train-start"&&(!Number.isInteger(count)||count<1||count>1024)){
    put($("notice"),"训练路数须为 1–1024 的整数。");$("notice").classList.add("error");
    if($("lanes").value==="custom"){custom.reportValidity();custom.focus()}
    return;
  }
  if(action==="train-start")livePage=0;
  trainingChanging=action;render();
  try{if(pending)await pending;await act(action,action==="train-start"?{workers:count,wave:$("waveTraining").checked,gumbel:$("gumbelTraining").checked,cache:$("cacheTraining").checked,rescue:$("rescueTraining").checked}:{});}
  finally{trainingChanging=null;render();loops();}
};
render();act("state");
setInterval(()=>{if(!document.hidden&&!pending&&!busy&&!running&&!job.busy&&!trainingChanging)act("progress");},1500);
