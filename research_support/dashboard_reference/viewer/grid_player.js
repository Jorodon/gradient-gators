/* Recorded-grid renderer; display only, no network or filesystem. */
(function(global){
  'use strict';
  function mount(output,payload){
    output.setAttribute("data-recorded-grid", "");
    let replayTimer=null;
    const txt=(tag,text,cls)=>{const e=document.createElement(tag);e.textContent=text;if(cls)e.className=cls;return e;};
    const value=v=>v==null?'—':String(v);
    function svgNode(tag,attrs,text){const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs||{}))e.setAttribute(k,v);if(text!=null)e.textContent=text;return e;}
    const symbols={
      player:{label:'Player',color:'#5eead4',path:'M16 6a4 4 0 1 1-8 0 4 4 0 0 1 8 0ZM4 22v-3a8 8 0 0 1 16 0v3Z'},
      goal:{label:'Goal',color:'#f8d66d',path:'M5 22V2m0 1h14l-4 5 4 5H5'},
      enemy:{label:'Enemy',color:'#ff8da1',path:'M3 5l5 2 4-5 4 5 5-2v13l-5 4-4-3-4 3-5-4ZM7 12h2m6 0h2M9 16h6'},
      hazard:{label:'Hazard',color:'#ff9966',path:'M12 2 23 22H1ZM12 9v6m0 3v1'},
      obstacle:{label:'Obstacle',color:'#c2d0e4',path:'M2 3h20v18H2ZM2 12h20M12 3v9M8 12v9m8-9v9'},
      traversal:{label:'Special traversal',color:'#c4b5fd',path:'M3 21 21 3M11 3h10v10M3 11v10h10'}
    };
    function icon(kind,attrs){const s=symbols[kind],g=svgNode('g',{'aria-hidden':'true',...attrs});g.append(svgNode('title',{},s.label),svgNode('path',{d:s.path,fill:'none',stroke:s.color,'stroke-width':2,'stroke-linecap':'round','stroke-linejoin':'round'}));return g;}
    function renderGrid(output,p){
  output.replaceChildren();output.append(txt('p',`${p.fixture?'SYNTHETIC FIXTURE. ':''}${p.identity_checks} Exporter verification: ${p.verification.status}.`));
  const grid=p.map,frameLabel=txt('p',''),controls=txt('div','','actions'),prev=txt('button','Previous'),play=txt('button','Play'),next=txt('button','Next'),slider=document.createElement('input');
  slider.type='range';slider.min=0;slider.max=p.frames.length-1;slider.value=0;slider.setAttribute('aria-label','Recorded frame');
  controls.append(prev,play,next,slider);const drawing=txt('div','','gridDrawing'),legend=txt('ul','','gridLegend'),events=txt('pre',''),details=txt('details','');
  legend.setAttribute('aria-label','Map legend');for(const [kind,s] of Object.entries(symbols)){const item=txt('li',''),mark=svgNode('svg',{viewBox:'0 0 24 24','aria-hidden':'true'});mark.append(icon(kind));item.append(mark,txt('span',s.label));legend.append(item);}
  details.append(txt('summary','Recorded frame details'),events);output.append(controls,frameLabel,drawing,legend,txt('p','Tile numbers are recorded elevations. Icons sharing a tile are shown side by side. Unknown state is never synthesized.'),details);
  const setFrame=value=>{slider.value=Math.max(0,Math.min(p.frames.length-1,value));paint();};
  const paint=()=>{
    const frame=p.frames[Number(slider.value)],size=40;drawing.replaceChildren();
    const svg=svgNode('svg',{viewBox:`0 0 ${grid.width*size} ${grid.height*size}`,role:'group','aria-label':`Recorded map frame ${frame.step}`});
    grid.tiles.forEach((row,y)=>row.forEach((tile,x)=>{
      const marks=[];if(tile.obstacle)marks.push('obstacle');if(tile.hazard)marks.push('hazard');if(tile.special_traversal)marks.push('traversal');if(grid.goal[0]===x&&grid.goal[1]===y)marks.push('goal');
      if(frame.enemy_position?.[0]===x&&frame.enemy_position?.[1]===y)marks.push('enemy');if(frame.agent_position[0]===x&&frame.agent_position[1]===y)marks.push('player');
      const g=svgNode('g',{role:'img','aria-label':`Cell (${x},${y}), elevation ${tile.elevation}${marks.length?': '+marks.map(k=>symbols[k].label).join(', '):''}`}),color=tile.obstacle?'#34435b':tile.hazard?'#503329':tile.special_traversal?'#34365e':'#223b64';
      const r=svgNode('rect',{x:x*size,y:y*size,width:size,height:size,fill:color,stroke:'#6f86a8'});r.append(svgNode('title',{},`(${x},${y}) ${JSON.stringify(tile)}`));
      g.append(r,svgNode('text',{x:x*size+3,y:y*size+11,'font-size':10,fill:'#f1f5fb'},tile.elevation));
      // Keep every recorded marker visible, including shared player, enemy and goal cells.
      const columns=Math.min(3,marks.length),iconSize=marks.length===1?22:marks.length===2?18:12,startX=(size-columns*iconSize-(columns-1))/2,startY=marks.length>3?13:38-iconSize;
      marks.forEach((kind,i)=>g.append(icon(kind,{'data-grid-marker':kind,transform:`translate(${x*size+startX+(i%columns)*(iconSize+1)} ${y*size+startY+Math.floor(i/columns)*13}) scale(${iconSize/24})`})));
      svg.append(g);
    }));drawing.append(svg);frameLabel.textContent=`Frame ${frame.step}/${p.frames.length-1} · HP ${frame.agent_hp} · action ${value(frame.action)} · raw reward ${value(frame.reward)} · end ${value(frame.end_reason)}`;
    events.textContent=JSON.stringify({events:frame.events,enemy_position:frame.enemy_position,enemy_patrol_index:frame.enemy_patrol_index,enemy_spec:p.enemy_spec,terminated:frame.terminated,truncated:frame.truncated},null,2);
  };
  slider.oninput=paint;prev.onclick=()=>setFrame(Number(slider.value)-1);next.onclick=()=>setFrame(Number(slider.value)+1);
  play.onclick=()=>{if(replayTimer){clearInterval(replayTimer);replayTimer=null;play.textContent='Play';return;}if(Number(slider.value)===p.frames.length-1)setFrame(0);play.textContent='Pause';replayTimer=setInterval(()=>{setFrame(Number(slider.value)+1);if(Number(slider.value)===p.frames.length-1){clearInterval(replayTimer);replayTimer=null;play.textContent='Play';}},500);};paint();
}

    renderGrid(output,payload);
    return {destroy(){clearInterval(replayTimer);replayTimer=null;output.replaceChildren();}};
  }
  global.GatorRecordedGrid={mount};
})(window);
