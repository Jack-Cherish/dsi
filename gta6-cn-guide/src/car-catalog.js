import {cars} from './car-data.js';

const byId=new Map(cars.map(car=>[car.id,car]));
const html=value=>String(value).replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
const norm=s=>s.toLowerCase().normalize('NFKC').replace(/[\s’'‘&·\-]/g,'');
const price=c=>c.fee==null?c.feeText:'GTA$'+c.fee.toLocaleString('en-US');
const shot=c=>'/car-'+c.id+'.webp';
const refs=c=>c.refs.map(([name,url])=>'<a class="car-source" href="'+html(url)+'" target="_blank" rel="noopener noreferrer">'+html(name)+' ↗</a>').join('');
let query='',chosen=[],category='全部';
function card(c){
  const selected=chosen.includes(c.id);
  return `<article class="vehicle-card"><button class="vehicle-photo" data-open="${c.id}" aria-label="看大图：${html(c.name)}"><img loading="lazy" src="${shot(c)}" alt="${html(c.model)} 实机画面"></button>
    <div class="vehicle-copy"><small>${html(c.brand)} / ${html(c.type)}</small><h2><button data-open="${c.id}">${html(c.name)}</button></h2><p class="vehicle-model">${html(c.model)}</p>
    <dl><div><dt>登记费</dt><dd>${price(c)}</dd></div><div><dt>后备箱</dt><dd>${html(c.cargo)}</dd></div><div><dt>免费获取</dt><dd>${html(c.free)}</dd></div></dl>
    <div class="vehicle-actions"><button data-open="${c.id}">获取攻略 ↗</button><button class="car-pick" data-pick="${c.id}" aria-pressed="${selected}" ${!selected&&chosen.length===2?'disabled':''}>${selected?'✓ 已选':'＋ 对比'}</button></div></div></article>`;
}
function detail(c){
  return `<div class="car-dialog-head"><span>${html(c.type)} / ${html(c.edition)}</span><button data-close-car aria-label="关闭车辆详情">×</button></div>
    <img class="car-large" src="${shot(c)}" alt="${html(c.model)}"><small class="car-credit">画面来源 · ${html(c.credit)}</small>
    <div class="car-detail-copy"><h2 id="car-detail-name">${html(c.name)}</h2><p class="vehicle-model">${html(c.model)}</p>
    <dl class="car-detail-facts">${[['登记费',price(c),c.feeNote],['后备箱 / 储物',c.cargo,c.cargoNote],['免费获取',c.free,c.route]].map(([k,v,n])=>`<div><dt>${k}</dt><dd><b>${html(v)}</b><p>${html(n)}</p></dd></div>`).join('')}</dl><h3>攻略来源</h3>${refs(c)}</div>`;
}
function comparePanel(pair){
  const sides=pair.map(id=>byId.get(id));
  const picker=(c,i)=>`<select data-slot="${i}" aria-label="${i?'右':'左'}侧车型">${cars.map(opt=>`<option value="${opt.id}" ${opt.id===c.id?'selected':''} ${opt.id===pair[1-i]?'disabled':''}>${html(opt.name)}</option>`).join('')}</select>`;
  const row=(label,get)=>`<tr><th scope="row">${label}</th>${sides.map(c=>'<td>'+get(c)+'</td>').join('')}</tr>`;
  return `<div class="car-comparison"><a href="#cars" class="car-source">‹ 返回车型目录</a><h1>双车对比</h1><p>登记费以攻略中的具体车辆版本为准，单位为游戏币。</p>
    <table class="car-table"><thead><tr><td>车型</td>${sides.map((c,i)=>`<th scope="col">${picker(c,i)}<button data-open="${c.id}" aria-label="看大图：${html(c.name)}"><img src="${shot(c)}" alt="${html(c.name)}"></button><strong>${html(c.name)}</strong><small>${html(c.model)}</small></th>`).join('')}</tr></thead><tbody>
    ${row('登记费',c=>'<b>'+price(c)+'</b><p>'+html(c.feeNote)+'</p>')}
    ${row('后备箱',c=>'<b>'+html(c.cargo)+'</b><p>'+html(c.cargoNote)+'</p>')}
    ${row('免费获取',c=>'<b>'+html(c.free)+'</b><p>'+html(c.route)+'</p>')}
    ${row('攻略来源',refs)}</tbody></table></div>`;
}
class CarCatalog extends HTMLElement{
  connectedCallback(){
    const pair=(this.getAttribute('pair')||'').split('+');
    const compare=pair.length===2&&pair[0]!==pair[1]&&pair.every(id=>byId.has(id));
    if(compare)chosen=pair;
    this.innerHTML=(compare?comparePanel(pair):`<div class="garage-hero"><img src="/car-growler.webp" alt=""><div class="garage-intro"><h1>选车手册</h1><p>路上遇见喜欢的车，先查登记费、储物空间和获取条件。</p></div><button class="hero-model" data-open="growler">凡妮莎的粉色 Growler ↗</button></div>
      <div class="garage-controls"><label class="garage-search"><span aria-hidden="true">⌕</span><input type="search" placeholder="搜中文名、英文名或品牌" aria-label="搜索车型" maxlength="90" value="${html(query)}"></label><div class="garage-categories" role="group" aria-label="筛选车型">${['全部',...new Set(cars.map(car=>car.type))].map(name=>`<button data-cat="${name}" aria-pressed="${name===category}">${name}</button>`).join('')}</div></div>
      <div class="garage-count" role="status"></div><div class="garage-grid"></div><div class="garage-tray"></div>`)+
      '<dialog class="car-dialog" aria-labelledby="car-detail-name"></dialog>';
    const dialog=this.querySelector('dialog');
    dialog.onclick=e=>{if(e.target===dialog){const r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close()}};
    if(!compare)this.refreshGrid();
    this.oninput=e=>{if(e.target.matches('input[type=search]')){query=e.target.value;this.refreshGrid()}};
    this.onchange=e=>{if(e.target.matches('[data-slot]')){const next=pair.slice();next[Number(e.target.dataset.slot)]=e.target.value;if(next[0]!==next[1])location.hash='cars/'+next.join('+')}};
    this.onclick=e=>{
      const b=e.target.closest('button');if(!b)return;
      if(b.hasAttribute('data-close-car'))dialog.close();
      else if(b.dataset.open){dialog.innerHTML=detail(byId.get(b.dataset.open));dialog.showModal();dialog.scrollTop=0}
      else if(b.dataset.cat){category=b.dataset.cat;this.querySelectorAll('[data-cat]').forEach(btn=>btn.setAttribute('aria-pressed',String(btn.dataset.cat===category)));this.refreshGrid()}
      else if(b.dataset.pick){const id=b.dataset.pick;
        if(chosen.includes(id))chosen=chosen.filter(x=>x!==id);else if(chosen.length<2)chosen=[...chosen,id];
        this.refreshGrid();(this.querySelector('.garage-grid [data-pick="'+id+'"]')||this.querySelector('input'))?.focus({preventScroll:true});
      }
      else if(b.hasAttribute('data-compare')&&chosen.length===2)location.hash='cars/'+chosen.join('+');
    };
  }
  refreshGrid(){
    const terms=query.trim().split(/\s+/).map(norm).filter(Boolean);
    const result=cars.filter(c=>(category==='全部'||category===c.type)&&terms.every(t=>norm([c.name,c.model,c.brand,c.alias,c.edition].join(' ')).includes(t)));
    this.querySelector('.garage-count').textContent='车型目录 · '+result.length+' 款';
    this.querySelector('.garage-grid').innerHTML=result.map(card).join('')||'<p class="empty">没有匹配的车型。可以换个名称或选择「全部」。</p>';
    this.querySelector('.garage-tray').innerHTML='<div><strong>对比车位 <small>'+chosen.length+'/2</small></strong><div class="tray-slots">'+(chosen.length?chosen.map(id=>'<button data-pick="'+id+'" aria-label="移出对比：'+html(byId.get(id).name)+'">'+html(byId.get(id).name)+' ×</button>').join(''):'<span>选两辆车，比较保留成本和用途。</span>')+'</div></div><button class="car-compare-btn" data-compare '+(chosen.length===2?'':'disabled')+'>对比这两辆 →</button>';
  }
}
customElements.define('car-catalog',CarCatalog);
