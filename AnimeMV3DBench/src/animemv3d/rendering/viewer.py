# -*- coding: utf-8 -*-
"""交互式三维模型查看器（three.js，显示 GLB 的真实纹理）。

生成一个**完全自包含**的 HTML（three.js 打包内联、GLB 以 base64 内联）：
- 可直接双击用浏览器打开（兼容路径，不依赖 Notebook 前端）；
- 在 Notebook 中通过 ``<iframe srcdoc>`` 内嵌显示。

功能：鼠标旋转 / 缩放 / 平移、切换方法、线框、纯色材质、无光照（unlit）、重置相机、
正 / 背 / 左 / 右预设视角、自动旋转、双模型同步视角对比。
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Dict, List, Optional

_ASSETS = Path(__file__).parent / "assets"

_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>AnimeMV3DBench Viewer</title>
<style>
  html,body{margin:0;height:100%;font-family:system-ui,"Microsoft YaHei",sans-serif;background:#f4f5f7;color:#222}
  #bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:6px 8px;background:#fff;border-bottom:1px solid #ddd;font-size:13px}
  #bar select,#bar button{font-size:13px;padding:3px 7px;border:1px solid #bbb;border-radius:4px;background:#fafafa;cursor:pointer}
  #bar button.on{background:#2f6fde;color:#fff;border-color:#2f6fde}
  #wrap{display:flex;height:calc(100% - 42px)}
  .pane{flex:1;position:relative;min-width:0;border-right:1px solid #ddd}
  .pane:last-child{border-right:none}
  .pane canvas{display:block;width:100%;height:100%}
  .tag{position:absolute;left:8px;top:6px;background:rgba(255,255,255,.85);padding:2px 8px;border-radius:4px;font-size:12px;pointer-events:none}
  .info{position:absolute;left:8px;bottom:6px;font-size:11px;color:#555;pointer-events:none}
</style></head><body>
<div id="bar">
  <label>模型 A <select id="selA"></select></label>
  <label id="lblB" style="display:none">模型 B <select id="selB"></select></label>
  <button id="btnCompare" title="两个模型同步视角比较">双模型对比</button>
  <button id="btnWire">线框</button>
  <button id="btnClay">纯色材质</button>
  <button id="btnUnlit">无光照</button>
  <button id="btnSpin">自动旋转</button>
  <span style="flex:1"></span>
  <button data-view="front">正面</button><button data-view="back">背面</button>
  <button data-view="left">左侧</button><button data-view="right">右侧</button>
  <button id="btnReset">重置相机</button>
</div>
<div id="wrap">
  <div class="pane" id="paneA"><div class="tag" id="tagA"></div><div class="info" id="infoA"></div></div>
  <div class="pane" id="paneB" style="display:none"><div class="tag" id="tagB"></div><div class="info" id="infoB"></div></div>
</div>
<script>__THREE_BUNDLE__</script>
<script>
const MODELS = __MODELS__;        // [{label, b64}]
const LEFT_SIGN = __LEFT_SIGN__;  // left 相机的 X 符号（camera 约定为 -1）
const state = {wire:false, clay:false, unlit:false, spin:false, compare:false};
function b64ToBuf(b64){const s=atob(b64);const u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return u.buffer;}

class Pane{
  constructor(el, tagEl, infoEl){
    this.el=el; this.tagEl=tagEl; this.infoEl=infoEl;
    this.renderer=new THREE.WebGLRenderer({antialias:true, preserveDrawingBuffer:true});
    this.renderer.setPixelRatio(window.devicePixelRatio||1);
    this.renderer.outputColorSpace=THREE.SRGBColorSpace;
    el.appendChild(this.renderer.domElement);
    this.scene=new THREE.Scene(); this.scene.background=new THREE.Color(0xf4f5f7);
    this.camera=new THREE.PerspectiveCamera(30,1,0.01,100);
    this.controls=new OrbitControls(this.camera,this.renderer.domElement);
    this.controls.enableDamping=true;
    this.scene.add(new THREE.AmbientLight(0xffffff,1.1));
    this.key=new THREE.DirectionalLight(0xffffff,1.6); this.camera.add(this.key); this.key.position.set(0.4,0.6,1);
    this.scene.add(this.camera);
    const grid=new THREE.GridHelper(2,20,0xbbbbbb,0xdddddd); grid.position.y=-0.5; this.scene.add(grid);
    const axes=new THREE.AxesHelper(0.25); axes.position.set(-0.9,-0.5,-0.9); this.scene.add(axes);
    this.root=null; this.cache={}; this.originals=new Map();
    this.setView('front');
  }
  resize(){const w=this.el.clientWidth,h=this.el.clientHeight;if(w<2||h<2)return;this.renderer.setSize(w,h,false);this.camera.aspect=w/h;this.camera.updateProjectionMatrix();}
  setView(v){
    const d=3.4; const p={front:[0,0,d],back:[0,0,-d],left:[LEFT_SIGN*d,0,0],right:[-LEFT_SIGN*d,0,0]}[v]||[0,0,d];
    this.camera.position.set(p[0],p[1],p[2]); this.controls.target.set(0,0,0); this.controls.update();
  }
  load(idx){
    const m=MODELS[idx]; if(!m) return; this.tagEl.textContent=m.label;
    const show=(root)=>{ if(this.root) this.scene.remove(this.root); this.root=root; this.scene.add(root); this.applyMaterial();
      let tris=0,verts=0; root.traverse(o=>{if(o.isMesh){const g=o.geometry;verts+=g.attributes.position.count;tris+=(g.index?g.index.count:g.attributes.position.count)/3;}});
      this.infoEl.textContent=`${verts.toLocaleString()} 顶点 · ${Math.round(tris).toLocaleString()} 三角面`; };
    if(this.cache[idx]){show(this.cache[idx]);return;}
    new GLTFLoader().parse(b64ToBuf(m.b64),'',(g)=>{ this.cache[idx]=g.scene; show(g.scene); },(e)=>{this.infoEl.textContent='加载失败: '+e;});
  }
  applyMaterial(){
    if(!this.root) return;
    this.root.traverse(o=>{ if(!o.isMesh) return;
      if(!this.originals.has(o)) this.originals.set(o,o.material);
      const orig=this.originals.get(o); let mat;
      if(state.clay){ mat=new THREE.MeshStandardMaterial({color:0xb8b8b8,roughness:0.9,metalness:0,side:THREE.DoubleSide}); }
      else if(state.unlit){ mat=new THREE.MeshBasicMaterial({map:orig.map||null,color:orig.map?0xffffff:(orig.color||0xffffff),vertexColors:!!o.geometry.attributes.color,side:THREE.DoubleSide}); }
      else { mat=orig; mat.side=THREE.DoubleSide; }
      mat.wireframe=state.wire; o.material=mat; });
  }
  render(){ this.controls.autoRotate=state.spin; this.controls.autoRotateSpeed=2.0; this.controls.update(); this.renderer.render(this.scene,this.camera); }
}
const A=new Pane(document.getElementById('paneA'),document.getElementById('tagA'),document.getElementById('infoA'));
const B=new Pane(document.getElementById('paneB'),document.getElementById('tagB'),document.getElementById('infoB'));
const selA=document.getElementById('selA'), selB=document.getElementById('selB');
MODELS.forEach((m,i)=>{for(const s of [selA,selB]){const o=document.createElement('option');o.value=i;o.textContent=m.label;s.appendChild(o);}});
selA.onchange=()=>A.load(+selA.value); selB.onchange=()=>B.load(+selB.value);
if(MODELS.length>1) selB.value=1;
A.load(+selA.value);
function toggle(id,key,fn){const b=document.getElementById(id);b.onclick=()=>{state[key]=!state[key];b.classList.toggle('on',state[key]);if(fn)fn();};}
toggle('btnWire','wire',()=>{A.applyMaterial();B.applyMaterial();});
toggle('btnClay','clay',()=>{A.applyMaterial();B.applyMaterial();});
toggle('btnUnlit','unlit',()=>{A.applyMaterial();B.applyMaterial();});
toggle('btnSpin','spin');
toggle('btnCompare','compare',()=>{document.getElementById('paneB').style.display=state.compare?'block':'none';document.getElementById('lblB').style.display=state.compare?'inline':'none';if(state.compare)B.load(+selB.value);onResize();});
document.querySelectorAll('button[data-view]').forEach(b=>b.onclick=()=>{A.setView(b.dataset.view);B.setView(b.dataset.view);});
document.getElementById('btnReset').onclick=()=>{A.setView('front');B.setView('front');};
// 双模型同步视角：谁被操作就把相机状态复制给另一个
function sync(src,dst){dst.camera.position.copy(src.camera.position);dst.camera.quaternion.copy(src.camera.quaternion);dst.camera.zoom=src.camera.zoom;dst.controls.target.copy(src.controls.target);dst.camera.updateProjectionMatrix();}
let driver=A; A.controls.addEventListener('start',()=>driver=A); B.controls.addEventListener('start',()=>driver=B);
function onResize(){A.resize();B.resize();} window.addEventListener('resize',onResize); onResize();
(function loop(){requestAnimationFrame(loop); driver.render(); if(state.compare){const other=driver===A?B:A; sync(driver,other); other.renderer.render(other.scene,other.camera);} else if(driver!==A){driver=A;}})();
</script></body></html>
"""


def build_viewer_html(entries: List[Dict[str, str]], out_path, left_sign: int = -1) -> Optional[Path]:
    """生成自包含查看器 HTML。entries: ``[{"label": 名称, "path": GLB/OBJ/PLY 路径}]``。"""
    models = []
    for e in entries:
        p = Path(e["path"])
        if not p.exists():
            continue
        if p.suffix.lower() != ".glb":
            # 非 GLB（如 OBJ/PLY）先转成 GLB 再内嵌
            from ..geometry.mesh import load_mesh, save_mesh

            tmp = Path(out_path).with_suffix("") .parent / f"_viewer_{p.stem}.glb"
            save_mesh(load_mesh(p), tmp)
            p = tmp
        models.append({"label": e["label"], "b64": base64.b64encode(p.read_bytes()).decode("ascii")})
    if not models:
        return None
    bundle = (_ASSETS / "three_bundle.min.js").read_text(encoding="utf-8").replace("</script>", "<\\/script>")
    doc = (_TEMPLATE.replace("__THREE_BUNDLE__", bundle)
           .replace("__MODELS__", json.dumps(models))
           .replace("__LEFT_SIGN__", str(int(left_sign))))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def show_viewer(entries: List[Dict[str, str]], out_path, height: int = 560, max_inline_mb: float = 60.0,
                left_sign: int = -1):
    """写出独立 HTML 并在 Notebook 中内嵌显示。返回 HTML 路径。

    内嵌方式为 ``<iframe srcdoc>``，不依赖 Jupyter 的静态文件服务；
    HTML 过大（> max_inline_mb）或不在 Notebook 环境时只给出文件路径（用浏览器打开即可）。
    """
    path = build_viewer_html(entries, out_path, left_sign)
    if path is None:
        print("没有可显示的模型")
        return None
    size_mb = path.stat().st_size / 1024 ** 2
    print(f"独立查看器（可直接用浏览器打开）: {path}  [{size_mb:.1f} MB，{len(entries)} 个模型]")
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display

        if get_ipython() is None:
            return path
        if size_mb <= max_inline_mb:
            srcdoc = html.escape(path.read_text(encoding="utf-8"), quote=True)
            display(HTML(f'<iframe srcdoc="{srcdoc}" style="width:100%;height:{height}px;border:1px solid #ccc"></iframe>'))
        else:
            print("HTML 较大，未内嵌到 Notebook；请直接用浏览器打开上面的文件。")
    except Exception:
        pass
    return path
