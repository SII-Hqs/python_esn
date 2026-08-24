"""Build an interactive visualization from grasp ESN prediction artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = (
    PROJECT_ROOT / "results/grasp_goal_conditioned_esn/test_predictions.csv"
)
SUMMARY = PROJECT_ROOT / "results/grasp_goal_conditioned_esn/summary.json"
OUTPUT = Path(
    "/home/maker4090/.codex/visualizations/2026/08/17/"
    "01a00e99-8842-7f41-bdb8-f15e352a01d5/grasp-esn-results.html"
)


def main() -> None:
    predictions = pd.read_csv(PREDICTIONS)
    predictions = predictions[predictions["after_washout"]].copy()
    joints = [column.removeprefix("true_") for column in predictions if column.startswith("true_qpos_")]
    files = list(predictions["file"].drop_duplicates())
    records = []
    joint_metrics = []
    for joint in joints:
        error = predictions[f"pred_{joint}"] - predictions[f"true_{joint}"]
        baseline_error = predictions[f"current_{joint}"] - predictions[f"true_{joint}"]
        joint_metrics.append(
            {
                "joint": joint.removeprefix("qpos_"),
                "mse": round(float((error**2).mean()), 9),
                "baseline": round(float((baseline_error**2).mean()), 9),
            }
        )
    for _, row in predictions.iterrows():
        for joint in joints:
            records.append(
                {
                    "file": row["file"],
                    "joint": joint.removeprefix("qpos_"),
                    "step": int(row["sample_idx"]),
                    "true": round(float(row[f"true_{joint}"]), 6),
                    "pred": round(float(row[f"pred_{joint}"]), 6),
                }
            )

    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    data = json.dumps(
        {
            "records": records,
            "metrics": joint_metrics,
            "files": files,
            "joints": [joint.removeprefix("qpos_") for joint in joints],
            "summary": summary,
        },
        separators=(",", ":"),
    )
    fragment = TEMPLATE.replace("__DATA__", data)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(fragment, encoding="utf-8")
    print(OUTPUT)


TEMPLATE = r'''<div id="grasp-esn-viz">
  <style>
    #grasp-esn-viz { color: var(--foreground); font-family: ui-sans-serif, system-ui, sans-serif; width: 100%; }
    #grasp-esn-viz * { box-sizing: border-box; }
    #grasp-esn-viz h2 { font-size: 18px; margin: 0 0 4px; letter-spacing: 0; }
    #grasp-esn-viz .sub { color: color-mix(in srgb, var(--foreground) 68%, transparent); font-size: 12px; margin-bottom: 16px; }
    #grasp-esn-viz .metrics { display: flex; flex-wrap: wrap; gap: 18px; margin: 0 0 18px; font-variant-numeric: tabular-nums; }
    #grasp-esn-viz .metric { min-width: 138px; }
    #grasp-esn-viz .metric b { display: block; font-size: 18px; font-weight: 650; }
    #grasp-esn-viz .metric span { font-size: 11px; color: color-mix(in srgb, var(--foreground) 64%, transparent); }
    #grasp-esn-viz .controls { display: flex; flex-wrap: wrap; gap: 12px; margin: 0 0 10px; }
    #grasp-esn-viz label { font-size: 12px; display: flex; align-items: center; gap: 6px; }
    #grasp-esn-viz select { color: var(--foreground); background: var(--background); border: 1px solid var(--border); padding: 5px 7px; border-radius: 4px; max-width: 280px; }
    #grasp-esn-viz .legend { display: flex; gap: 16px; flex-wrap: wrap; margin: 2px 0 6px 64px; font-size: 12px; }
    #grasp-esn-viz .legend button { color: var(--foreground); border: 0; background: transparent; padding: 2px; cursor: pointer; }
    #grasp-esn-viz .swatch { display: inline-block; width: 18px; height: 3px; margin-right: 5px; vertical-align: middle; }
    #grasp-esn-viz .charts { display: grid; gap: 20px; }
    #grasp-esn-viz .chart-title { font-size: 13px; font-weight: 600; margin: 0 0 2px; }
    #grasp-esn-viz svg { width: 100%; display: block; overflow: visible; }
    #grasp-esn-viz svg text { fill: var(--foreground); font-size: 12px; }
    #grasp-esn-viz .axis path, #grasp-esn-viz .axis line { stroke: var(--border); }
    #grasp-esn-viz .grid line { stroke: var(--border); opacity: .45; }
    #grasp-esn-viz .grid path { display: none; }
    #grasp-esn-viz .tooltip { position: absolute; pointer-events: none; opacity: 0; background: var(--popover); color: var(--popover-foreground); border: 1px solid var(--border); padding: 7px 9px; border-radius: 4px; font-size: 12px; font-variant-numeric: tabular-nums; z-index: 5; }
    @media (max-width: 480px) { #grasp-esn-viz .metric { min-width: 105px; } #grasp-esn-viz .legend { margin-left: 0; } }
  </style>
  <h2>Grasp ESN 测试结果</h2>
  <div class="sub">下一原始帧关节角预测 · 平均帧仅作为目标姿态条件</div>
  <div class="metrics" id="gev-metrics"></div>
  <div class="controls">
    <label>测试轨迹 <select id="gev-file"></select></label>
    <label>关节 <select id="gev-joint"></select></label>
  </div>
  <div class="legend">
    <button type="button" data-series="true" aria-pressed="true"><span class="swatch" style="background:var(--viz-series-1)"></span>真实值</button>
    <button type="button" data-series="pred" aria-pressed="true"><span class="swatch" style="background:var(--viz-series-2)"></span>ESN 预测</button>
  </div>
  <div class="charts">
    <section><div class="chart-title">逐帧预测</div><svg id="gev-line" role="img" aria-label="真实与预测关节角曲线"></svg></section>
    <section><div class="chart-title">各关节 MSE 对比（对数尺度）</div><svg id="gev-bars" role="img" aria-label="ESN与持久性基线的逐关节误差"></svg></section>
  </div>
  <div class="tooltip" id="gev-tip" role="tooltip"></div>
  <script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
  <script>
  (() => {
    const root = document.getElementById('grasp-esn-viz');
    const data = __DATA__;
    const fileSelect = root.querySelector('#gev-file');
    const jointSelect = root.querySelector('#gev-joint');
    const visible = {true: true, pred: true};
    data.files.forEach((v,i) => fileSelect.add(new Option(`轨迹 ${i+1} · ${v}`, v)));
    data.joints.forEach(v => jointSelect.add(new Option(v, v)));
    const s = data.summary;
    const gain = (1-s.test.mse/s.test.persistence_mse)*100;
    root.querySelector('#gev-metrics').innerHTML = `
      <div class="metric"><b>${s.test.rmse.toFixed(6)} rad</b><span>测试 RMSE</span></div>
      <div class="metric"><b>${s.test.mae.toFixed(6)} rad</b><span>测试 MAE</span></div>
      <div class="metric"><b>${gain.toFixed(1)}%</b><span>相对 persistence 的 MSE 改善</span></div>
      <div class="metric"><b>${s.best_hyperparameters.reservoir_size}</b><span>Reservoir 单元</span></div>`;
    root.querySelectorAll('.legend button').forEach(button => button.addEventListener('click', () => {
      const key = button.dataset.series; visible[key] = !visible[key];
      button.setAttribute('aria-pressed', String(visible[key])); button.style.opacity = visible[key] ? '1' : '.4'; drawLine();
    }));
    fileSelect.addEventListener('change', drawLine); jointSelect.addEventListener('change', drawLine);
    const tip = root.querySelector('#gev-tip');
    function dims(svg, height) { const width = Math.max(340, svg.parentElement.clientWidth); svg.setAttribute('viewBox', `0 0 ${width} ${height}`); return {width,height,margin:{top:10,right:18,bottom:46,left:66}}; }
    function drawLine() {
      const node=root.querySelector('#gev-line'), svg=d3.select(node); svg.selectAll('*').remove();
      const d=dims(node,310), innerW=d.width-d.margin.left-d.margin.right, innerH=d.height-d.margin.top-d.margin.bottom;
      const rows=data.records.filter(x=>x.file===fileSelect.value && x.joint===jointSelect.value);
      const x=d3.scaleLinear().domain(d3.extent(rows,r=>r.step)).range([0,innerW]);
      const vals=rows.flatMap(r=>[r.true,r.pred]), ext=d3.extent(vals), pad=Math.max((ext[1]-ext[0])*.08,1e-4);
      const y=d3.scaleLinear().domain([ext[0]-pad,ext[1]+pad]).nice().range([innerH,0]);
      const g=svg.append('g').attr('transform',`translate(${d.margin.left},${d.margin.top})`);
      g.append('rect').attr('data-chart-frame','').attr('width',innerW).attr('height',innerH).attr('fill','none').attr('stroke','var(--border)');
      g.append('g').attr('class','grid').call(d3.axisLeft(y).ticks(5).tickSize(-innerW).tickFormat(''));
      g.append('g').attr('class','axis').attr('transform',`translate(0,${innerH})`).call(d3.axisBottom(x).ticks(d.width<480?4:7).tickFormat(d3.format('d')));
      g.append('g').attr('class','axis').call(d3.axisLeft(y).ticks(5));
      const line=d3.line().x(r=>x(r.step)).y(r=>y(r.value));
      [{key:'true',color:'var(--viz-series-1)'},{key:'pred',color:'var(--viz-series-2)'}].forEach(series=>{
        if(!visible[series.key]) return;
        g.append('path').datum(rows.map(r=>({step:r.step,value:r[series.key]}))).attr('fill','none').attr('stroke',series.color).attr('stroke-width',series.key==='true'?2.2:1.8).attr('d',line);
      });
      svg.append('text').attr('class','axis-title').attr('data-axis','x').attr('x',d.margin.left+innerW/2).attr('y',d.height-7).attr('text-anchor','middle').text('帧序号');
      svg.append('text').attr('class','axis-title').attr('data-axis','y').attr('transform','rotate(-90)').attr('x',-(d.margin.top+innerH/2)).attr('y',16).attr('text-anchor','middle').text('关节角 (rad)');
      const guide=g.append('line').attr('data-chart-hover-guide','').attr('y1',0).attr('y2',innerH).attr('stroke','var(--foreground)').attr('opacity',0);
      const markers={true:g.append('circle').attr('r',4).attr('fill','var(--viz-series-1)').attr('opacity',0),pred:g.append('circle').attr('r',4).attr('fill','var(--viz-series-2)').attr('opacity',0)};
      g.append('rect').attr('data-chart-hit','').attr('data-chart-hover-overlay','cross-series').attr('width',innerW).attr('height',innerH).attr('fill','transparent').on('mousemove',event=>{
        const [mx]=d3.pointer(event), step=x.invert(mx), idx=d3.bisector(r=>r.step).center(rows,step), row=rows[idx]; guide.attr('x1',x(row.step)).attr('x2',x(row.step)).attr('opacity',.45);
        ['true','pred'].forEach(k=>markers[k].attr('cx',x(row.step)).attr('cy',y(row[k])).attr('opacity',visible[k]?1:0));
        tip.style.opacity=1; tip.style.left=`${event.offsetX+12}px`; tip.style.top=`${event.offsetY+4}px`; tip.innerHTML=`帧 ${row.step}<br>真实 ${row.true.toFixed(5)} rad<br>预测 ${row.pred.toFixed(5)} rad`;
      }).on('mouseleave',()=>{guide.attr('opacity',0); Object.values(markers).forEach(m=>m.attr('opacity',0)); tip.style.opacity=0;});
    }
    function drawBars() {
      const node=root.querySelector('#gev-bars'),svg=d3.select(node);svg.selectAll('*').remove();const d=dims(node,400),iw=d.width-d.margin.left-d.margin.right,ih=d.height-d.margin.top-d.margin.bottom;
      const x=d3.scaleBand().domain(data.metrics.map(x=>x.joint)).range([0,iw]).padding(.16), sub=d3.scaleBand().domain(['mse','baseline']).range([0,x.bandwidth()]).padding(.08);
      const min=Math.max(1e-9,d3.min(data.metrics.flatMap(x=>[x.mse,x.baseline]))*.65),max=d3.max(data.metrics.flatMap(x=>[x.mse,x.baseline]))*1.35;
      const y=d3.scaleLog().domain([min,max]).range([ih,0]);const g=svg.append('g').attr('transform',`translate(${d.margin.left},${d.margin.top})`);
      g.append('rect').attr('data-chart-frame','').attr('width',iw).attr('height',ih).attr('fill','none').attr('stroke','var(--border)');g.append('g').attr('class','grid').call(d3.axisLeft(y).ticks(5).tickSize(-iw).tickFormat(''));
      g.append('g').attr('class','axis').attr('transform',`translate(0,${ih})`).call(d3.axisBottom(x).tickFormat(v=>v.replace('_joint',' j'))).selectAll('text').attr('transform','rotate(-52)').attr('text-anchor','end');g.append('g').attr('class','axis').call(d3.axisLeft(y).ticks(5,'.1e'));
      const groups=g.selectAll('.bar-group').data(data.metrics).join('g').attr('transform',r=>`translate(${x(r.joint)},0)`);
      groups.selectAll('rect').data(r=>[{key:'mse',value:r.mse,color:'var(--viz-series-2)'},{key:'baseline',value:r.baseline,color:'var(--viz-series-4)'}]).join('rect').attr('x',r=>sub(r.key)).attr('y',r=>y(r.value)).attr('width',sub.bandwidth()).attr('height',r=>ih-y(r.value)).attr('fill',r=>r.color);
      svg.append('text').attr('class','axis-title').attr('data-axis','x').attr('x',d.margin.left+iw/2).attr('y',d.height-5).attr('text-anchor','middle').text('关节');svg.append('text').attr('class','axis-title').attr('data-axis','y').attr('transform','rotate(-90)').attr('x',-(d.margin.top+ih/2)).attr('y',15).attr('text-anchor','middle').text('MSE (rad²)');
      const leg=svg.append('g').attr('transform',`translate(${Math.max(d.margin.left,d.width-245)},4)`);[['ESN','var(--viz-series-2)'],['Persistence','var(--viz-series-4)']].forEach((v,i)=>{leg.append('rect').attr('x',i*112).attr('width',14).attr('height',4).attr('y',3).attr('fill',v[1]);leg.append('text').attr('x',i*112+20).attr('y',9).text(v[0]);});
    }
    const ro=new ResizeObserver(()=>{drawLine();drawBars();}); ro.observe(root); drawLine();drawBars();
  })();
  </script>
</div>'''


if __name__ == "__main__":
    main()
