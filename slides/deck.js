/* 投影片播放：縮放、翻頁、目錄、全螢幕，以及圖表的切換、滑桿、分層表 */
(() => {
  'use strict';
  const W0 = 1920, H0 = 1080;
  const stage = document.getElementById('stage');
  const slides = Array.from(stage.querySelectorAll('.slide'));
  // 放在網頁框架裡（例如發佈成網頁）時，「下載 PNG」按鈕會被擋，按了沒反應：拿掉
  const framed = (() => { try { return window.self !== window.top; } catch (e) { return true; } })();
  const PLOT_CFG = { displaylogo: false, responsive: false,
                     modeBarButtonsToRemove: ['lasso2d', 'select2d'].concat(framed ? ['toImage'] : []) };
  let cur = -1;
  let scale = 1;

  // ------------------------------------------------------------ 縮放：畫布固定 1920×1080，等比放進視窗
  function fit() {
    const W = window.innerWidth, H = window.innerHeight;
    scale = Math.min(W / W0, H / H0);
    stage.style.transform = `translate(${(W - W0 * scale) / 2}px, ${(H - H0 * scale) / 2}px) scale(${scale})`;
    if (cur >= 0) renderCharts(slides[cur]);
  }

  // ------------------------------------------------------------ 圖表：第一次翻到那一頁才畫
  function figure(id) {
    const f = JSON.parse(document.getElementById('fig-' + id).textContent);   // 每次都解析一份新的
    return { data: f.data, layout: f.layout };
  }

  function draw(div, id) {
    const f = figure(id);
    f.layout.width = div.clientWidth;
    f.layout.height = div.clientHeight;
    const first = !div.dataset.drawn;
    div.dataset.drawn = '1';
    div.dataset.current = id;
    div.dataset.scale = scale;
    const p = first ? Plotly.newPlot(div, f.data, f.layout, PLOT_CFG) : Plotly.react(div, f.data, f.layout, PLOT_CFG);
    return p.then(() => div.dispatchEvent(new Event('figdrawn')), () => staticFigure(div, id));
  }

  // 地圖要從網路讀海岸線（cdn.plot.ly 的 topojson）。讀不到（離線、或網頁版擋掉對外讀取）時，
  // 改放 build_slides.py 事先畫好的圖（<script type="text/plain" id="img-代號">），說明文字換成 data-static-text。
  function staticFigure(div, id) {
    const src = document.getElementById('img-' + id);
    if (!src) return;
    try { Plotly.purge(div); } catch (e) { /* 沒畫成也沒關係 */ }
    const img = new Image();
    img.className = 'static-fig';
    img.alt = div.dataset.alt || '';
    img.src = src.textContent.trim();
    div.replaceChildren(img);
    div.dataset.static = '1';
    div.closest('.slide').querySelectorAll('[data-static-text]').forEach(e => { e.textContent = e.dataset.staticText; });
  }

  function renderCharts(slide) {
    slide.querySelectorAll('.chart[data-fig]').forEach(div => {
      if (div.dataset.static) return;
      if (!div.dataset.drawn) draw(div, div.dataset.fig);
      else if (+div.dataset.scale !== scale) {          // 視窗大小變了：重畫一次，游標位置才準
        div.dataset.scale = scale;
        Plotly.react(div, div.data, div.layout, PLOT_CFG);
      }
    });
  }

  // ------------------------------------------------------------ 翻頁
  function go(i, back) {
    i = Math.max(0, Math.min(slides.length - 1, i));
    if (i === cur) return;
    if (cur >= 0) slides[cur].classList.remove('active');
    cur = i;
    const s = slides[cur];
    s.querySelectorAll('.step').forEach(e => e.classList.toggle('shown', !!back));
    s.classList.add('active');
    renderCharts(s);
    history.replaceState(null, '', '#' + (cur + 1));
    document.getElementById('nav-count').textContent = `${cur + 1} / ${slides.length}`;
    document.querySelector('#progress div').style.width = `${(cur + 1) / slides.length * 100}%`;
    document.querySelectorAll('#toc-list li').forEach((li, k) => li.classList.toggle('cur', k === cur));
  }
  function next() {
    const pending = slides[cur].querySelector('.step:not(.shown)');   // 還有沒出現的條目：先出現
    if (pending) pending.classList.add('shown');
    else go(cur + 1);
  }
  function prev() { go(cur - 1, true); }
  function goId(id) { const k = slides.findIndex(s => s.id === id); if (k >= 0) go(k); }

  // ------------------------------------------------------------ 目錄、全螢幕
  const toc = document.getElementById('toc');
  function toggleToc(show) {
    toc.hidden = show === undefined ? !toc.hidden : !show;
  }
  function buildToc() {
    const list = document.getElementById('toc-list');
    slides.forEach((s, k) => {
      const li = document.createElement('li');
      const b = document.createElement('button');
      b.textContent = s.dataset.title || (document.documentElement.lang.startsWith('zh') ? `第 ${k + 1} 頁` : `Slide ${k + 1}`);
      b.addEventListener('click', () => { toggleToc(false); go(k); });
      li.appendChild(b);
      list.appendChild(li);
    });
    toc.addEventListener('click', e => { if (e.target === toc) toggleToc(false); });
  }
  function fullscreen() {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen().catch(() => {});
  }

  // ------------------------------------------------------------ 互動元件
  function setupControls() {
    // 選單切換圖：<select data-target="圖的 id">，option 的 value 是圖的代號
    document.querySelectorAll('select[data-target]').forEach(sel => {
      sel.addEventListener('change', () => { draw(document.getElementById(sel.dataset.target), sel.value); sel.blur(); });
    });
    // 按鈕切換圖：<div class="seg" data-target="圖的 id"><button data-fig="代號">
    document.querySelectorAll('.seg[data-target]').forEach(seg => {
      seg.querySelectorAll('button').forEach(btn => btn.addEventListener('click', () => {
        seg.querySelectorAll('button').forEach(b => b.classList.toggle('on', b === btn));
        draw(document.getElementById(seg.dataset.target), btn.dataset.fig);
        btn.blur();
      }));
    });
    // 流程卡：點了跳到那一步
    document.querySelectorAll('[data-goto]').forEach(b => b.addEventListener('click', () => goId(b.dataset.goto)));

    // GR 截止值滑桿：只改單井解釋圖的前兩條軌跡（截止線、黃色砂岩塗色）
    const cut = document.getElementById('grcut');
    if (cut) {
      const chart = document.getElementById(cut.dataset.chart);
      const out = document.getElementById('grcut-out');
      const apply = () => {
        const v = +cut.value;
        out.textContent = `${v} API`;
        if (!chart.data || chart.data.length < 3) return;
        const g = chart.data[2].x;
        Plotly.restyle(chart, {
          x: [Array.from(g, () => v), Array.from(g, x => (x === null || Number.isNaN(x) ? null : Math.min(x, v)))],
        }, [0, 1]);
      };
      cut.addEventListener('input', apply);
      cut.addEventListener('change', () => cut.blur());
      chart.addEventListener('figdrawn', apply);           // 換井後套用目前的截止值
    }

    // 分層表：選井 → 表格內容
    const topsSel = document.getElementById('tops-well');
    if (topsSel) {
      const tops = JSON.parse(document.getElementById('data-tops').textContent);
      const body = document.querySelector('#tops-table tbody');
      const fill = () => {
        body.innerHTML = '';
        (tops[topsSel.value] || []).forEach(row => {
          const tr = document.createElement('tr');
          row.forEach(v => { const td = document.createElement('td'); td.textContent = v; tr.appendChild(td); });
          body.appendChild(tr);
        });
      };
      topsSel.addEventListener('change', () => { fill(); topsSel.blur(); });
      fill();
    }
  }

  // ------------------------------------------------------------ 鍵盤與滑鼠
  function setupKeys() {
    window.addEventListener('keydown', e => {
      if (e.target.closest && e.target.closest('input, select, textarea')) {
        if (e.key === 'Escape') e.target.blur();
        return;                                            // 正在操作選單或滑桿：方向鍵給它用
      }
      if (!toc.hidden) {
        if (['Escape', 'o', 'O'].includes(e.key)) { toggleToc(false); e.preventDefault(); }
        return;
      }
      const k = e.key;
      if (['ArrowRight', 'ArrowDown', 'PageDown', ' ', 'n', 'N'].includes(k)) next();
      else if (['ArrowLeft', 'ArrowUp', 'PageUp', 'p', 'P', 'Backspace'].includes(k)) prev();
      else if (k === 'Home') go(0);
      else if (k === 'End') go(slides.length - 1, true);
      else if (k === 'o' || k === 'O') toggleToc();
      else if (k === 'f' || k === 'F') fullscreen();
      else return;
      e.preventDefault();
    });
    document.getElementById('nav-prev').addEventListener('click', e => { prev(); e.currentTarget.blur(); });
    document.getElementById('nav-next').addEventListener('click', e => { next(); e.currentTarget.blur(); });
    document.getElementById('nav-toc').addEventListener('click', e => { toggleToc(); e.currentTarget.blur(); });
    document.getElementById('nav-fs').addEventListener('click', e => { fullscreen(); e.currentTarget.blur(); });
    let idle;
    window.addEventListener('mousemove', () => {             // 移動滑鼠時導覽列變清楚
      document.body.classList.add('mouse');
      clearTimeout(idle);
      idle = setTimeout(() => document.body.classList.remove('mouse'), 1800);
    });
    window.addEventListener('resize', fit);
  }

  // ------------------------------------------------------------ 開始
  slides.forEach((s, k) => s.querySelectorAll('.pageno').forEach(p => { p.textContent = `${k + 1} / ${slides.length}`; }));
  buildToc();
  setupControls();
  setupKeys();
  fit();
  const start = parseInt(location.hash.slice(1), 10);
  go(Number.isFinite(start) ? start - 1 : 0, true);
})();
