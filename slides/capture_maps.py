"""把簡報裡的兩張地圖（井分區、選井）畫成圖，給「讀不到海岸線」時使用。

    python slides/capture_maps.py      →  slides/img/{zh,en}_{areas,map}.webp
    之後再跑一次 build_slides.py，圖就會放進簡報。

地圖的海岸線由 plotly.js 從 cdn.plot.ly 讀取。發佈成網頁（不能對外讀取）或離線時讀不到，
deck.js 就改顯示這裡畫的圖。這支程式用 Microsoft Edge（headless）開本機的簡報，需要網路。
"""
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build_slides import LANGS, MAP_FIGS  # noqa: E402

SLIDE_OF = {'areas': 's-areas', 'map': 's-select'}       # 圖代號 → 所在投影片 id
EDGE = next(p for p in (r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
                        r'C:\Program Files\Microsoft\Edge\Application\msedge.exe') if os.path.exists(p))
PORT = 9335


def main():
    out_dir = HERE / 'img'
    out_dir.mkdir(exist_ok=True)
    prof = tempfile.mkdtemp(prefix='edge_maps_')
    proc = subprocess.Popen([EDGE, '--headless=new', f'--remote-debugging-port={PORT}', '--remote-allow-origins=*',
                             f'--user-data-dir={prof}', '--hide-scrollbars', '--no-first-run', 'about:blank'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            targets = json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/json'))
            break
        except OSError:
            time.sleep(0.5)
    page = next(t for t in targets if t['type'] == 'page')
    ws = websocket.create_connection(page['webSocketDebuggerUrl'], timeout=120, suppress_origin=True)
    n = [0]

    def cdp(method, **params):
        n[0] += 1
        ws.send(json.dumps({'id': n[0], 'method': method, 'params': params}))
        while True:
            m = json.loads(ws.recv())
            if m.get('id') == n[0]:
                if 'error' in m:
                    raise RuntimeError(f'{method}: {m["error"]}')
                return m.get('result', {})

    def js(expr):
        r = cdp('Runtime.evaluate', expression=expr, returnByValue=True)
        return None if 'exceptionDetails' in r else r['result'].get('value')

    def wait_for(expr, timeout=60):
        t = time.time()
        while time.time() - t < timeout:
            if js(expr):
                return True
            time.sleep(0.4)
        return False

    try:
        cdp('Page.enable')
        # 畫布 1920×1080 → 投影片縮放 1；像素密度 2，圖夠清楚
        cdp('Emulation.setDeviceMetricsOverride', width=1920, height=1080, deviceScaleFactor=2, mobile=False)
        for lang, L in LANGS.items():
            deck = Path(L['out']).as_uri()
            for fig in MAP_FIGS:
                cdp('Page.navigate', url='about:blank')
                time.sleep(0.2)
                cdp('Page.navigate', url=deck)
                wait_for("document.readyState === 'complete' && !!document.querySelector('section.slide.active')")
                k = js(f"[...document.querySelectorAll('section.slide')].findIndex(s => s.id === '{SLIDE_OF[fig]}') + 1")
                cdp('Page.navigate', url='about:blank')            # 只改 #頁碼 不會重新載入，先離開再開
                time.sleep(0.2)
                cdp('Page.navigate', url=f'{deck}#{k}')
                wait_for("document.readyState === 'complete'")
                sel = f"section.slide.active .chart[data-fig='{fig}']"
                ok = wait_for(f"(d => d && d.querySelector('.main-svg') && d.querySelector('path.land, .land path'))"
                              f"(document.querySelector(\"{sel}\"))")
                if not ok:
                    raise RuntimeError(f'{lang} {fig}: 地圖沒畫出海岸線（需要網路讀 cdn.plot.ly）')
                time.sleep(1.5)
                r = js(f"(r => [r.left + 1, r.top + 1, r.width - 2, r.height - 2])"
                       f"(document.querySelector(\"{sel}\").getBoundingClientRect())")
                shot = cdp('Page.captureScreenshot', format='png',
                           clip=dict(x=r[0], y=r[1], width=r[2], height=r[3], scale=1))
                im = Image.open(io.BytesIO(base64.b64decode(shot['data']))).convert('RGB')
                p = out_dir / f'{lang}_{fig}.webp'
                im.save(p, 'WEBP', quality=85, method=6)
                print(f'{p.name}  {im.width}×{im.height}  {p.stat().st_size // 1024} KB')
    finally:
        ws.close()
        proc.terminate()


if __name__ == '__main__':
    main()
