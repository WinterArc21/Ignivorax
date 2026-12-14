"""Opens web/index.html in headless Chromium so it can be stepped frame by frame."""
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
TYPES = {'.html': 'text/html', '.jpg': 'image/jpeg', '.mp3': 'audio/mpeg', '.txt': 'text/plain'}
THREE_DIR = os.environ.get('THREE_DIR')   # optional local copy of the three@0.170.0 npm package

async def open_page(p, w, h):
    browser = await p.chromium.launch(args=['--use-gl=angle', '--use-angle=swiftshader',
                                            '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'])
    page = await browser.new_page(viewport={'width': w, 'height': h})

    async def route(r):
        url = r.request.url
        if THREE_DIR and 'three@0.170.0/' in url:
            return await r.fulfill(path=os.path.join(THREE_DIR, url.split('three@0.170.0/')[1]),
                                   content_type='text/javascript')
        if not url.startswith('http://page.test/'):
            return await r.continue_()
        f = ROOT / 'web' / url.split('http://page.test/')[1]
        if f.exists():
            return await r.fulfill(path=str(f), content_type=TYPES.get(f.suffix, 'application/octet-stream'))
        await r.fulfill(status=404, body='')

    await page.route('**/*', route)
    await page.goto('http://page.test/index.html')
    await page.wait_for_function('window.__api !== undefined', timeout=120000)
    await page.evaluate('window.__api.stop()')
    return browser, page
