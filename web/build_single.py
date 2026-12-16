#!/usr/bin/env python3
"""构建真正的单文件版本：把 OpenCV.js 也内嵌进 HTML。

产物只有一个 .html，双击就能用，不需要任何同目录文件。
代价：文件约 11MB，首次打开需要解析较久。
"""
import base64, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, 'web')
DIST = os.path.join(WEB, 'dist')
os.makedirs(DIST, exist_ok=True)

html = open(os.path.join(DIST, 'maple-lie-detect.html'), encoding='utf-8').read()
cv_js = open(os.path.join(DIST, 'opencv.js'), encoding='utf-8', errors='ignore').read()

print(f"原 HTML      {len(html)/1024/1024:.2f} MB")
print(f"opencv.js    {len(cv_js)/1024/1024:.2f} MB")

# 把 <script src="opencv.js"></script> 替换为内联
inline = '<script>\n' + cv_js + '\n</script>'
assert '<script src="opencv.js"></script>' in html, "未找到 opencv.js 引用"
out_html = html.replace('<script src="opencv.js"></script>', inline)

out = os.path.join(DIST, 'maple-lie-detect-single.html')
with open(out, 'w', encoding='utf-8') as f:
    f.write(out_html)
print(f"\n生成单文件: {out}  {os.path.getsize(out)/1024/1024:.2f} MB")

# ---- 另外生成 CDN 版：单文件但 OpenCV 走 CDN，体积只 0.6MB ----
cdn_tag = ('<script src="https://cdn.jsdelivr.net/npm/'
           '@techstark/opencv-js@4.10.0-release.1/dist/opencv.js"></script>')
script_start = out_html.rfind('<script>', 0, out_html.find(inline[:40]) + 1)
if script_start < 0:
    script_start = out_html.find(inline)
cdn_html = out_html[:script_start] + cdn_tag + out_html[script_start + len(inline):]
out_cdn = os.path.join(DIST, 'maple-lie-detect-cdn.html')
with open(out_cdn, 'w', encoding='utf-8') as f:
    f.write(cdn_html)
print(f"生成 CDN 版: {out_cdn}  {os.path.getsize(out_cdn)/1024:.0f} KB  (需联网)")
