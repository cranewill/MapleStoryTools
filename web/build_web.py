#!/usr/bin/env python3
"""把模板图以 base64 内嵌进 index.html，生成自包含的单文件网页。

用法：
    python3 web/build_web.py

产物：
    web/dist/maple-lie-detect.html   单文件（含模板，但需同目录放 opencv.js）
"""
import base64
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, 'web')
DIST = os.path.join(WEB, 'dist')

SRC_HTML = os.path.join(WEB, 'index.html')
SRC_DETECT = os.path.join(WEB, 'detector.js')
TPL_FULL = os.path.join(ROOT, 'assets/raw/ref_full.png')
TPL_SAMP = os.path.join(ROOT, 'assets/raw/ref_samples.png')


def b64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('ascii')


def main():
    os.makedirs(DIST, exist_ok=True)

    html = open(SRC_HTML, encoding='utf-8').read()
    detect = open(SRC_DETECT, encoding='utf-8').read()

    full = b64(TPL_FULL)
    samp = b64(TPL_SAMP)
    print(f"模板 ref_full.png    {os.path.getsize(TPL_FULL)//1024} KB -> base64 {len(full)//1024} KB")
    print(f"模板 ref_samples.png {os.path.getsize(TPL_SAMP)//1024} KB -> base64 {len(samp)//1024} KB")

    # 1. 内嵌模板
    html = html.replace("'__TPL_FULL__'", f"'{full}'")
    html = html.replace("'__TPL_SAMP__'", f"'{samp}'")

    # 2. 内嵌 detector.js（替换外部 <script src>）
    html = html.replace(
        '<script src="detector.js"></script>',
        '<script>\n' + detect + '\n</script>'
    )

    out = os.path.join(DIST, 'maple-lie-detect.html')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"\n生成: {out}  ({os.path.getsize(out)//1024} KB)")

    # 3. 复制 opencv.js（体积大，单独文件）
    cv_src = os.path.join(WEB, 'opencv.js')
    if not os.path.exists(cv_src):
        cv_src = '/tmp/test_cv.js'
    if os.path.exists(cv_src):
        cv_dst = os.path.join(DIST, 'opencv.js')
        shutil.copy(cv_src, cv_dst)
        print(f"复制: {cv_dst}  ({os.path.getsize(cv_dst)//1024//1024} MB)")
    else:
        print("[警告] 找不到 opencv.js，请放到 web/ 目录下")

    print("\n完成。用法：")
    print("  1. 把 dist/ 整个文件夹拷贝到目标机器")
    print("  2. 用 Chrome / Edge 打开 maple-lie-detect.html")
    print("  （必须用 http 或 file 协议都行，但不能是 file:// + 子目录以外路径）")


if __name__ == '__main__':
    main()
