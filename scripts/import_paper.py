#!/usr/bin/env python3
"""把 Notion 論文清單的「速覽」批次轉成站內的論文心得頁。

用法：
    python3 scripts/import_paper.py 速覽資料夾/          # 整個資料夾
    python3 scripts/import_paper.py 速覽資料夾/a.md      # 單篇
    python3 scripts/build.py

每篇一個 .md，檔名就是網頁檔名用的英文短名。開頭是基本資料，下面貼速覽原文：

    title: 論文全名
    link: https://arxiv.org/abs/2611.19136
    org: Meta
    tags: ASR, Streaming, KV Cache（照 Notion 的寫法，會直接顯示）
    date: 2026-11-23
    note: 自己的一兩句心得（可省略）
    report: Notion「讀書報告」子頁的公開連結（不是清單那一列；沒有就省略）
    ---
    <b>一句話結論</b>：……
    <b>重點</b>
    - ……

只會收「一句話結論」和「重點」，「可延伸方向」與其他段落一律不收。
可以重複執行：內容沒變就跳過，改版型時重跑一次即可，不用再讀 Notion。
有問題的篇會列出來並略過，不影響其他篇。提到公司或自己專案的字眼也算問題，
確認沒關係的句子，在基本資料加一行 checked: yes。
"""

import argparse
import html
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import shell                                              # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / 'research' / 'papers'

# 每篇都會放在論文連結下面
CREDIT = '由 Claude 協助整理，數字以原論文為準'

# 可能指到公司或自己專案的字眼
WORDS = r'我們|我司|公司|團隊|本案|專案|客戶|內部|同事'

# 站內不載入數學套件，只處理速覽會用到的簡單符號
SYMBOLS = {
    'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ', 'epsilon': 'ε', 'eta': 'η',
    'theta': 'θ', 'kappa': 'κ', 'lambda': 'λ', 'mu': 'μ', 'pi': 'π', 'rho': 'ρ',
    'sigma': 'σ', 'tau': 'τ', 'phi': 'φ', 'psi': 'ψ', 'omega': 'ω', 'Delta': 'Δ',
    'Sigma': 'Σ', 'times': '×', 'cdot': '·', 'le': '≤', 'leq': '≤', 'ge': '≥', 'geq': '≥',
    'approx': '≈', 'pm': '±', 'to': '→', 'rightarrow': '→', 'infty': '∞', 'in': '∈',
}


class Problem(Exception):
    pass


def math(tex):
    s = re.sub(r'\\(?:text|mathrm|mathbf)\{([^{}]*)\}', r'\1', tex.strip())
    s = re.sub(r'\\([A-Za-z]+)', lambda m: SYMBOLS.get(m.group(1), m.group(0)), s)
    s = html.escape(s.replace(r'\%', '%'))
    s = re.sub(r'_(?:\{([^{}]*)\}|(\w))', lambda m: f'<sub>{m.group(1) or m.group(2)}</sub>', s)
    s = re.sub(r'\^(?:\{([^{}]*)\}|(\w))', lambda m: f'<sup>{m.group(1) or m.group(2)}</sup>', s)
    if re.search(r'[\\{}]', s):
        raise Problem(f'數學式太複雜，請改用文字描述：${tex}$')
    return f'<i>{s}</i>'


def inline(text):
    """Notion 的行內格式 → HTML。其他標籤一律移除。"""
    keep = []

    def stash(fragment):
        keep.append(fragment)
        return f'\x00{len(keep) - 1}\x00'

    text = re.sub(r'\$([^$]+)\$', lambda m: stash(math(m.group(1))), text)
    text = re.sub(r'`([^`]+)`', lambda m: stash(f'<code>{html.escape(m.group(1))}</code>'), text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'<(/?)b>', lambda m: stash(f'<{m.group(1)}strong>'), text)
    text = re.sub(r'</?[a-zA-Z][^<>]*>', '', text)
    text = re.sub(r'\\([^\w\s])', r'\1', text)
    text = html.escape(html.unescape(text), quote=False)
    return re.sub('\x00(\\d+)\x00', lambda m: keep[int(m.group(1))], text)


def parse(src):
    """取出一句話結論與重點。遇到下一個粗體段落標題就停。"""
    plain = lambda ln: re.sub(r'</?b>|\*\*', '', ln).strip()
    summary, points, mode = '', [], None
    for ln in src.splitlines():
        p = plain(ln)
        if p.startswith('一句話結論'):
            summary = re.sub(r'^\s*(?:<b>|\*\*)?一句話結論(?:</b>|\*\*)?\s*[：:]\s*', '', ln).strip()
            mode = None
        elif p.rstrip('：:') == '重點':
            mode = 'points'
        elif mode == 'points' and re.match(r'\s*[-*•]\s+', ln):
            points.append(re.sub(r'^\s*[-*•]\s+', '', ln).strip())
        elif mode == 'points' and p:
            break
    if not summary or not points:
        raise Problem('找不到「一句話結論」或「重點」')
    return summary, points


def convert(path):
    """轉一篇，回傳 (輸出路徑, 有沒有變動)。"""
    slug = path.stem
    head, sep, src = path.read_text(encoding='utf-8').partition('\n---\n')
    f = {k.strip(): v.strip() for k, _, v in (ln.partition(':') for ln in head.splitlines())}
    missing = [k for k in ('title', 'link', 'date') if not f.get(k)]
    if not sep or missing:
        raise Problem('基本資料缺少 ' + (', '.join(missing) or '--- 分隔線'))
    if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', slug):
        raise Problem('檔名只能用小寫英數字和連字號')
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', f['date']):
        raise Problem('date 要寫成 YYYY-MM-DD')
    for k in ('link', 'report'):
        if f.get(k) and not f[k].startswith('https://'):
            raise Problem(f'{k} 要用 https 連結')
    if re.search(r'drive\.google|docs\.google', f['link']):
        raise Problem('link 要用公開的論文頁，不用 Drive 連結')

    summary, points = parse(src)
    note, report = f.get('note', ''), f.get('report', '')
    if f.get('checked') != 'yes':
        hits = [t for t in [summary, *points, note] if re.search(WORDS, t)]
        if hits:
            raise Problem('可能提到公司或自己的專案：' + ' / '.join(hits))

    m = re.search(r'arxiv\.org/abs/([\d.]+)', f['link'])
    label = f'arXiv:{m.group(1)}' if m else '論文頁'
    info = f'論文：<a href="{html.escape(f["link"])}">{label}</a>'
    if f.get('org'):
        info += ' · ' + html.escape(f['org'])
    body = [f'<p>{info}</p>', f'<p>{CREDIT}</p>',
            '<!-- BUILD:tags=self -->', '<!-- /BUILD -->',
            '<h2>一句話結論</h2>', f'<p>{inline(summary)}</p>',
            '<h2>重點</h2>', '<ul>', *(f'<li>{inline(p)}</li>' for p in points), '</ul>']
    if note:
        body += ['<h2>我的心得</h2>', f'<p>{inline(note)}</p>']
    if report:
        body.append(f'<p><a href="{html.escape(report)}">完整讀書報告（Notion）→</a></p>')

    page = shell.render(
        title=f['title'], date=f['date'], date_label=f['date'], category='research/papers',
        tags=f.get('tags', ''),
        summary=html.unescape(re.sub(r'<[^>]+>', '', inline(summary))).replace('--', '–'),
        body='\n'.join('      ' + ln for ln in body),
        depth=2, up='', cat_label='Paper Notes')

    out = OUT / f'{f["date"]}-{slug}.html'
    for p in OUT.glob(f'*-{slug}.html'):
        if p.name[11:-5] == slug and p != out:
            raise Problem(f'已經有 {p.name}，日期不同，請確認')
    # 導覽列和 tag 由 build.py 填，比對前先拿掉
    strip = lambda t: re.sub(r'(<!-- BUILD:\S+ -->).*?(<!-- /BUILD -->)', r'\1\2', t, flags=re.S)
    if out.exists() and strip(out.read_text(encoding='utf-8')) == strip(page):
        return out, False
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding='utf-8')
    return out, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source', nargs='+', help='速覽 .md 檔或資料夾')
    args = ap.parse_args()
    files = []
    for s in map(pathlib.Path, args.source):
        files += sorted(s.glob('*.md')) if s.is_dir() else [s]

    made = same = 0
    bad = []
    for p in files:
        try:
            out, changed = convert(p)
        except Problem as e:
            bad.append(f'{p.name}：{e}')
            continue
        made, same = made + changed, same + (not changed)
        if changed:
            print(f'  →  {out.relative_to(ROOT)}')
    print(f'新增或更新 {made} 篇，沒變動 {same} 篇，要處理 {len(bad)} 篇')
    for b in bad:
        print('  !! ' + b, file=sys.stderr)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
