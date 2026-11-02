"""Collect Google Play reviews with full metadata for corpus C2 (fresh 2026 snapshot).

Stores reviewId, content, score, thumbsUpCount, reviewCreatedVersion, at, reply flag.
User names and profile images are discarded at collection time.
"""
import json, os, time, hashlib
from datetime import datetime
from google_play_scraper import reviews, Sort, app

OUT = 'data/raw/gplay_2026'
TARGET = 6000
PAGE = 200

TOP = {'Candy Crush Saga': 'com.king.candycrushsaga', 'Dropbox': 'com.dropbox.android',
       'Facebook': 'com.facebook.katana', 'Facebook Lite': 'com.facebook.lite',
       'Facebook Messenger': 'com.facebook.orca', 'Flipboard': 'flipboard.app',
       'Instagram': 'com.instagram.android', 'LINE': 'jp.naver.line.android',
       'Microsoft PowerPoint': 'com.microsoft.office.powerpoint',
       'Microsoft Word': 'com.microsoft.office.word', 'Netflix': 'com.netflix.mediaclient',
       'SHAREit': 'com.lenovo.anyshare.gps', 'Snapchat': 'com.snapchat.android',
       'Spotify': 'com.spotify.music', 'Subway Surfers': 'com.kiloo.subwaysurf',
       'TikTok': 'com.zhiliaoapp.musically', 'Twitter': 'com.twitter.android',
       'Viber': 'com.viber.voip', 'WhatsApp': 'com.whatsapp'}

KEEP = ('reviewId', 'content', 'score', 'thumbsUpCount', 'reviewCreatedVersion', 'at', 'appVersion')


def fetch(pid, label, stratum, target=TARGET):
    path = os.path.join(OUT, f'{pid}.jsonl')
    if os.path.exists(path) and os.path.getsize(path) > 0:
        n = sum(1 for _ in open(path, encoding='utf-8'))
        print(f'skip {pid} ({n})', flush=True)
        return n
    rows, tok, tries = [], None, 0
    while len(rows) < target:
        try:
            batch, tok = reviews(pid, lang='en', country='us', sort=Sort.NEWEST, count=PAGE,
                                 continuation_token=tok)
        except Exception as e:
            tries += 1
            if tries > 4:
                print(f'  {pid} aborted after error: {type(e).__name__}', flush=True)
                break
            time.sleep(5 * tries)
            continue
        if not batch:
            break
        for r in batch:
            rec = {k: r.get(k) for k in KEEP}
            rec['at'] = r['at'].isoformat() if r.get('at') else None
            rec['has_reply'] = bool(r.get('replyContent'))
            rec['app'] = label
            rec['appId'] = pid
            rec['stratum'] = stratum
            rows.append(rec)
        if tok is None:
            break
        time.sleep(0.4)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{pid}: {len(rows)}', flush=True)
    return len(rows)


def main():
    meta = {}
    sel = json.load(open(os.path.join(OUT, 'longtail_selection.json'), encoding='utf-8'))
    targets = [(lab, pid, 'top20') for lab, pid in TOP.items()]
    for cat, picks in sel['selected'].items():
        for p in picks:
            targets.append((p['title'], p['appId'], f'longtail:{cat}'))
    total = 0
    for lab, pid, stratum in targets:
        try:
            a = app(pid, lang='en', country='us')
            meta[pid] = {'app': lab, 'title': a.get('title'), 'installs': a.get('installs'),
                         'ratings': a.get('ratings'), 'score': a.get('score'), 'genre': a.get('genre'),
                         'released': a.get('released'), 'updated': a.get('updated'),
                         'version': a.get('version'), 'stratum': stratum}
        except Exception as e:
            meta[pid] = {'app': lab, 'stratum': stratum, 'error': str(e)[:100]}
        total += fetch(pid, lab, stratum)
    meta['_collected'] = datetime.now().isoformat()
    meta['_total_rows'] = total
    json.dump(meta, open(os.path.join(OUT, 'app_metadata.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('TOTAL', total)


if __name__ == '__main__':
    main()
