"""Select long-tail Google Play apps by a documented, rule-based procedure.

Rule: for each macro-category, run fixed search queries (en-US store), keep apps whose
install bucket is between 100,000+ and 5,000,000+ (i.e., fewer than 10 million installs),
with at least 3,000 ratings, released before 2025-01-01, not among the top-20 apps.
Candidates are ranked by first appearance in the query order; the first four per category
are retained.
"""
import json, re, time
from datetime import datetime
from google_play_scraper import search, app

TOP = {'com.king.candycrushsaga','com.dropbox.android','com.facebook.katana','com.facebook.lite',
       'com.facebook.orca','flipboard.app','com.instagram.android','jp.naver.line.android',
       'com.microsoft.office.powerpoint','com.microsoft.office.word','com.netflix.mediaclient',
       'com.lenovo.anyshare.gps','com.skype.raider','com.snapchat.android','com.spotify.music',
       'com.kiloo.subwaysurf','com.zhiliaoapp.musically','com.twitter.android','com.viber.voip','com.whatsapp'}

QUERIES = {
    'communication': ['private messenger app', 'video calling app', 'group chat app'],
    'social': ['social network app', 'photo sharing community', 'local community app'],
    'productivity_tools': ['pdf editor', 'note taking app', 'file transfer app'],
    'entertainment_news': ['music player app', 'podcast app', 'news reader app'],
    'games': ['match 3 puzzle game', 'endless runner game', 'casual puzzle game'],
}
OK_BUCKETS = {'100,000+', '500,000+', '1,000,000+', '5,000,000+'}


def parse_released(s):
    if not s:
        return None
    for fmt in ('%b %d, %Y', '%B %d, %Y'):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            pass
    return None


def main():
    selected, log = {}, []
    for cat, qs in QUERIES.items():
        picks, seen = [], set()
        for q in qs:
            try:
                res = search(q, lang='en', country='us', n_hits=30)
            except Exception as e:
                log.append({'cat': cat, 'query': q, 'error': str(e)})
                continue
            for r in res:
                pid = r.get('appId')
                if not pid or pid in seen or pid in TOP:
                    continue
                seen.add(pid)
                try:
                    a = app(pid, lang='en', country='us')
                except Exception:
                    continue
                rel = parse_released(a.get('released'))
                rec = {'appId': pid, 'title': a.get('title'), 'installs': a.get('installs'),
                       'ratings': a.get('ratings'), 'score': a.get('score'), 'genre': a.get('genre'),
                       'released': a.get('released'), 'developer': a.get('developer'), 'query': q}
                ok = (a.get('installs') in OK_BUCKETS and (a.get('ratings') or 0) >= 3000
                      and rel is not None and rel < datetime(2025, 1, 1))
                rec['eligible'] = bool(ok)
                log.append({'cat': cat, **rec})
                if ok and len(picks) < 4:
                    picks.append(rec)
                time.sleep(0.3)
            if len(picks) >= 4:
                break
        selected[cat] = picks
        print(cat, [p['title'] for p in picks])
    json.dump({'selected': selected, 'log': log, 'date': datetime.now().isoformat()},
              open('data/raw/gplay_2026/longtail_selection.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
