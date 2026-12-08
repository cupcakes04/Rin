"""M7 step 4d: how forgiving is the crowd rule? The checked test scored twice: as filed (crowd boxes are ignore
regions, D-34) and strict (crowd boxes removed, so any box in one is a false alarm and the people in it are not
counted). Strict is unfair the other way: crowds hold real people. The truth lies between the two.

    uv run python dev/research/m7_students/strict.py
"""
import json, sys
sys.path.insert(0, 'dev/research/m7_test_set'); sys.path.insert(0, 'dev/research/m7_students')
import score
from pool import m
import numpy as np
doc = json.loads((m.layout.run_dir('20261207-021039-export.coco-69be') / 'files' / 'annotations.json').read_text())
strict = {**doc, 'annotations': [a for a in doc['annotations'] if not a.get('iscrowd')]}
ids = [im['id'] for im in doc['images']]
res = {}
for l in open('workspace/research/m7_students/results.jsonl'):
    r = json.loads(l)
    if r['imgsz'] == 640 and r.get('stream') == 'camera': res[(r['selection'], r['n'], r['seed'])] = r['predict']  # the per-camera curve
models = {'stock@640': ['20261207-021040-yolo.predict-24c0'], 'sam3': ['20261206-081935-sam3.concept-1022']}
for a in ('random_turns', 'people_turns'):
    for n in (25, 500):
        models[f'{a} {n}'] = [res[(a, n, s)] for s in (0, 1, 2)]
crowd = [a for a in doc['annotations'] if a.get('iscrowd')]
cw = {}
for a in crowd: cw.setdefault(a['image_id'], []).append(a['bbox'])
def inside(d, boxes):
    x, y, w, h = d['bbox']
    for cx, cy, cw_, ch in boxes:
        iw = max(0, min(x+w, cx+cw_) - max(x, cx)); ih = max(0, min(y+h, cy+ch) - max(y, cy))
        if iw * ih >= 0.5 * w * h: return True
    return False
print('crowd regions', len(crowd), 'on', len(cw), 'frames; people', len(strict['annotations']))
for name, pids in models.items():
    fw, st, inn = [], [], []
    for pid in pids:
        d = score.detections(doc, pid)
        fw.append(score.ap(doc, d, ids)[0]); st.append(score.ap(strict, d, ids)[0])
        hi = [x for k, v in d.items() for x in v if x['score'] >= 0.5]
        inn.append(sum(inside(x, cw.get(k, [])) for k, v in d.items() for x in v if x['score'] >= 0.5) / max(1, len(hi)))
    print(f'{name:18s} forgiving {np.mean(fw):.3f}  strict {np.mean(st):.3f}  drop {np.mean(fw)-np.mean(st):+.3f}  boxes>=0.5 inside a crowd {np.mean(inn):.0%}')
