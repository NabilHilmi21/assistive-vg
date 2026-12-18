"""Kalibrasi validasi tanpa inferensi ulang. Jalankan python calibrate.py --output hasil_baru."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from src.geometry import arah_jam, estimasi_jarak, hitung_iou, is_center_hit
from src.metrics import evaluasi_rekaman, hitung_kecerahan
from src.pipeline import select_candidate
from src.spatial import pilih_top1
from src.translator import parse_kueri_kamus
from src.validation import ROOT, PRIOR, START, annotations, load_candidates, read_csv


def cuts(curve, n_pos, n_neg):
    """Gunakan median bawah dari semua ambang seri untuk kedua aturan."""
    feasible = {t: (h,f) for t,(h,f) in curve.items() if 2*h >= n_pos}
    budget = {t: (h,f) for t,(h,f) in curve.items() if 20*f <= n_neg}

    def choose(points, minimize_far):
        def rank(pair):
            hits, alarms = pair
            return (alarms, -hits) if minimize_far else (-hits, alarms)
        best = min(points.values(), key=rank)
        ties = sorted(t for t, pair in points.items() if pair == best)
        return ties[(len(ties) - 1) // 2]

    return {"utama": (choose(feasible or curve, bool(feasible)), bool(feasible)),
            "far_maks_5": (choose(budget, False), True)}


def outcome(row, t):
    p = row["pred"]
    if p and p["score"] <= t/1000:
        raise ValueError("Prediksi tidak melewati ambang")
    if row["tipe"] == "negatif":
        return "alarm palsu" if p else "ditolak benar"
    if not p:
        return "tidak ditemukan"
    return "tepat" if hitung_iou(p["box"], row["gt_box"]) >= .5 else "salah lokasi"


def explain(d, t, pred, strict):
    if not d["relation"]:
        return None, "nonrelasi"
    ref = pilih_top1([r for r in d["references"] if r["score"] > t/1000])
    if not any(x["score"] > t/1000 for x in d["targets"]):
        return ref, "tanpa target"
    if ref is None:
        return None, "tolak tanpa acuan" if strict else "fallback"
    return ref, "spasial" if pred else "arah tidak cocok"


def grid(rows,preds,ids):
    pos = [i for i in ids if rows[i]['tipe']!='negatif']
    neg = [i for i in ids if rows[i]['tipe']=='negatif']
    if not pos or not neg:
        raise ValueError('Perlu kedua jenis kueri')
    curve = {}
    for t in preds[0]:
        hits = sum(preds[i][t] is not None and hitung_iou(preds[i][t]['box'],rows[i]['gt_box'])>=.5 for i in pos)
        curve[t] = hits,sum(preds[i][t] is not None for i in neg)
    return curve


def runs(values):
    spans = []
    for t in sorted(values):
        if not spans or spans[-1][1]+1 != t:
            spans.append([t,t])
        else:
            spans[-1][1]=t
    return [[a/1000,b/1000] for a,b in spans]


def reference_gt(r, boxes):
    # Pemetaan khusus audit sesudah prediksi. Tiap kategori acuan unik dalam foto.
    names = {'keys':'kunci','wristwatch':'jam_tangan','tissue box':'kotak_tisu',
             'white charger':'charger_putih','laptop':'laptop','book':'buku_biru'}
    name = names[parse_kueri_kamus(r['teks_id'])['ref_en']]
    (ref,) = [(idx,box) for idx,(cat,box) in boxes.items() if cat==name]
    return ref


def detail(r, ref, why, prompts, boxes, t):
    pred, gt = r['pred'], r['gt_box']
    box = pred['box'] if pred else None
    rid, rb = reference_gt(r,boxes) if r['tipe']=='relasi' else (None,None)
    keys = ('query_id','image','video_id','tipe','teks_id','annotation_id')
    return dict({k:r[k] for k in keys}, prompt=json.dumps(prompts), jalur=why,
                label=pred['label'] if pred else '', skor=pred['score'] if pred else None,
                box=json.dumps(box) if pred else '', hasil=outcome(r,t),
                iou=(hitung_iou(box,gt) if box else 0.) if gt else None,
                jam=arah_jam(box,r['W'],r['H']) if box else None,
                jam_gt=arah_jam(gt,r['W'],r['H']) if gt else None,
                acuan_id=rid, acuan_label=ref['label'] if ref else '',
                acuan_skor=ref['score'] if ref else None,
                acuan_box=json.dumps(ref['box']) if ref else '',
                acuan_iou=hitung_iou(ref['box'],rb) if ref else None)


def summarize(details):
    count = Counter(d['hasil'] for d in details)
    rel = [d for d in details if d['tipe']=='relasi']
    assert len(details)==60 and len(rel)==12
    assert count['alarm palsu']+count['ditolak benar']==20
    return dict(tepat=count['tepat'], salah_lokasi=count['salah lokasi'],
                abstensi_positif=count['tidak ditemukan'], alarm=count['alarm palsu'],
                acc1=count['tepat']/40, far=count['alarm palsu']/20,
                relasi_tepat=sum(d['hasil']=='tepat' for d in rel),
                relasi_salah=sum(d['hasil']=='salah lokasi' for d in rel),
                relasi_dijawab=sum(bool(d['box']) for d in rel),
                acuan_ada=sum(d['acuan_iou'] is not None for d in rel),
                acuan_tepat=sum((d['acuan_iou'] or 0)>=.5 for d in rel),
                fallback=sum(d['jalur']=='fallback' for d in rel))


def series(rgb, d, start, strict):
    if d['split']!='validation' or d['floor']!=start/1000:
        raise ValueError('Split atau batas bawah tidak sesuai')
    # Evaluasi ulang saat suatu skor target atau acuan melewati ambang.
    scores = sorted((x['score'] for x in d['targets']+d['references']), reverse=True)
    result = {}
    for t in range(start,1001):
        if t==start or (scores and scores[-1]<=t/1000):
            while scores and scores[-1]<=t/1000:
                scores.pop()
            pred = select_candidate(rgb,d['teks_id'],d['targets'],d['references'],t/1000,strict=strict)
        result[t] = pred
    return result


def check_prior(rec, row, preds):
    t = round(float(rec['ambang'])*1000)
    p = preds[t]
    box = p['box'] if p else None
    score = p['score'] if p else None
    jam = arah_jam(box,row['W'],row['H']) if p else None
    if ((box, score, jam) != tuple(json.loads(rec[k] or 'null') for k in ('box','skor','jam'))
            or rec['hasil']!=outcome(dict(row,pred=p),t)):
        raise ValueError(f"Prediksi berbeda dari tahap 16A–C pada {rec}")


def metric_rows(rows):
    results = evaluasi_rekaman(rows)
    n, neg = results.pop('n_pos'), results.pop('n_neg')
    answers = sum(r['tipe']!='negatif' and r['pred_box'] is not None for r in rows)
    hits = round(n*results['acc1'][0])
    center = round(n*results['center_hit'][0])
    denoms = dict(far=neg, miou_cond=answers, jam_exact_cond_iou=hits, jam_pm1_cond_iou=hits,
                  jam_exact_cond_ch=center, jam_pm1_cond_ch=center)
    for key,(value,lo,hi) in results.items():
        size = denoms.get(key,n)
        if size:
            continuous = key.startswith('miou')
            yield dict(metrik=key,n=size,jumlah=None if continuous else round(size*value),nilai=value,
                       metode='bootstrap' if continuous else 'Wilson',bawah_95=lo,atas_95=hi)


def grouped(rows, info):
    groups = {'semua':rows}
    for r in rows:
        for field in ('tipe','pencahayaan','kepadatan','video_id'):
            groups.setdefault(field+'='+r[field],[]).append(r)
    for name,subset in groups.items():
        for record in metric_rows(subset):
            yield dict(info,kelompok=name,**record)


def predictions(rows, data, images, preds, cuts_by_video, boxes, strict):
    details, sample = [], []
    for row,d,series_ in zip(rows,data,preds,strict=True):
        t = cuts_by_video[row['video_id']]
        pred = series_[t]
        ref,why = explain(d,t,pred,strict)
        box = pred['box'] if pred else None
        gt = row['gt_box']
        r = dict(row,pred=pred,pred_box=box)
        sample.append(r)
        audit = detail(r,ref,why,d['prompts'],boxes[r['image']],t)
        dist = estimasi_jarak(box,r['W'],r['H']) if box else {}
        details.append(dict(ambang=t/1000,**audit,pencahayaan=r['pencahayaan'],kepadatan=r['kepadatan'],
                            kecerahan=r['kecerahan'],box_gt=json.dumps(gt) if gt else '',
                            pusat_tepat=bool(box and is_center_hit(box,gt)) if gt else None,
                            jarak_area=dist.get('jarak_area'),jarak_ymax=dist.get('jarak_ymax')))
    return details, sample


def folds(rows, preds, info, videos, output):
    held = {'utama':{},'far_maks_5':{}}
    for video in videos:
        train = [i for i,r in enumerate(rows) if r['video_id']!=video]
        valid = [i for i,r in enumerate(rows) if r['video_id']==video]
        assert len(train)==45 and len(valid)==15 and sum(rows[i]['tipe']=='negatif' for i in valid)==5
        curve = grid(rows,preds,train)
        for rule,(t,ok) in cuts(curve,30,15).items():
            held[rule][video] = t
            outcomes = [outcome(dict(rows[i],pred=preds[i][t]),t) for i in valid]
            h,f = outcomes.count('tepat'),outcomes.count('alarm palsu')
            output.append(dict(info,aturan=rule,video_disisihkan=video,ambang=t/1000,tepat=h,alarm=f,
                               acc1=h/10,far=f/5,tercapai=ok))
    return held


def evaluate(rows, data, images, boxes, prior, info, results):
    model,stage,policy = info['model'],info['varian'],info['kebijakan']
    strict = policy=='ketat'
    videos = sorted({r['video_id'] for r in rows})
    assert len(videos)==4 and len(rows)==60 and sum(r['tipe']=='negatif' for r in rows)==20
    preds = []
    for r,d in zip(rows,data,strict=True):
        pred = series(images[r['image']],d,START[model],strict)
        for mode in ('tetap','utama','far_maks_5'):
            old = prior.pop((model,stage,policy,r['query_id'],mode))
            check_prior(old,r,pred)
        preds.append(pred)
    curve = grid(rows,preds,range(len(rows)))
    results['sweep'].extend(dict(info,ambang=t/1000,tepat=h,alarm=f,acc1=h/40,far=f/20)
                            for t,(h,f) in curve.items())
    held = folds(rows,preds,info,videos,results['silang_video'])
    for rule,(t,ok) in cuts(curve,40,20).items():
        for mode,points in [('kalibrasi',dict.fromkeys(videos,t)),('silang_video',held[rule])]:
            full = mode=='kalibrasi'
            label = dict(info,aturan=rule,mode=mode,ambang=t/1000 if full else None)
            details,sample = predictions(rows,data,images,preds,points,boxes,strict)
            summary = summarize(details)
            if full:
                assert (summary['tepat'],summary['alarm'])==curve[t]
            ties = runs(k for k,v in curve.items() if v==curve[t]) if full else []
            results['pilihan'].append(dict(label,**summary,tercapai=ok if full else None,
                                           rentang_seri=json.dumps(ties)))
            results['per_kueri'].extend(dict(label,**d) for d in details)
            results['metrik'].extend(grouped(sample,label))
    print(model, stage, policy, cuts(curve,40,20), flush=True)


def run(output):
    files = ("sweep", "pilihan", "silang_video", "per_kueri", "metrik")
    for name in files:
        path = output / (name + ".csv")
        if path.exists():
            raise FileExistsError(path)

    if not __debug__:
        raise RuntimeError('Pemeriksaan integritas harus aktif')
    prior = {(d['model'],d['varian'],d['kebijakan'],d['query_id'],d['titik']):d
             for d in read_csv(PRIOR/'per_kueri.csv')
             if d['split']=='validation' and d['kebijakan'] in ('fallback','ketat')}
    assert len(prior)==2880
    boxes, images = annotations(), {}
    results = {name:[] for name in files}
    for m in START:
        rows, variants = load_candidates(m)
        for r in rows:
            if r['split']!='validation':
                raise ValueError('Hanya validasi')
            if r['image'] not in images:
                with Image.open(ROOT/'validation/images'/r['image']) as im:
                    rgb = images[r['image']] = im.convert('RGB')
                    assert (hitung_kecerahan(rgb)<40)==(r['kecerahan']<40)
        assert len(images)==20
        for stage,data in variants.items():
            for policy in ('fallback','ketat'):
                info = dict(model=m,split='validation',varian=stage,kebijakan=policy)
                evaluate(rows,data,images,boxes,prior,info,results)
    assert not prior
    assert [len(results[k]) for k in ('sweep','pilihan','silang_video','per_kueri')]==[13216,64,128,3840]
    output.mkdir(parents=True, exist_ok=True)
    for key,records in results.items():
        with (output/(key+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
        print(key,len(records))



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
