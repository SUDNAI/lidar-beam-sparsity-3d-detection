"""Full 3,769-frame 3-seed SECONDNet evaluation (seeds 666, 667, 668 x {S0, S1, S2}) + 2D fusion & baselines."""
from common import *
from scipy.optimize import minimize_scalar
from scipy.special import expit
import metric_reference_snapshot as pe


def with_scores(contexts, scores):
    result = []
    for ctx, s in zip(contexts, scores):
        q = dict(ctx)
        q['dd'] = ctx['dd'].copy()
        q['dd'][:, -1] = s
        result.append(q)
    return result


def filter_predictions_and_overlaps(ps, overlaps, masks):
    ps_out, ov_out = [], []
    slice_keys = ['name', 'truncated', 'occluded', 'alpha', 'bbox', 'dimensions', 'location', 'rotation_y', 'score', 'boxes_lidar']
    for p, ov, m in zip(ps, overlaps, masks):
        q = {'frame_id': p['frame_id']}
        n = len(p['score'])
        for k, v in p.items():
            if k == 'frame_id':
                continue
            q[k] = v[m] if (k in slice_keys or (isinstance(v, np.ndarray) and len(v) == n)) else v
        ps_out.append(q)
        ov_out.append(ov[m])
    return ps_out, ov_out


def assign_labels_for_context(ctx, c):
    ov, dd = ctx['ov'], ctx['dd']
    _, ig, idt, _ = ctx['classes'][c]
    det_size, gt_size = dd.shape[0], ctx['gd'].shape[0]
    labels = np.full(det_size, -1, dtype=np.int8)
    if det_size == 0:
        return labels
    assigned = np.zeros(det_size, dtype=bool)
    min_ov = IOU[c]
    for i in range(gt_size):
        if ig[i] == -1:
            continue
        best_j, best_ov, assigned_ig = -1, -1.0, False
        for j in range(det_size):
            if idt[j] == -1 or assigned[j]:
                continue
            o = float(ov[j, i])
            if o <= min_ov:
                continue
            if idt[j] == 0 and (o > best_ov or assigned_ig):
                best_ov, best_j, assigned_ig = o, j, False
            elif idt[j] == 1 and best_j == -1:
                best_j, assigned_ig = j, True
        if best_j != -1:
            assigned[best_j] = True
            if ig[i] == 0 and idt[best_j] == 0:
                labels[best_j] = 1
    for j in range(det_size):
        if (not assigned[j]) and idt[j] == 0:
            labels[j] = 0
    return labels


def ece_and_brier(probs, labels, bins=10):
    mask = labels >= 0
    if not np.any(mask):
        return '', ''
    p = np.clip(probs[mask], 0.0, 1.0)
    y = labels[mask].astype(np.float64)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(p)
    for b in range(bins):
        sel = (p >= edges[b]) & (p <= edges[b + 1]) if b == bins - 1 else (p >= edges[b]) & (p < edges[b + 1])
        cnt = int(np.sum(sel))
        if cnt:
            ece += (cnt / n) * abs(float(np.mean(y[sel])) - float(np.mean(p[sel])))
    return float(ece), brier


def get_or_compute_overlaps(seed, arm, cond, ps, infos):
    dest = overlap_path(seed, arm, cond)
    pred_sha = sha(prediction_path(seed, arm, cond))
    info_sha = sha(DATA / 'kitti_infos_val.pkl')
    if dest.exists():
        cache = load(dest)
        if cache.get('prediction_sha256') == pred_sha and cache.get('validation_info_sha256') == info_sha:
            return cache['overlaps']
    assert seed != 666, f'Read-only seed 666 overlap missing/mismatch: {dest}'
    overlaps = [o.copy() for o in pe.keval.calculate_iou_partly(ps, [i['annos'] for i in infos], 2, 100)[0]]
    dump(dest, dict(seed=seed, arm=arm, condition=cond, prediction_sha256=pred_sha,
                    validation_info_sha256=info_sha, overlaps=overlaps))
    return overlaps


def fit_temp_oof(seed, arm, infos, folds):
    ps_clean = load(prediction_path(seed, arm, 'full_clean3769'))
    ov_clean = get_or_compute_overlaps(seed, arm, 'full_clean3769', ps_clean, infos)
    ctx_clean = pe.get_contexts(ps_clean, infos, ov_clean)
    per_cls = {c: [] for c in range(3)}
    for ix, ctx in enumerate(ctx_clean):
        sc = np.clip(ctx['dd'][:, -1], 1e-6, 1.0 - 1e-6)
        logits = np.log(sc / (1.0 - sc))
        ff = folds[ix]
        for c in range(3):
            lbl = assign_labels_for_context(ctx, c)
            keep = lbl >= 0
            if np.any(keep):
                per_cls[c].append((ff, logits[keep], lbl[keep].astype(np.float64)))
    temps, rows = {}, []
    for c, cls in enumerate(CLASSES):
        entries = per_cls[c]
        for fold in range(3):
            tr_z = [z for ff, z, _ in entries if ff != fold]
            tr_y = [y for ff, _, y in entries if ff != fold]
            if not tr_z:
                T, n_s, n_p = 1.0, 0, 0
            else:
                z_all, y_all = np.concatenate(tr_z), np.concatenate(tr_y)
                n_s, n_p = int(len(y_all)), int(np.sum(y_all))
                if n_s < 10 or n_p == 0 or n_p == n_s:
                    T = 1.0
                else:
                    def nll(log_t):
                        t = np.exp(log_t)
                        p = np.clip(expit(z_all / t), 1e-7, 1.0 - 1e-7)
                        return float(-np.mean(y_all * np.log(p) + (1.0 - y_all) * np.log(1.0 - p)))
                    res = minimize_scalar(nll, bounds=(-2.5, 2.5), method='bounded')
                    T = float(np.exp(res.x))
            temps[(fold, c)] = T
            rows.append(dict(seed=seed, arm=arm, class_name=cls, heldout_fold=fold,
                             train_candidates=n_s, train_tp=n_p, temperature=T))
    return temps, rows


def apply_temp_oof(ps, folds, temps):
    out = []
    for p, fold in zip(ps, folds):
        s = p['score'].astype(np.float64)
        sc = np.clip(s, 1e-6, 1.0 - 1e-6)
        z = np.log(sc / (1.0 - sc))
        res = np.empty(len(s), dtype=np.float64)
        names = p['name']
        for c, cls in enumerate(CLASSES):
            use = (names == cls)
            if np.any(use):
                res[use] = expit(z[use] / temps[(fold, c)])
        out.append(res)
    return out


def compute_method_metrics(ctx, ps_used, labels_per_cls, probs_list, target_tp_by_cls):
    res = {}
    for c, cls in enumerate(CLASSES):
        ap = pe.ap_r40(ctx, c)
        cnt03, valid = pe.point(ctx, c, 0.3)
        tp03, fp03, fn03 = map(int, cnt03)
        curve = pe.exact_curve(ctx, c)
        max_tp = int(curve[1][:, 0].max()) if len(curve[1]) else 0
        max_rec = max_tp / valid if valid else 0.0
        probs_cls = np.concatenate([pr[p['name'] == cls] for pr, p in zip(probs_list, ps_used)]) if probs_list else np.empty(0)
        lbls_cls = np.concatenate([lb[c][p['name'] == cls] for lb, p in zip(labels_per_cls, ps_used)]) if labels_per_cls else np.empty(0)
        ece, brier = ece_and_brier(probs_cls, lbls_cls)
        t_tp = target_tp_by_cls[c]
        chosen = pe.choose(curve, t_tp)
        res[c] = dict(
            ap_r40=float(ap), max_tp=max_tp, max_recall=float(max_rec), valid_gt=int(valid),
            TP_at03=tp03, FP_at03=fp03, FN_at03=fn03,
            Recall_at03=(tp03 / (tp03 + fn03)) if (tp03 + fn03) else '',
            Precision_at03=(tp03 / (tp03 + fp03)) if (tp03 + fp03) else '',
            strict_recall_at03=(tp03 / valid) if valid else 0.0,
            ece_10bin=ece, brier=brier,
            target_tp=int(t_tp), target_recall=float(t_tp / valid) if valid else 0.0,
            available=bool(chosen is not None),
            fp_at_r=int(chosen[1][1]) if chosen is not None else '',
            threshold=float(chosen[0]) if chosen is not None else '',
            strict_recall_at_r=float(chosen[1][0] / valid) if (chosen is not None and valid) else '',
        )
    return res


def mean_sd(vals):
    a = np.asarray(vals, dtype=np.float64)
    return float(np.mean(a)), float(np.std(a, ddof=1))


def run():
    freeze()
    assert json.loads((OUT / 'inference_3d_complete.json').read_text(encoding='utf-8'))['complete']
    src = sources(['common.py', 'metric_reference_snapshot.py', 'evaluate_3seed_full3769.py'])
    marker = OUT / 'evaluation_complete.json'
    if marker.exists():
        rec = json.loads(marker.read_text(encoding='utf-8'))
        if rec.get('complete') and rec.get('sources') == src:
            print('SECOND 3-SEED EVALUATION ALREADY COMPLETE', flush=True)
            return

    t0 = time.monotonic()
    ids = val_ids()
    infos = load(DATA / 'kitti_infos_val.pkl')
    assert [i['point_cloud']['lidar_idx'] for i in infos] == ids
    gts = [i['annos'] for i in infos]
    shapes = [i['image']['image_shape'] for i in infos]

    split_rows = json.loads((POST / 'split.json').read_text(encoding='utf-8'))
    assert len(split_rows) == 3769
    split_by_id = {r['frame_id']: r for r in split_rows}
    folds = [int(split_by_id[f]['fold']) for f in ids]
    drives_by_fold = {k: {r['drive'] for r in split_rows if int(r['fold']) == k} for k in range(3)}
    for a in range(3):
        for b in range(a + 1, 3):
            assert not drives_by_fold[a].intersection(drives_by_fold[b])

    print('Loading Step 5 mapped 2D detections (4 variants x 3769 frames)...', flush=True)
    mapped_by_var = {}
    for var in CAM_VARIANTS:
        cmap = load(STEP5 / 'camera' / f'{var}_3769.pkl')
        mapped_by_var[var] = [mapped_detections(cmap[f]) for f in ids]
        del cmap

    step5_s666 = {
        (r['arm'], r['condition'], r['method'], r['class_name']): float(r['ap_r40'])
        for r in read_csv(STEP5 / 'summary_second_seed666_3769.csv')
    }

    temp_fit_rows, per_seed_rows, fp_rows, cam_var_rows = [], [], [], []
    replay_rows, official_checks = [], []
    plain_target_tp = {}

    official_targets = {
        (667, 'S0_plain', 'lidar16'),
        (667, 'S2_A2_nofilter', 'full_clean3769'),
        (667, 'S2_A2_nofilter', 'lidar16'),
        (668, 'S0_plain', 'lidar16'),
        (668, 'S2_A2_nofilter', 'full_clean3769'),
        (668, 'S2_A2_nofilter', 'lidar16'),
    }

    total_models = len(SEEDS) * len(ARMS)
    m_idx = 0
    for seed in SEEDS:
        for arm in ARMS:
            m_idx += 1
            temps, f_rows = fit_temp_oof(seed, arm, infos, folds)
            temp_fit_rows.extend(f_rows)
            for cond in CONDITIONS:
                tc = time.monotonic()
                ps = load(prediction_path(seed, arm, cond))
                overlaps = get_or_compute_overlaps(seed, arm, cond, ps, infos)
                raw_ctx = pe.get_contexts(ps, infos, overlaps)

                if arm == 'S0_plain':
                    t_tps = {}
                    for c in range(3):
                        cnt, _ = pe.point(raw_ctx, c, 0.3)
                        t_tps[c] = int(cnt[0])
                    plain_target_tp[(seed, cond)] = t_tps
                target_tp = plain_target_tp[(seed, cond)]

                proj_cache = [corners_and_projection(p['boxes_lidar'], f, sh) for p, f, sh in zip(ps, ids, shapes)]
                raw_scores = [p['score'].astype(np.float64) for p in ps]
                raw_labels = [[assign_labels_for_context(ctx, c) for c in range(3)] for ctx in raw_ctx]
                ts_scores = apply_temp_oof(ps, folds, temps)

                for var in CAM_VARIANTS:
                    m_list = mapped_by_var[var]
                    assocs = [associate_from_projected(p['name'], pb, val, mp)
                              for p, (pb, val, _), mp in zip(ps, proj_cache, m_list)]
                    ious = [a[0] for a in assocs]
                    factors = [a[3] for a in assocs]
                    soft_scores = [rs * fac for rs, fac in zip(raw_scores, factors)]
                    keep_masks = [iou > 0.0 for iou in ious]

                    ps_veto, ov_veto = filter_predictions_and_overlaps(ps, overlaps, keep_masks)
                    veto_ctx = pe.get_contexts(ps_veto, infos, ov_veto)
                    veto_scores = [p['score'].astype(np.float64) for p in ps_veto]
                    veto_labels = [[assign_labels_for_context(ctx, c) for c in range(3)] for ctx in veto_ctx]
                    soft_ctx = with_scores(raw_ctx, soft_scores)

                    if var == PRIMARY_CAM:
                        ts_ctx = with_scores(raw_ctx, ts_scores)
                        specs = [
                            ('Raw', raw_ctx, ps, raw_labels, raw_scores),
                            ('TempScale_OOF', ts_ctx, ps, raw_labels, ts_scores),
                            ('HardVeto_2D', veto_ctx, ps_veto, veto_labels, veto_scores),
                            ('SoftFusion_2D', soft_ctx, ps, raw_labels, soft_scores),
                        ]
                        for m_name, m_ctx, m_ps, m_lbls, m_probs in specs:
                            m_res = compute_method_metrics(m_ctx, m_ps, m_lbls, m_probs, target_tp)
                            for c, cls in enumerate(CLASSES):
                                row = dict(seed=seed, arm=arm, condition=cond, cam_variant=var, method=m_name, class_name=cls, **m_res[c])
                                per_seed_rows.append(row)
                                fp_rows.append({k: row[k] for k in [
                                    'seed', 'arm', 'condition', 'method', 'class_name', 'target_tp',
                                    'target_recall', 'max_tp', 'max_recall', 'valid_gt', 'available',
                                    'fp_at_r', 'threshold', 'strict_recall_at_r'
                                ]})
                                if seed == 666:
                                    diff = abs(row['ap_r40'] - step5_s666[(arm, cond, m_name, cls)])
                                    assert diff < 1e-6, (arm, cond, m_name, cls, diff)
                                    replay_rows.append(dict(arm=arm, condition=cond, method=m_name, class_name=cls,
                                                            ap_new=row['ap_r40'], ap_step5=step5_s666[(arm, cond, m_name, cls)], abs_diff=diff))
                            if (seed, arm, cond) in official_targets and m_name in ('Raw', 'HardVeto_2D', 'SoftFusion_2D'):
                                ps_off = ps_veto if m_name == 'HardVeto_2D' else (
                                    [dict(p, score=sc.astype(np.float32)) for p, sc in zip(ps, soft_scores)] if m_name == 'SoftFusion_2D' else ps
                                )
                                off = pe.keval.eval_class(gts, ps_off, [0, 1, 2], [1], 2, np.asarray([[[0.7, 0.5, 0.5]] * 3]), False)
                                ref_ap = pe.keval.get_mAP_R40(off['precision'])[:, 0, 0]
                                our_ap = np.array([m_res[c]['ap_r40'] for c in range(3)])
                                diff = float(np.max(np.abs(ref_ap - our_ap)))
                                assert diff < 1e-9, (seed, arm, cond, m_name, diff)
                                official_checks.append(dict(seed=seed, arm=arm, condition=cond, method=m_name, max_abs_diff=diff, passed=True))

                    for mode_name, v_ctx, v_ps, v_lbls, v_probs in [
                        ('SoftFusion_2D', soft_ctx, ps, raw_labels, soft_scores),
                        ('HardVeto_2D', veto_ctx, ps_veto, veto_labels, veto_scores),
                    ]:
                        v_res = compute_method_metrics(v_ctx, v_ps, v_lbls, v_probs, target_tp)
                        for c, cls in enumerate(CLASSES):
                            cam_var_rows.append(dict(
                                seed=seed, arm=arm, condition=cond, cam_variant=var, method=mode_name, class_name=cls, **v_res[c]
                            ))

                print(f'EVAL [{m_idx}/{total_models}] seed{seed}_{arm} {cond} ({time.monotonic() - tc:.1f}s)', flush=True)
                atomic_json(
                    OUT / 'progress.json',
                    dict(stage='evaluate', run_label=f'seed{seed}_{arm}', condition=cond,
                         model_index=m_idx, total_models=total_models,
                         elapsed_s=time.monotonic() - t0, pid=os.getpid(), updated_unix=time.time()),
                )

    write_csv(OUT / 'evaluation/temp_scale_fits.csv', temp_fit_rows)
    write_csv(OUT / 'evaluation/second_per_seed_metrics_3769.csv', per_seed_rows)
    write_csv(OUT / 'evaluation/second_fp_at_recall_3769.csv', fp_rows)
    write_csv(OUT / 'evaluation/second_camera_variants_3769.csv', cam_var_rows)
    write_csv(OUT / 'audit/seed666_replay_checks.csv', replay_rows)
    atomic_json(OUT / 'audit/official_ap_checks.json', dict(passed=True, count=len(official_checks), checks=official_checks))

    build_3seed_summaries(per_seed_rows, cam_var_rows)
    atomic_json(marker, dict(complete=True, sources=src, per_seed_rows=len(per_seed_rows),
                             cam_var_rows=len(cam_var_rows), official_checks=len(official_checks),
                             seed666_replay_checks=len(replay_rows), elapsed_s=time.monotonic() - t0))
    print('ALL SECOND 3-SEED EVALUATION COMPLETE', flush=True)


def build_3seed_summaries(per_seed_rows, cam_var_rows):
    by_key = {(int(r['seed']), r['arm'], r['condition'], r['method'], r['class_name']): r for r in per_seed_rows}
    sec_summary = []
    for arm in ARMS:
        for cond in CONDITIONS:
            for meth in METHODS:
                for cls in CLASSES:
                    sub = [by_key[(s, arm, cond, meth, cls)] for s in SEEDS]
                    ap_m, ap_sd = mean_sd([r['ap_r40'] for r in sub])
                    mr_m, mr_sd = mean_sd([r['max_recall'] * 100.0 for r in sub])
                    tp03_m, _ = mean_sd([r['TP_at03'] for r in sub])
                    fp03_m, fp03_sd = mean_sd([r['FP_at03'] for r in sub])
                    ece_vals = [r['ece_10bin'] for r in sub if r['ece_10bin'] != '']
                    ece_m, ece_sd = mean_sd(ece_vals) if len(ece_vals) == 3 else ('', '')
                    fp_avail_n = sum(1 for r in sub if r['available'])
                    fpr_m, fpr_sd = mean_sd([r['fp_at_r'] for r in sub]) if fp_avail_n == 3 else ('', '')
                    sec_summary.append(dict(
                        arch='second', arm=arm, condition=cond, method=meth, class_name=cls,
                        ap_mean=ap_m, ap_sd=ap_sd,
                        max_recall_pct_mean=mr_m, max_recall_pct_sd=mr_sd,
                        tp03_mean=tp03_m, fp03_mean=fp03_m, fp03_sd=fp03_sd,
                        ece_mean=ece_m, ece_sd=ece_sd,
                        fp_at_r_avail_seeds=fp_avail_n, fp_at_r_mean=fpr_m, fp_at_r_sd=fpr_sd,
                    ))
    write_csv(OUT / 'summary_second_3seed_3769.csv', sec_summary)

    # Paired deltas across 3 seeds
    pairs = [
        ('S2_SoftFusion_vs_S0_Raw', 'S2_A2_nofilter', 'SoftFusion_2D', 'S0_plain', 'Raw'),
        ('S2_SoftFusion_vs_S2_Raw', 'S2_A2_nofilter', 'SoftFusion_2D', 'S2_A2_nofilter', 'Raw'),
        ('S2_SoftFusion_vs_S2_HardVeto', 'S2_A2_nofilter', 'SoftFusion_2D', 'S2_A2_nofilter', 'HardVeto_2D'),
        ('S2_SoftFusion_vs_S2_TempScale', 'S2_A2_nofilter', 'SoftFusion_2D', 'S2_A2_nofilter', 'TempScale_OOF'),
        ('S2_Raw_vs_S1_Raw', 'S2_A2_nofilter', 'Raw', 'S1_uniform_dropout', 'Raw'),
        ('S2_Raw_vs_S0_Raw', 'S2_A2_nofilter', 'Raw', 'S0_plain', 'Raw'),
        ('S0_SoftFusion_vs_S0_Raw', 'S0_plain', 'SoftFusion_2D', 'S0_plain', 'Raw'),
        ('S1_SoftFusion_vs_S1_Raw', 'S1_uniform_dropout', 'SoftFusion_2D', 'S1_uniform_dropout', 'Raw'),
    ]
    delta_rows = []
    for pname, arm_a, meth_a, arm_b, meth_b in pairs:
        for cond in CONDITIONS:
            for cls in CLASSES:
                da = [by_key[(s, arm_a, cond, meth_a, cls)] for s in SEEDS]
                db = [by_key[(s, arm_b, cond, meth_b, cls)] for s in SEEDS]
                ap_d = [a['ap_r40'] - b['ap_r40'] for a, b in zip(da, db)]
                mr_d = [(a['max_recall'] - b['max_recall']) * 100.0 for a, b in zip(da, db)]
                fp03_d = [a['FP_at03'] - b['FP_at03'] for a, b in zip(da, db)]
                ap_m, ap_sd = mean_sd(ap_d)
                mr_m, _ = mean_sd(mr_d)
                fp03_m, _ = mean_sd(fp03_d)
                if all(a['available'] and b['available'] for a, b in zip(da, db)):
                    fpr_d = [a['fp_at_r'] - b['fp_at_r'] for a, b in zip(da, db)]
                    fpr_m, fpr_sd = mean_sd(fpr_d)
                    fpr_pos = sum(1 for x in fpr_d if x < 0)
                else:
                    fpr_m, fpr_sd, fpr_pos = '', '', ''
                delta_rows.append(dict(
                    arch='second_3seed', comparison=pname, condition=cond, class_name=cls,
                    ap_delta_mean=ap_m, ap_delta_sd=ap_sd, ap_pos_seeds=sum(1 for x in ap_d if x > 0),
                    max_recall_delta_pp=mr_m, fp03_delta_mean=fp03_m,
                    fp_at_r_delta_mean=fpr_m, fp_at_r_delta_sd=fpr_sd, fp_at_r_improved_seeds=fpr_pos,
                ))
    write_csv(OUT / 'paired_deltas_second_3seed_3769.csv', delta_rows)

    # Pareto summary joined with Step 5 latency
    lat = json.loads((STEP5 / 'latency_summary.json').read_text(encoding='utf-8'))
    cam_lat = lat['cam_2d']
    fus_ms = lat['fusion_cpu']['total_mean_ms']
    by_var = {(int(r['seed']), r['arm'], r['condition'], r['cam_variant'], r['method'], r['class_name']): r for r in cam_var_rows}
    pareto_rows = []
    for var in CAM_VARIANTS:
        t2d, t2d_p95 = cam_lat[var]['total_mean_ms'], cam_lat[var]['total_p95_ms']
        for cond in ['full_clean3769', 'lidar16']:
            t_sec = lat['det_3d'][f'second_S2_A2_nofilter__{cond}']['total_mean_ms']
            for mode in ['SoftFusion_2D', 'HardVeto_2D']:
                ap_m = {cls: float(np.mean([by_var[(s, 'S2_A2_nofilter', cond, var, mode, cls)]['ap_r40'] for s in SEEDS])) for cls in CLASSES}
                ap_sd = {cls: float(np.std([by_var[(s, 'S2_A2_nofilter', cond, var, mode, cls)]['ap_r40'] for s in SEEDS], ddof=1)) for cls in CLASSES}
                m3 = [float(np.mean([by_var[(s, 'S2_A2_nofilter', cond, var, mode, cls)]['ap_r40'] for cls in CLASSES])) for s in SEEDS]
                pareto_rows.append(dict(
                    arch='second_S2_3seed', condition=cond, cam_variant=var, method=mode,
                    cam_2d_mean_ms=t2d, cam_2d_p95_ms=t2d_p95, det_3d_mean_ms=t_sec, fusion_cpu_ms=fus_ms,
                    seq_total_ms=t_sec + t2d + fus_ms, parallel_est_ms=max(t_sec, t2d) + fus_ms,
                    car_ap_mean=ap_m['Car'], car_ap_sd=ap_sd['Car'],
                    ped_ap_mean=ap_m['Pedestrian'], ped_ap_sd=ap_sd['Pedestrian'],
                    cyc_ap_mean=ap_m['Cyclist'], cyc_ap_sd=ap_sd['Cyclist'],
                    mean_3cls_ap_mean=float(np.mean(m3)), mean_3cls_ap_sd=float(np.std(m3, ddof=1)),
                ))
    write_csv(OUT / 'camera_pareto_second_3seed_3769.csv', pareto_rows)


if __name__ == '__main__':
    run()