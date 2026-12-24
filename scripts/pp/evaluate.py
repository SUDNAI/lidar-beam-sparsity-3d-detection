"""3-seed symmetric evaluation for PointPillars: seeds {666,667,668} x {plain, uniform_dropout, A2_nofilter}."""
from common import *
import metric_reference_snapshot as pe


def contexts(seed, arm, condition, byid):
    path = prediction_path(seed, arm, condition)
    ps = load(path)
    ids = [p['frame_id'] for p in ps]
    infos = [byid[f] for f in ids]
    h = sha(path)
    dest = overlap_cache_path(seed, arm, condition)
    if arm != 'A2_nofilter' or seed == 666:
        cache = load(dest)
        assert cache['prediction_sha256'] == h and cache['ids'] == ids, (seed, arm, condition)
        overlaps = cache['overlaps']
    else:
        if dest.exists():
            cache = load(dest)
            assert cache['prediction_sha256'] == h and cache['ids'] == ids
            overlaps = cache['overlaps']
        else:
            overlaps = [
                o.copy()
                for o in pe.keval.calculate_iou_partly(
                    ps, [i['annos'] for i in infos], 2, 100 if len(ps) > 100 else 1
                )[0]
            ]
            dump(
                dest,
                dict(
                    ids=ids,
                    prediction_sha256=h,
                    overlaps=overlaps,
                    validation_info_sha256=sha(DATA / 'kitti_infos_val.pkl'),
                ),
            )
    return pe.get_contexts(ps, infos, overlaps), ps, infos


def fixed_metrics(counts, valid, masks=1):
    tp, fp, fn = map(int, counts)
    return dict(
        TP_at03=tp / masks,
        FP_at03=fp / masks,
        FN_at03=fn / masks,
        Recall_at03=tp / (tp + fn) if tp + fn else '',
        Precision_at03=tp / (tp + fp) if tp + fp else '',
        strict_recall_at03=tp / valid,
        valid_GT_per_mask=valid / masks,
        ignored_valid_GT_at03=(valid - tp - fn) / masks,
    )


def mean_sd(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def run():
    freeze()
    assert json.loads((OUT / 'inference_complete.json').read_text())['complete']
    infos = load(DATA / 'kitti_infos_val.pkl')
    byid = {i['point_cloud']['lidar_idx']: i for i in infos}
    allcontexts = {}
    apvalues = {}
    condition_rows = []
    checks = []
    for seed in SEEDS:
        for arm in ARMS:
            for condition in CONDITIONS:
                cc, ps, ii = contexts(seed, arm, condition, byid)
                allcontexts[seed, arm, condition] = cc
                for c, cls in enumerate(CLASSES):
                    ap = pe.ap_r40(cc, c)
                    apvalues[seed, arm, condition, cls] = ap
                    counts, valid = pe.point(cc, c, 0.3)
                    condition_rows.append(
                        dict(
                            seed=seed,
                            arm=arm,
                            condition=condition,
                            frames=len(cc),
                            class_name=cls,
                            ap_r40=ap,
                            **fixed_metrics(counts, valid),
                        )
                    )
                    for j in [0, len(cc) // 2, len(cc) - 1]:
                        x = cc[j]
                        _, ig, idt, dc = x['classes'][c]
                        a, _ = pe.point([x], c, 0.3)
                        b = pe.keval.compute_statistics_jit(
                            x['ov'], x['gd'], x['dd'], ig, idt, dc, 2, IOU[c], 0.3, True, False
                        )
                        assert np.array_equal(a, b[:3])
                if arm == 'A2_nofilter' and seed in NEW_SEEDS:
                    official = pe.keval.eval_class(
                        [i['annos'] for i in ii],
                        ps,
                        [0, 1, 2],
                        [1],
                        2,
                        np.asarray([[[0.7, 0.5, 0.5]] * 3]),
                        False,
                    )
                    ref = pe.keval.get_mAP_R40(official['precision'])[:, 0, 0]
                    ours = np.array([apvalues[seed, arm, condition, c] for c in CLASSES])
                    diff = float(np.max(abs(ref - ours)))
                    assert diff < 1e-9, (seed, arm, condition, diff)
                    checks.append(
                        dict(
                            seed=seed,
                            arm=arm,
                            condition=condition,
                            official_AP_max_abs_diff=diff,
                            fixed03_sample_counts_exact=True,
                        )
                    )
                print('METRIC AP', seed, arm, condition, flush=True)

    per_seed_rows = []
    for seed in SEEDS:
        for group, names in GROUPS.items():
            reference = sum((allcontexts[seed, 'plain', n] for n in names), [])
            masks = len(names)
            for c, cls in enumerate(CLASSES):
                ref, valid = pe.point(reference, c, 0.3)
                target = int(ref[0])
                for arm in ARMS:
                    cc = sum((allcontexts[seed, arm, n] for n in names), [])
                    curve = pe.exact_curve(cc, c)
                    cuts, counts, _ = curve
                    chosen = pe.choose(curve, target)
                    max_tp = int(counts[:, 0].max())
                    fixed, _ = pe.point(cc, c, 0.3)
                    per_mask_max = []
                    per_mask_recall = []
                    per_mask_precision = []
                    for n in names:
                        cm = allcontexts[seed, arm, n]
                        fm, vg = pe.point(cm, c, 0.3)
                        per_mask_recall.append(fm[0] / (fm[0] + fm[2]) if fm[0] + fm[2] else np.nan)
                        per_mask_precision.append(fm[0] / (fm[0] + fm[1]) if fm[0] + fm[1] else np.nan)
                        if masks == 1:
                            per_mask_max.append(max_tp / vg)
                        else:
                            per_mask_max.append(float(pe.exact_curve(cm, c)[1][:, 0].max() / vg))
                    per_seed_rows.append(
                        dict(
                            seed=seed,
                            arm=arm,
                            scope=group,
                            class_name=cls,
                            frames_per_mask=len(cc) // masks,
                            masks=masks,
                            ap_r40=float(np.mean([apvalues[seed, arm, n, cls] for n in names])),
                            reference_tp_total=target,
                            reference_recall=target / valid,
                            fp_available=chosen is not None,
                            FP_at_R=chosen[1][1] / masks if chosen else '',
                            FP_at_R_threshold=chosen[0] if chosen else '',
                            achieved_recall_at_R=chosen[1][0] / valid if chosen else '',
                            max_recall=max_tp / valid,
                            max_TP_per_mask=max_tp / masks,
                            mean_per_mask_max_recall=float(np.mean(per_mask_max)),
                            Recall_at03_mean_masks=float(np.mean(per_mask_recall)) if np.isfinite(per_mask_recall).all() else '',
                            Precision_at03_mean_masks=float(np.mean(per_mask_precision)) if np.isfinite(per_mask_precision).all() else '',
                            **fixed_metrics(fixed, valid, masks),
                        )
                    )

    # Replay checks against PP666 (seed=666 A2_nofilter) and POST/PHYS (plain & uniform_dropout)
    pp666_ref = {(r['model'], r['scope'], r['class_name']): r for r in read_csv(PP666 / 'summary_metrics.csv')}
    post_ref = read_csv(POST / 'per_seed_metrics.csv')
    phys_ref = read_csv(PHYS / 'per_seed_metrics.csv')
    replay_records = []
    for r in per_seed_rows:
        if r['arm'] == 'A2_nofilter' and r['seed'] == 666:
            old = pp666_ref['A2_nofilter', r['scope'], r['class_name']]
            for key in ['ap_r40', 'FP_at_R', 'max_recall', 'TP_at03', 'FP_at03', 'FN_at03']:
                assert (r[key] == '' and old[key] == '') or abs(float(r[key]) - float(old[key])) < 1e-9, (r, key)
            replay_records.append(dict(seed=666, arm='A2_nofilter', scope=r['scope'], class_name=r['class_name'], exact=True))
        elif r['arm'] in ('plain', 'uniform_dropout'):
            old_arm = 'plain' if r['arm'] == 'plain' else 'dropout'
            scope = r['scope']
            src = post_ref if scope in ('full_clean3769', 'uniform25_fixed500') else phys_ref
            rr = [
                x for x in src
                if int(x['seed']) == r['seed']
                and x['arm'] == old_arm
                and x['method'] == 'raw'
                and x['class_name'] == r['class_name']
                and (
                    (float(x['keep_rate']) == (1.0 if scope == 'full_clean3769' else 0.25))
                    if src is post_ref
                    else (x['condition'] == scope.removesuffix('_fixed500'))
                )
            ]
            assert len(rr) == 1, (r, rr)
            assert abs(r['ap_r40'] - float(rr[0]['ap_r40'])) < 1e-9, (r, rr[0])
            replay_records.append(dict(seed=r['seed'], arm=r['arm'], scope=scope, class_name=r['class_name'], exact=True))
    atomic_json(OUT / 'audit/reference_replay_checks.json', dict(passed=True, count=len(replay_records), records=replay_records))

    lookup = {(r['seed'], r['arm'], r['scope'], r['class_name']): r for r in per_seed_rows}
    summary_rows = []
    for arm in ARMS:
        for scope in GROUPS:
            for cls in CLASSES:
                sr = [lookup[s, arm, scope, cls] for s in SEEDS]
                ap_m, ap_sd = mean_sd([x['ap_r40'] for x in sr])
                ref_m, ref_sd = mean_sd([x['reference_recall'] for x in sr])
                mr_m, mr_sd = mean_sd([x['max_recall'] for x in sr])
                tp_m, tp_sd = mean_sd([x['TP_at03'] for x in sr])
                fp03_m, fp03_sd = mean_sd([x['FP_at03'] for x in sr])
                fn03_m, fn03_sd = mean_sd([x['FN_at03'] for x in sr])
                rec03_m, rec03_sd = mean_sd([x['Recall_at03'] for x in sr])
                prec03_m, prec03_sd = mean_sd([x['Precision_at03'] for x in sr])
                avail = sum(1 for x in sr if x['fp_available'])
                if avail == len(SEEDS):
                    fpr_m, fpr_sd = mean_sd([x['FP_at_R'] for x in sr])
                else:
                    fpr_m, fpr_sd = '', ''
                summary_rows.append(
                    dict(
                        arm=arm,
                        scope=scope,
                        class_name=cls,
                        ap_mean=ap_m,
                        ap_sd=ap_sd,
                        reference_recall_mean=ref_m,
                        reference_recall_sd=ref_sd,
                        fp_at_R_available_seeds=avail,
                        fp_at_R_mean=fpr_m,
                        fp_at_R_sd=fpr_sd,
                        max_recall_mean=mr_m,
                        max_recall_sd=mr_sd,
                        TP_at03_mean=tp_m,
                        TP_at03_sd=tp_sd,
                        FP_at03_mean=fp03_m,
                        FP_at03_sd=fp03_sd,
                        FN_at03_mean=fn03_m,
                        FN_at03_sd=fn03_sd,
                        Recall_at03_mean=rec03_m,
                        Recall_at03_sd=rec03_sd,
                        Precision_at03_mean=prec03_m,
                        Precision_at03_sd=prec03_sd,
                    )
                )

    delta_rows = []
    for ref_arm in ['plain', 'uniform_dropout']:
        for scope in GROUPS:
            for cls in CLASSES:
                ds_ap = [lookup[s, 'A2_nofilter', scope, cls]['ap_r40'] - lookup[s, ref_arm, scope, cls]['ap_r40'] for s in SEEDS]
                ds_mr = [100.0 * (lookup[s, 'A2_nofilter', scope, cls]['max_recall'] - lookup[s, ref_arm, scope, cls]['max_recall']) for s in SEEDS]
                m_ap, sd_ap = mean_sd(ds_ap)
                m_mr, sd_mr = mean_sd(ds_mr)
                delta_rows.append(
                    dict(
                        arm='A2_nofilter',
                        reference=ref_arm,
                        scope=scope,
                        class_name=cls,
                        d666_pp=ds_ap[0],
                        d667_pp=ds_ap[1],
                        d668_pp=ds_ap[2],
                        mean_delta_pp=m_ap,
                        sd_delta_pp=sd_ap,
                        improved_seeds=sum(1 for d in ds_ap if d > 0),
                        max_recall_delta_mean_pp=m_mr,
                        max_recall_delta_sd_pp=sd_mr,
                    )
                )

    dlookup = {(r['reference'], r['scope'], r['class_name']): r for r in delta_rows}
    gates = []
    for cls in CLASSES:
        dc = dlookup['plain', 'full_clean3769', cls]
        gates.append(dict(
            arm='A2_nofilter',
            criterion='clean_3seed_mean_AP_vs_plain_ge_minus0.5',
            class_name=cls,
            observed_mean_delta=dc['mean_delta_pp'],
            improved_seeds=dc['improved_seeds'],
            threshold=-0.5,
            passed=bool(dc['mean_delta_pp'] >= -0.5),
        ))
        du = dlookup['uniform_dropout', 'uniform25_fixed500', cls]
        gates.append(dict(
            arm='A2_nofilter',
            criterion='uniform25_3seed_mean_AP_vs_uniform_dropout_ge_minus1.0',
            class_name=cls,
            observed_mean_delta=du['mean_delta_pp'],
            improved_seeds=du['improved_seeds'],
            threshold=-1.0,
            passed=bool(du['mean_delta_pp'] >= -1.0),
        ))
    for cls, thresh in [('Car', 2.0), ('Pedestrian', 1.0), ('Cyclist', 3.0)]:
        d16 = dlookup['uniform_dropout', 'lidar16_fixed500', cls]
        gates.append(dict(
            arm='A2_nofilter',
            criterion=f'lidar16_3seed_mean_AP_vs_uniform_dropout_ge_plus{thresh:.1f}_and_2of3_seeds',
            class_name=cls,
            observed_mean_delta=d16['mean_delta_pp'],
            improved_seeds=d16['improved_seeds'],
            threshold=thresh,
            passed=bool(d16['mean_delta_pp'] >= thresh and d16['improved_seeds'] >= 2),
        ))

    write_csv(OUT / 'evaluation/per_condition_metrics.csv', condition_rows)
    write_csv(OUT / 'per_seed_metrics.csv', per_seed_rows)
    write_csv(OUT / 'summary_3seed.csv', summary_rows)
    write_csv(OUT / 'paired_deltas_3seed.csv', delta_rows)
    atomic_json(OUT / 'evaluation/official_checks.json', checks)
    atomic_json(
        OUT / 'gate_decisions.json',
        dict(
            criteria=gates,
            arm_pass={'A2_nofilter_3seed': all(g['passed'] for g in gates)},
            step5_started=False,
            additional_second_seeds_started=False,
        ),
    )
    atomic_json(
        OUT / 'evaluation_complete.json',
        dict(
            complete=True,
            per_seed_rows=len(per_seed_rows),
            summary_rows=len(summary_rows),
            delta_rows=len(delta_rows),
            source=sources(['common.py', 'evaluate.py', 'metric_reference_snapshot.py']),
        ),
    )
    print('EVALUATION COMPLETE', len(per_seed_rows), len(summary_rows), flush=True)


if __name__ == '__main__':
    run()