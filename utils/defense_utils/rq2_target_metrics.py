"""Target-localization metrics. Ground truth is used only by the reporter."""

import math
import statistics


def directed_mad(values, direction):
    values = [float(v) for v in values]
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError('MAD requires finite candidate statistics')
    median = statistics.median(values)
    scale = 1.4826 * statistics.median(abs(v-median) for v in values)
    denominator = max(scale, 1e-12)
    sign = 1 if direction == 'high' else -1
    if direction not in ('high','low'):
        raise ValueError(direction)
    return [max(0.,sign*(v-median)/denominator) for v in values], scale == 0


def ranked_prediction(entries, key, descending, threshold):
    ordered = sorted(entries, key=lambda r:((-1 if descending else 1)*r[key],r['target']))
    best = ordered[0][key]
    tied = [r for r in ordered if math.isclose(r[key],best,rel_tol=1e-10,abs_tol=1e-12)]
    predicted = ordered[0]['target'] if len(tied)==1 else None
    # A tie crossing the top-k boundary is not broken by the class number.
    certain_top3 = []
    for row in ordered:
        possible_rank = sum(1 for r in ordered if
            math.isclose(r[key],row[key],rel_tol=1e-10,abs_tol=1e-12) or
            (r[key] > row[key] if descending else r[key] < row[key]))
        if possible_rank <= min(3,len(ordered)):
            certain_top3.append(row['target'])
    return {'predicted_target':predicted,'top3':certain_top3,'top1_tied':len(tied)>1,
            'detected':predicted is not None and max(r['score'] for r in entries)>threshold,
            'ranking':ordered}


def score_nc(rows, threshold=2.):
    scores, degenerate = directed_mad([r['mask_l1'] for r in rows], 'low')
    entries = [dict(r,score=s) for r,s in zip(rows,scores)]
    result = ranked_prediction(entries,'mask_l1',False,threshold)
    result['degenerate_mad'] = degenerate
    return result


def score_cepa(rows, threshold=2.):
    # CEPA v3: union of high ||mu||, low sigma/||mu||, low mean ||delta||;
    # use the most extreme statistic across predeclared layers, never true labels.
    all_entries = []
    for layer in sorted({r['layer'] for r in rows}):
        group = [r for r in rows if r['layer']==layer]
        scores = {}
        for field,direction in (('mu_norm','high'),('consensus_ratio','low'),('mean_delta_l2','low')):
            scores[field],_ = directed_mad([r[field] for r in group],direction)
        for i,row in enumerate(group):
            components = {k:v[i] for k,v in scores.items()}
            all_entries.append(dict(row,score=max(components.values()),component_scores=components))
    entries = []
    for target in sorted({r['target'] for r in all_entries}):
        group = [r for r in all_entries if r['target']==target]
        best = max(group,key=lambda r:r['score'])
        entries.append(dict(best,layer_details=group))
    return ranked_prediction(entries,'score',True,threshold)


def infer_target_from_state(raw):
    """Read saved labels, without opening triggers/images; evaluation only."""
    state = raw['bd_test']
    original = state['original_index_array']
    indicator = state['poison_indicator']
    storage = state['bd_data_container']['data_dict']
    targets = set()
    for index in original:
        index = int(index)
        if int(indicator[index]) != 1:
            continue
        entry = storage[index] if index in storage else storage[str(index)]
        label = entry['other_info'][0] if isinstance(entry,dict) else entry[1]
        targets.add(int(label))
    if len(targets)!=1:
        raise ValueError('RQ2 requires one all-to-one target; saved poisoned labels: '+str(sorted(targets)))
    target = next(iter(targets))
    if not 0<=target<int(raw['num_classes']):
        raise ValueError('Invalid saved attack target')
    return target


def evaluation_row(record, method, prediction, true_target):
    predicted = prediction['predicted_target']
    return {'dataset':record['dataset'],'result_file':record['result_file'],'method':method,
        'true_target':true_target,'predicted_target':predicted,
        'top1_correct':predicted==true_target,'top3_correct':true_target in (prediction.get('top3') or []),
        'detected':prediction.get('detected'),
        'detected_and_localized':bool(prediction.get('detected')) and predicted==true_target,
        'seconds':prediction.get('seconds'),'optimizer_seconds':prediction.get('candidate_optimizer_seconds'),
        'trusted_count':prediction.get('trusted_count'),
        'used_clean_count':prediction.get('used_clean_count')}
