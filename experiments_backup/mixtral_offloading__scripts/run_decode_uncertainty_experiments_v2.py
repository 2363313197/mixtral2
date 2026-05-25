#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
from collections import OrderedDict
import torch

from src.expert_predictor import build_expert_predictor


def sdiv(a,b): return float(a)/float(b) if b else 0.0
def q(vals,p):
    if not vals: return 0.0
    a=sorted(vals); i=max(0,min(len(a)-1, math.ceil(p*len(a))-1)); return float(a[i])

def write_csv(path, rows):
    fields=[]
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); [w.writerow(r) for r in rows]

class LRU:
    def __init__(self,cap): self.cap=cap; self.od=OrderedDict()
    def has(self,k): return k in self.od
    def touch(self,k):
        if k in self.od: self.od.move_to_end(k)
    def ins(self,k,protect=set(),forbid=set()):
        if k in self.od: self.od.move_to_end(k); return None
        if len(self.od)<self.cap: self.od[k]=None; return None
        ev=None
        for c in list(self.od.keys()):
            if c in forbid: continue
            if c not in protect: ev=c; break
        if ev is None:
            for c in list(self.od.keys()):
                if c in forbid: continue
                ev=c; break
        if ev is None: return None
        del self.od[ev]; self.od[k]=None; return ev

def build_complete_detail(args):
    d=torch.load(args.dataset_path,map_location='cpu')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pred=build_expert_predictor(hidden_dim=4096,num_experts=8,checkpoint_path=args.ckpt_path,device=device)
    pred.eval()

    hs=d['hidden_states'].to(torch.float32)
    sl=d['source_layers'].to(torch.long)
    cp=d['current_router_probs'].to(torch.float32)
    ppr=d['prev_same_layer_router_probs'].to(torch.float32)
    pt2=d['prev_same_layer_top2_multihot'].to(torch.float32)
    rw4=d['recent_same_layer_expert_usage_w4'].to(torch.float32)
    rw8=d['recent_same_layer_expert_usage_w8'].to(torch.float32)
    pprw4=d['prev_same_layer_router_probs_w4'].to(torch.float32)
    pt2w4=d['prev_same_layer_top2_multihot_w4'].to(torch.float32)
    ds_idx=d['decode_step_indices'].to(torch.long)
    tk_idx=d['token_indices'].to(torch.long)
    fr1=d['future_router_probs_next1'].to(torch.float32)
    fr2=d['future_router_probs_next2'].to(torch.float32)

    rows=[]
    bs=args.batch_size
    for i in range(0,hs.size(0),bs):
        j=min(i+bs,hs.size(0))
        with torch.inference_mode():
            out=pred.predict_top2(
                hidden_states=hs[i:j].to(device), source_layers=sl[i:j].to(device), current_router_probs=cp[i:j].to(device),
                prev_same_layer_router_probs=ppr[i:j].to(device), prev_same_layer_top2_multihot=pt2[i:j].to(device),
                recent_same_layer_expert_usage_w4=rw4[i:j].to(device), recent_same_layer_expert_usage_w8=rw8[i:j].to(device),
                prev_same_layer_router_probs_w4=pprw4[i:j].to(device), prev_same_layer_top2_multihot_w4=pt2w4[i:j].to(device),
            )
        p3n1=out['pred_top3_next1'].cpu(); p3s1=out['pred_top3_prob_next1'].cpu()
        p3n2=out['pred_top3_next2'].cpu(); p3s2=out['pred_top3_prob_next2'].cpu()
        r1=fr1[i:j]; r2=fr2[i:j]
        rt3v1,rt3i1=torch.topk(r1,k=3,dim=-1)
        rt3v2,rt3i2=torch.topk(r2,k=3,dim=-1)

        for k in range(j-i):
            for dist,p3i,p3s,ri,rv in [(1,p3n1[k],p3s1[k],rt3i1[k],rt3v1[k]),(2,p3n2[k],p3s2[k],rt3i2[k],rt3v2[k])]:
                pred_top1,pred_top2,pred_top3=[int(x.item()) for x in p3i]
                pred_s1,pred_s2,pred_s3=[float(x.item()) for x in p3s]
                real_top1,real_top2,real_top3=[int(x.item()) for x in ri]
                real_s1,real_s2,real_s3=[float(x.item()) for x in rv]
                any2=int((pred_top1 in {real_top1,real_top2}) or (pred_top2 in {real_top1,real_top2}))
                any3=int(any2 or (pred_top3 in {real_top1,real_top2}))
                top2_miss=int(not any2)
                rescue=int(top2_miss and (pred_top3 in {real_top1,real_top2}))
                rows.append({
                    'request_id':'', 'prompt_id':'',
                    'decode_step':int(ds_idx[i+k].item()), 'decode_step_idx':int(ds_idx[i+k].item()),
                    'token_idx':int(tk_idx[i+k].item()),
                    'layer_id':int(sl[i+k].item()), 'future_layer_id':int(sl[i+k].item()+dist), 'distance':dist,
                    'pred_top1':pred_top1,'pred_top2':pred_top2,'pred_top3':pred_top3,
                    'pred_score_top1':pred_s1,'pred_score_top2':pred_s2,'pred_score_top3':pred_s3,
                    'real_top1':real_top1,'real_top2':real_top2,'real_top3':real_top3,
                    'real_score_top1':real_s1,'real_score_top2':real_s2,'real_score_top3':real_s3,
                    'pred_gap12':pred_s1-pred_s2,'pred_gap23':pred_s2-pred_s3,
                    'real_gap12':real_s1-real_s2,'real_gap23':real_s2-real_s3,
                    'top1_hit':int(pred_top1==real_top1), 'top2_hit':int(pred_top2==real_top2), 'top3_hit':int(pred_top3==real_top3),
                    'any_hit_top2':any2, 'any_hit_top3':any3,
                    'pred_top3_hits_real_top1':int(pred_top3==real_top1),
                    'pred_top3_hits_real_top2':int(pred_top3==real_top2),
                    'pred_top3_hits_real_top3':int(pred_top3==real_top3),
                    'immediate_useful_top3':int(pred_top3 in {real_top1,real_top2}),
                    'boundary_useful_top3':int(pred_top3==real_top3),
                    'top2_miss':top2_miss,
                    'top2_miss_rescue':rescue,
                })
    return rows, device

def run_sim(rows,policy,gap_th,cap,min_top2=0.0):
    c=LRU(cap)
    demand=pref=evict=hits=tot=0
    added=actual=resident=caused=useful=wasted=0
    step_cost={}
    for idx,r in enumerate(rows):
        layer=int(r['future_layer_id'])
        top1,top2,top3=int(r['pred_top1']),int(r['pred_top2']),int(r['pred_top3'])
        real={int(r['real_top1']),int(r['real_top2'])}
        cond=(float(r['pred_gap23'])<gap_th and float(r['pred_score_top2'])>min_top2)
        pre=[top1,top2]
        retention=set()
        if policy!='fixed_top2_baseline' and cond:
            added+=1
            if policy=='gap_top3_always': pre.append(top3)
            elif policy=='gap_top3_cache_aware':
                if c.has((layer,top3)): resident+=1; retention.add((layer,top3))
                elif len(c.od)<cap: pre.append(top3)
            elif policy=='gap_top3_retention_only':
                if c.has((layer,top3)): resident+=1; retention.add((layer,top3))
            elif policy=='gap_and_score_top3_cache_aware':
                if c.has((layer,top3)): resident+=1; retention.add((layer,top3))
                elif len(c.od)<cap: pre.append(top3)
        for ex in pre:
            k=(layer,ex); is3=(ex==top3 and cond and policy!='fixed_top2_baseline')
            if c.has(k): c.touch(k); continue
            if is3 and policy=='gap_top3_retention_only': continue
            ev=c.ins(k,protect={(layer,top1),(layer,top2)} if is3 else set(),forbid={(layer,top1),(layer,top2)} if is3 else set())
            if ev is None and len(c.od)>=cap and not c.has(k):
                continue
            pref+=1
            if is3: actual+=1
            if ev is not None:
                evict+=1
                if is3: caused+=1
        for ex in sorted(real):
            k=(layer,ex); tot+=1
            if c.has(k): hits+=1; c.touch(k)
            else:
                demand+=1; step_cost[idx]=step_cost.get(idx,0.0)+1.0
                ev=c.ins(k,protect={(layer,top1),(layer,top2)}|retention)
                if ev is not None: evict+=1
        if cond and (top3 in real): useful+=1
    p99=q(list(step_cost.values()) if step_cost else [0.0],0.99)
    return {
        'policy':policy,'gap_threshold':gap_th,'min_top2_score':min_top2,
        'top3_added_ratio':sdiv(added,len(rows)), 'top3_actual_prefetch_ratio':sdiv(actual,max(added,1)),
        'top3_resident_hit_ratio':sdiv(resident,max(added,1)), 'top3_caused_eviction_count':caused,
        'immediate_useful_top3_ratio':sdiv(useful,max(added,1)), 'boundary_useful_top3_ratio':0.0,
        'wasted_top3_prefetch_count':max(0,actual-useful), 'wasted_top3_prefetch_ratio':sdiv(max(0,actual-useful),max(actual,1)),
        'demand_loads':demand,'prefetch_loads':pref,'total_loads':demand+pref,'evictions':evict,
        'cache_hit_rate':sdiv(hits,tot),'avg_cost':sdiv(sum(step_cost.values()),max(len(step_cost),1)),'p99_cost':p99,
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset-path',default='/root/autodl-tmp/decode_predictor_dataset_history_window.pt')
    ap.add_argument('--ckpt-path',default='/root/autodl-tmp/decode_predictor_history_weighted_bce_15.pt')
    ap.add_argument('--output-dir',default='/root/autodl-tmp/decode_uncertainty_prefetch_experiments_v2')
    ap.add_argument('--cache-capacity',type=int,default=16)
    ap.add_argument('--batch-size',type=int,default=4096)
    args=ap.parse_args()

    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    rows,device=build_complete_detail(args)
    write_csv(out/'decode_top3_complete_detail.csv',rows)

    gaps=[float(r['pred_gap23']) for r in rows]
    gapdist=[{'metric':'min','value':min(gaps)},{'metric':'max','value':max(gaps)},{'metric':'mean','value':sum(gaps)/len(gaps)},
             {'metric':'median','value':q(gaps,0.5)},{'metric':'p10','value':q(gaps,0.1)},{'metric':'p20','value':q(gaps,0.2)},
             {'metric':'p30','value':q(gaps,0.3)},{'metric':'p40','value':q(gaps,0.4)},{'metric':'p50','value':q(gaps,0.5)},
             {'metric':'p75','value':q(gaps,0.75)},{'metric':'p90','value':q(gaps,0.9)},{'metric':'p95','value':q(gaps,0.95)}]
    write_csv(out/'decode_gap23_distribution.csv',gapdist)

    useful={
        'total_events':len(rows),
        'immediate_useful_top3_count':sum(r['immediate_useful_top3'] for r in rows),
        'immediate_useful_top3_ratio':sdiv(sum(r['immediate_useful_top3'] for r in rows),len(rows)),
        'boundary_useful_top3_count':sum(r['boundary_useful_top3'] for r in rows),
        'boundary_useful_top3_ratio':sdiv(sum(r['boundary_useful_top3'] for r in rows),len(rows)),
        'top2_miss_rescue_count':sum(r['top2_miss_rescue'] for r in rows),
        'top2_miss_rescue_ratio':sdiv(sum(r['top2_miss_rescue'] for r in rows),max(sum(r['top2_miss'] for r in rows),1)),
    }
    write_csv(out/'decode_top3_usefulness_analysis.csv',[useful])

    score_prob_like=max(float(r['pred_score_top1']) for r in rows)<=1.0001 and min(float(r['pred_score_top3']) for r in rows)>=-1e-6
    thresholds=[0.00,0.01,0.03,0.05,0.10] if score_prob_like else [q(gaps,x) for x in [0.1,0.2,0.3,0.4,0.5]]

    per_dist={1:[r for r in rows if int(r['distance'])==1],2:[r for r in rows if int(r['distance'])==2]}

    sweep=[]
    for d in [1,2]:
        drows=per_dist[d]
        base_stats={
            'top1_hit_rate':sdiv(sum(r['top1_hit'] for r in drows),len(drows)),
            'top2_hit_rate':sdiv(sum(r['top2_hit'] for r in drows),len(drows)),
            'top3_hit_rate':sdiv(sum(r['top3_hit'] for r in drows),len(drows)),
            'any_hit_top2':sdiv(sum(r['any_hit_top2'] for r in drows),len(drows)),
            'any_hit_top3':sdiv(sum(r['any_hit_top3'] for r in drows),len(drows)),
            'pred_top3_hits_real_top1_rate':sdiv(sum(r['pred_top3_hits_real_top1'] for r in drows),len(drows)),
            'pred_top3_hits_real_top2_rate':sdiv(sum(r['pred_top3_hits_real_top2'] for r in drows),len(drows)),
            'pred_top3_hits_real_top3_rate':sdiv(sum(r['pred_top3_hits_real_top3'] for r in drows),len(drows)),
            'top2_miss_rescue_ratio':sdiv(sum(r['top2_miss_rescue'] for r in drows),max(sum(r['top2_miss'] for r in drows),1)),
            'immediate_useful_top3_ratio':sdiv(sum(r['immediate_useful_top3'] for r in drows),len(drows)),
            'boundary_useful_top3_ratio':sdiv(sum(r['boundary_useful_top3'] for r in drows),len(drows)),
        }
        for th in thresholds:
            for pol in ['fixed_top2_baseline','gap_top3_always']:
                sim=run_sim(drows,pol,th,args.cache_capacity)
                row={'distance':d,'policy':pol,'gap_threshold':th,**base_stats,**sim}
                sweep.append(row)
    write_csv(out/'decode_gap_threshold_sweep_v2.csv',sweep)

    # choose best threshold based on cache-aware improvement over baseline
    best_th=thresholds[0]; best_gain=-1e9
    for th in thresholds:
        for d in [1,2]:
            drows=per_dist[d]
            b=run_sim(drows,'fixed_top2_baseline',th,args.cache_capacity)
            c=run_sim(drows,'gap_top3_cache_aware',th,args.cache_capacity)
            g=(b['demand_loads']-c['demand_loads']) - 0.05*max(c['evictions']-b['evictions'],0)
            if g>best_gain: best_gain=g; best_th=th

    ab=[]
    for d in [1,2]:
        drows=per_dist[d]
        base=run_sim(drows,'fixed_top2_baseline',best_th,args.cache_capacity)
        for pol in ['fixed_top2_baseline','gap_top3_always','gap_top3_cache_aware','gap_top3_retention_only']:
            sim=run_sim(drows,pol,best_th,args.cache_capacity)
            sim.update({
                'distance':d,
                'demand_loads_improvement_vs_baseline':sdiv(base['demand_loads']-sim['demand_loads'],max(base['demand_loads'],1)),
                'p99_cost_improvement_vs_baseline':sdiv(base['p99_cost']-sim['p99_cost'],max(base['p99_cost'],1e-9)),
                'eviction_increase_vs_baseline':sim['evictions']-base['evictions'],
                'cache_hit_rate_improvement_vs_baseline':sim['cache_hit_rate']-base['cache_hit_rate'],
            })
            ab.append(sim)
    write_csv(out/'decode_top3_policy_ablation_v2.csv',ab)

    score_scan=[]
    for d in [1,2]:
        drows=per_dist[d]
        base=run_sim(drows,'fixed_top2_baseline',best_th,args.cache_capacity)
        for ms in [0.00,0.05,0.10,0.15,0.20]:
            sim=run_sim(drows,'gap_and_score_top3_cache_aware',best_th,args.cache_capacity,min_top2=ms)
            sim.update({'distance':d,'demand_loads_improvement_vs_baseline':sdiv(base['demand_loads']-sim['demand_loads'],max(base['demand_loads'],1)),
                        'p99_cost_improvement_vs_baseline':sdiv(base['p99_cost']-sim['p99_cost'],max(base['p99_cost'],1e-9)),
                        'eviction_increase_vs_baseline':sim['evictions']-base['evictions'],
                        'cache_hit_rate_improvement_vs_baseline':sim['cache_hit_rate']-base['cache_hit_rate']})
            score_scan.append(sim)
    write_csv(out/'decode_gap_and_score_filter_ablation_v2.csv',score_scan)

    final=[]; final.extend(sweep); final.extend(ab); final.extend(score_scan)
    write_csv(out/'decode_uncertainty_final_comparison_v2.csv',final)

    # best policy over ablation + score filter
    cands=ab+score_scan
    best=min(cands,key=lambda x:(x['p99_cost'],-x['demand_loads_improvement_vs_baseline'],x['eviction_increase_vs_baseline']))
    rep=f'''# Decode Uncertainty-aware Prefetch Experiment Report (V2)

## 1. Motivation
Round-2 re-evaluates gap-aware top3 using complete per-event top3 logs from predictor output and real router probabilities.

## 2. Experimental Setup
- dataset: {args.dataset_path}
- checkpoint: {args.ckpt_path}
- cache_capacity: {args.cache_capacity}
- device for predictor inference: {device}
- simulation: CPU Python LRU logic
- demand: strict real top2 per event (same-token future-layer event only)

## 3. Gap Threshold Sweep
- threshold mode: {'value' if score_prob_like else 'quantile'}
- thresholds: {thresholds}
- selected threshold for ablation: {best_th}

## 4. Policy Ablation
- policies: fixed_top2_baseline / gap_top3_always / gap_top3_cache_aware / gap_top3_retention_only

## 5. Prefetch vs Retention
- evaluated in ablation table with equal cache_capacity=16.

## 6. Main Findings
- pred_top3 is from real predictor inference outputs (not proxy from real router scores).
- real_top3 is from router probabilities in dataset (`future_router_probs_next1/next2`).
- immediate and boundary top3 usefulness are explicitly measured per current event.

## 7. Recommendation
- best policy in this run: {best['policy']} (distance={best['distance']}, gap={best['gap_threshold']}, min_top2={best.get('min_top2_score',0.0)})
- apply score_top2 filter when top3 expansion increases evictions without demand-load gain.
'''
    (out/'decode_uncertainty_final_report_v2.md').write_text(rep,encoding='utf-8')

    print(f'CUDA available: {torch.cuda.is_available()}')
    print(f'Actual device: {device}')
    print(f'cache_capacity = {args.cache_capacity}')
    print('pred_top3 from real predictor output: YES')
    print('real_top3 from real router output: YES')
    print(f'best policy: {best["policy"]}')
    print(f'best threshold: {best["gap_threshold"]}')
    print(f'demand_loads improvement vs baseline: {best["demand_loads_improvement_vs_baseline"]:.6f}')
    print(f'evictions increase vs baseline: {best["eviction_increase_vs_baseline"]}')
    print(f'p99_cost improvement vs baseline: {best["p99_cost_improvement_vs_baseline"]:.6f}')
    print('top3 recommendation: prefer cache-aware or retention-only unless always-prefetch shows clear demand-load gains')

if __name__=='__main__':
    main()
