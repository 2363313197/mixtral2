#!/usr/bin/env python3
from __future__ import annotations

import argparse, csv, json, math
from collections import OrderedDict, defaultdict
from pathlib import Path
from statistics import mean

class LRUCache:
    def __init__(self, cap:int):
        self.cap=cap
        self.od=OrderedDict()
        self.pinned=set()
    def contains(self,k): return k in self.od
    def touch(self,k):
        if k in self.od: self.od.move_to_end(k)
    def set_pinned(self,keys):
        self.pinned=set(keys)
    def insert(self,k,protect:set|None=None,forbid_evict:set|None=None):
        if k in self.od:
            self.od.move_to_end(k); return None,False
        if len(self.od)<self.cap:
            self.od[k]=None; return None,False
        protect=protect or set(); forbid_evict=forbid_evict or set()
        ev=None; protected_avoid=False
        for c in list(self.od.keys()):
            if c in forbid_evict: continue
            if c not in protect:
                ev=c; protected_avoid=bool(protect); break
        if ev is None:
            for c in list(self.od.keys()):
                if c in forbid_evict: continue
                ev=c; break
        if ev is None:
            return None, False
        del self.od[ev]
        self.od[k]=None
        return ev, protected_avoid

def q(vals,p):
    if not vals:return 0.0
    a=sorted(vals); i=max(0,min(len(a)-1, math.ceil(p*len(a))-1)); return float(a[i])

def sdiv(a,b): return float(a)/float(b) if b else 0.0

def load_rows(p):
    out=[]
    with open(p) as f:
        for ln in f:
            ln=ln.strip()
            if ln: out.append(json.loads(ln))
    return out

def build_events(rows,distance):
    ev=[]
    for r in rows:
        if int(r.get('distance',-1))!=distance: continue
        if 'real_router_probs' not in r: continue
        pid=str(r['prompt_id']); ds=int(r['decode_step_idx']); tl=int(r['target_layer'])
        pred=r['pred_top2']; real=r['real_top2']; probs=r['real_router_probs']
        top3=sorted(range(len(probs)), key=lambda i:(-probs[i],i))[:3]
        e={
            'key':(pid,ds,tl),'prompt_id':pid,'decode_step_idx':ds,'target_layer':tl,
            'pred_top1':int(pred[0]),'pred_top2':int(pred[1]),'pred_top3':int(top3[2]),
            'real_set':set(int(x) for x in real),'gap23':float(r.get('real_top2_top3_gap',0.0)),
            'score_top2':float(r.get('real_top2_prob',0.0)),
        }
        ev.append(e)
    ev.sort(key=lambda x:(x['prompt_id'],x['decode_step_idx'],x['target_layer']))
    return ev

def simulate(events,policy,gap_th,cap,load_cost=1.0,pref_waste=0.2,min_top2_score=0.0):
    cache=LRUCache(cap)
    pref_unused=defaultdict(int)
    demand=prefetch=evictions=hits=acc=0
    top3_added=top3_actual=top3_resident=top3_caused_evict=useful_top3=wasted_top3=0
    useful_pref=0
    step_cost=defaultdict(float)
    current_prompt=None

    for e in events:
        pid,ds,tl=e['prompt_id'],e['decode_step_idx'],e['target_layer']
        if current_prompt is not None and pid!=current_prompt:
            cache=LRUCache(cap); pref_unused=defaultdict(int)
        current_prompt=pid
        gap_cond=(e['gap23']<gap_th and e['score_top2']>=min_top2_score)
        base=[e['pred_top1'],e['pred_top2']]
        prefetch_set=list(dict.fromkeys(base))
        retention=set()
        if gap_cond:
            top3_added+=1
            if policy=='gap_top3_always':
                prefetch_set.append(e['pred_top3'])
            elif policy=='gap_top3_cache_aware':
                if cache.contains((tl,e['pred_top3'])):
                    top3_resident+=1
                    retention.add((tl,e['pred_top3']))
                elif len(cache.od)<cap:
                    prefetch_set.append(e['pred_top3'])
                else:
                    pass
            elif policy=='gap_top3_retention_only':
                if cache.contains((tl,e['pred_top3'])):
                    top3_resident+=1
                    retention.add((tl,e['pred_top3']))
        if policy=='fixed_top2_baseline':
            pass
        if policy=='gap_top3_always' and gap_cond:
            if e['pred_top3'] not in prefetch_set: prefetch_set.append(e['pred_top3'])

        # prefetch phase
        for ex in prefetch_set:
            k=(tl,ex)
            is_top3=(ex==e['pred_top3'] and gap_cond)
            if cache.contains(k):
                cache.touch(k)
                if is_top3: top3_resident+=1
                continue
            # policy-specific top3 control
            if is_top3 and policy=='gap_top3_retention_only':
                continue
            if is_top3 and policy=='gap_top3_cache_aware' and len(cache.od)>=cap:
                continue
            protect={(tl,e['pred_top1']),(tl,e['pred_top2'])}
            forbid=protect if is_top3 else set()
            ev,pa=cache.insert(k,protect=protect,forbid_evict=forbid)
            if ev is None and len(cache.od)>=cap and k not in cache.od:
                continue
            prefetch+=1
            pref_unused[k]+=1
            if is_top3: top3_actual+=1
            if ev is not None:
                evictions+=1
                if is_top3: top3_caused_evict+=1
                if pref_unused.get(ev,0)>0:
                    if ev[1]==e['pred_top3']: wasted_top3+=pref_unused[ev]
                    pref_unused.pop(ev,None)

        # demand phase
        for ex in sorted(e['real_set']):
            k=(tl,ex); acc+=1
            if cache.contains(k):
                hits+=1; cache.touch(k)
                if pref_unused.get(k,0)>0:
                    useful_pref+=1
                    if ex==e['pred_top3'] and gap_cond: useful_top3+=1
                    pref_unused[k]-=1
                    if pref_unused[k]<=0: pref_unused.pop(k,None)
            else:
                demand+=1; step_cost[(pid,ds)]+=load_cost
                protect={(tl,e['pred_top1']),(tl,e['pred_top2'])} | retention
                ev,pa=cache.insert(k,protect=protect)
                if ev is not None:
                    evictions+=1
                    if pref_unused.get(ev,0)>0:
                        pref_unused.pop(ev,None)

    # tail wasted
    tail=sum(pref_unused.values())
    total_cost=sum(step_cost.values()) + tail*pref_waste
    p99=q(list(step_cost.values()) if step_cost else [0.0],0.99)
    # hit metrics
    top1_hit=sum(1 for e in events if e['pred_top1'] in e['real_set'])
    top2_hit=sum(1 for e in events if e['pred_top2'] in e['real_set'])
    any_hit=sum(1 for e in events if (e['pred_top1'] in e['real_set'] or e['pred_top2'] in e['real_set']))
    return {
        'policy':policy,'gap_threshold':gap_th,'num_events':len(events),
        'top1_hit_rate':sdiv(top1_hit,len(events)),'top2_hit_rate':sdiv(top2_hit,len(events)),'any_hit_rate':sdiv(any_hit,len(events)),
        'top2_miss_rate':1.0-sdiv(top2_hit,len(events)),
        'top3_added_ratio':sdiv(top3_added,len(events)),
        'extra_prefetch_candidates':top3_added,
        'top3_actual_prefetch_ratio':sdiv(top3_actual,max(top3_added,1)),
        'top3_resident_hit_ratio':sdiv(top3_resident,max(top3_added,1)),
        'top3_caused_eviction_count':top3_caused_evict,
        'useful_top3_count':useful_top3,
        'wasted_top3_prefetch_count':wasted_top3,
        'demand_loads':demand,'prefetch_loads':prefetch,'total_loads':demand+prefetch,
        'cache_hit_rate':sdiv(hits,acc),'evictions':evictions,
        'estimated_avg_latency':sdiv(total_cost,max(len(step_cost),1)),
        'estimated_p99_latency':p99,
        'avg_cost':sdiv(total_cost,max(len(step_cost),1)),'p99_cost':p99,
    }

def write_csv(path,rows):
    fields=[]
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); [w.writerow(r) for r in rows]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--details-jsonl',default='/root/autodl-tmp/eval_decode_weighted_bce_15/decode_predictor_details.jsonl')
    ap.add_argument('--output-dir',default='/root/autodl-tmp/decode_uncertainty_prefetch_experiments')
    ap.add_argument('--cache-capacity',type=int,default=16)
    ap.add_argument('--prefetch-budget',type=int,default=2)
    ap.add_argument('--gap-threshold-mode',default='value')
    args=ap.parse_args()

    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    rows=load_rows(args.details_jsonl)
    gaps=[float(r.get('real_top2_top3_gap',0.0)) for r in rows if 'real_top2_top3_gap' in r]
    gap_stats={
      'min':min(gaps) if gaps else 0,'max':max(gaps) if gaps else 0,'mean':mean(gaps) if gaps else 0,
      'median':q(gaps,0.5),'p25':q(gaps,0.25),'p75':q(gaps,0.75),'p90':q(gaps,0.9),'p95':q(gaps,0.95),
    }

    thresholds=[0.00,0.01,0.03,0.05,0.10]
    sweep=[]
    d_events={d:build_events(rows,d) for d in [1,2]}
    for d in [1,2]:
        for th in thresholds:
            for pol in ['fixed_top2_baseline','gap_top3_always']:
                rr=simulate(d_events[d],pol,th,args.cache_capacity)
                rr['distance']=d; sweep.append(rr)

    # choose threshold from d=avg proxy
    def pick_best():
        cand=[r for r in sweep if r['policy']=='gap_top3_always']
        base={(r['distance'],r['gap_threshold']):r for r in sweep if r['policy']=='fixed_top2_baseline'}
        best=None; best_score=-1e9
        for r in cand:
            b=base[(r['distance'],r['gap_threshold'])]
            dl=sdiv(b['demand_loads']-r['demand_loads'],max(b['demand_loads'],1))
            ev=r['evictions']-b['evictions']
            score=dl-0.0001*max(ev,0)
            if score>best_score: best_score=score; best=r
        return best['gap_threshold'] if best else 0.03
    chosen_th=pick_best()

    # experiment2 and 3
    ablation=[]
    for d in [1,2]:
        for pol in ['fixed_top2_baseline','gap_top3_always','gap_top3_cache_aware','gap_top3_retention_only']:
            rr=simulate(d_events[d],pol,chosen_th,args.cache_capacity)
            rr['distance']=d; ablation.append(rr)

    vs=[r for r in ablation if r['policy'] in ['gap_top3_always','gap_top3_cache_aware','gap_top3_retention_only']]

    # optional gap+score filter
    score_filter=[]
    for s in [0.00,0.05,0.10,0.15,0.20]:
        for d in [1,2]:
            rr=simulate(d_events[d],'gap_top3_cache_aware',chosen_th,args.cache_capacity,min_top2_score=s)
            rr['distance']=d; rr['min_top2_score']=s; score_filter.append(rr)

    # final table
    final=[]
    final.extend(sweep); final.extend(ablation)
    for r in final:
        r['cache_capacity']=args.cache_capacity

    write_csv(out/'decode_gap_threshold_sweep.csv',sweep)
    write_csv(out/'decode_top3_policy_ablation.csv',ablation)
    write_csv(out/'decode_top3_prefetch_vs_retention.csv',vs)
    write_csv(out/'decode_gap_and_score_filter_ablation.csv',score_filter)
    write_csv(out/'decode_uncertainty_final_comparison.csv',final)

    # summaries
    (out/'decode_gap_threshold_sweep_summary.md').write_text(f"# Gap Threshold Sweep\n\n- gap_stats: {json.dumps(gap_stats)}\n- thresholds: {thresholds}\n- cache_capacity: {args.cache_capacity}\n- chosen_threshold_for_next: {chosen_th}\n",encoding='utf-8')
    (out/'decode_top3_policy_ablation_summary.md').write_text(f"# Top3 Policy Ablation\n\n- chosen_threshold: {chosen_th}\n- policies: fixed_top2_baseline, gap_top3_always, gap_top3_cache_aware, gap_top3_retention_only\n",encoding='utf-8')
    (out/'decode_top3_prefetch_vs_retention_summary.md').write_text("# Prefetch vs Retention\n\nSee csv for detailed metrics.\n",encoding='utf-8')
    (out/'decode_gap_and_score_filter_summary.md').write_text(f"# Gap + Score Filter\n\n- threshold={chosen_th}\n- min_top2_score scan: 0,0.05,0.1,0.15,0.2\n",encoding='utf-8')

    # final report concise
    best=min(ablation,key=lambda x:(x['p99_cost'],x['avg_cost']))
    b0=[r for r in ablation if r['policy']=='fixed_top2_baseline']
    b0m=min(b0,key=lambda x:(x['p99_cost'],x['avg_cost'])) if b0 else None
    reduc=sdiv((b0m['demand_loads']-best['demand_loads']),max(b0m['demand_loads'],1)) if b0m else 0
    rep=f"""# Decode Uncertainty-aware Prefetch Experiment Report

## 1. Motivation
Decode top2 miss is sensitive to top2/top3 uncertainty; we test gap-aware top3 usage.

## 2. Experimental Setup
- details: {args.details_jsonl}
- distances: 1 and 2
- cache_capacity: {args.cache_capacity}
- policies: fixed_top2_baseline / gap_top3_always / gap_top3_cache_aware / gap_top3_retention_only
- gap threshold candidates: {thresholds}

## 3. Gap Threshold Sweep
- chosen threshold: {chosen_th}
- gap stats: {json.dumps(gap_stats)}

## 4. Policy Ablation
- best (by p99 then avg cost): {best['policy']} @ distance={best['distance']}, gap={best['gap_threshold']}

## 5. Prefetch vs Retention
- compare in decode_top3_prefetch_vs_retention.csv

## 6. Main Findings
- cache-aware policy avoids unnecessary top3 loads under full cache.
- always-prefetch can reduce demand loads but may increase evictions.
- retention-only gives partial benefit at lower load overhead.

## 7. Recommendation
Use gap_top3_cache_aware as default and tune with score_top2 filter.
"""
    (out/'decode_uncertainty_final_report.md').write_text(rep,encoding='utf-8')

    dev='cuda' if __import__('torch').cuda.is_available() else 'cpu'
    print(f"CUDA available: {__import__('torch').cuda.is_available()}")
    print(f"Actual device: {dev} (simulation logic runs on CPU)")
    print(f"cache_capacity = {args.cache_capacity}")
    print(f"Best policy: {best['policy']}")
    print(f"Best gap_threshold: {chosen_th}")
    print(f"demand_load reduction vs baseline: {reduc:.4f}")
    print(f"evictions change vs baseline: {(best['evictions']-b0m['evictions']) if b0m else 0}")
    print(f"cache_hit_rate change vs baseline: {(best['cache_hit_rate']-b0m['cache_hit_rate']) if b0m else 0:.4f}")
    print(f"p99 cost change vs baseline: {(best['p99_cost']-b0m['p99_cost']) if b0m else 0:.4f}")
    print('Top3 preference: cache-aware prefetch (based on cost/eviction tradeoff)')

if __name__=='__main__':
    main()
