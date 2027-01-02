"""Two policy ranks, each with an isolated reward GPU. Global 8 x 16 signed AWM."""
import copy
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter

from .experiment_data import relative_advantages, seed_for
from .rewards import RewardScorer
from .train_awm import (atomic_json, evaluate_dev, matrix, publish_final, restore,
                        save_checkpoint, score_candidate, update_ema, BASE_UPDATE)

def init():
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or int(os.environ["RANK"]) != rank or torch.cuda.device_count()!=4:
        raise RuntimeError("Run scripts/run_dual_v4.sh on one host with four GPUs")
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=timedelta(hours=1))
    print(f"rank={rank} policy GPU={rank} reward GPU={rank+2} (two persistent evaluators)",flush=True)
    return rank

def gather(obj):
    dest=[None,None]
    dist.all_gather_object(dest,obj)
    return dest

def sum_gradients(params):
    """Sum the two partial gradients, already scaled by the global batch size, in bounded host buffers.

    Host Gloo avoids a dependency on peer memory access between consumer GPUs.
    """
    present=torch.tensor([int(p.grad is not None) for p in params],dtype=torch.int32)
    dist.all_reduce(present)
    if (present==1).any():
        raise RuntimeError("Policy ranks disagree on trainable gradients")
    grads=[p.grad for p in params if p.grad is not None]
    def reduce_bucket(items):
        flat=torch.cat([g.detach().reshape(-1) for g in items])
        host=flat.cpu()
        dist.all_reduce(host,op=dist.ReduceOp.SUM)
        flat.copy_(host)
        for g,part in zip(items,flat.split([g.numel() for g in items]),strict=True):
            g.copy_(part.view_as(g))
    bucket=[]; size=0
    for g in grads:
        if bucket and size+g.numel()>16*1024*1024:
            reduce_bucket(bucket)
            bucket=[]; size=0
        bucket.append(g)
        size+=g.numel()
    if bucket:
        reduce_bucket(bucket)

def start_workers(args,rank,stack):
    pairs=[]
    for _ in range(2):
        scorer=RewardScorer(args.data_root,args.cache_root,torch.device("cuda",rank+2))
        scorer._start()
        stack.callback(scorer.close)
        # One serial queue per scorer. last_wer_counts belongs to that scorer only.
        queue=stack.enter_context(ThreadPoolExecutor(max_workers=1))
        pairs.append((scorer,queue))
    return pairs

def collect(args,source,workers,batch,rank,step,verbose):
    from .group_rollout import rollout_group
    local={}
    for i in range(rank, args.batch_conditions, dist.get_world_size()):
        pair=batch[i]
        cond=source.condition(pair)
        seeds=[seed_for(args.seed,"train",step,pair["target_key"],j) for j in range(args.group)]
        endpoints,waves=rollout_group(source,cond,seeds,args.nfe)
        if not (len(endpoints) == len(waves) == len(set(seeds)) == args.group):
            raise RuntimeError(f"Expected {args.group} independently seeded candidates")
        jobs=[]
        for j,wave in enumerate(waves):
            scorer,queue=workers[j%len(workers)]
            jobs.append(queue.submit(score_candidate,scorer,cond,wave,j,seeds[j]))
        local[i]=(cond,endpoints,jobs)
        if verbose:
            print(f"rank={rank} step={step} condition={i} generated {len(endpoints)}",flush=True)
    records=[]
    for i,(cond,ends,jobs) in local.items():
        p=batch[i]
        scored=[f.result() for f in jobs]
        records.append((i,dict(target_key=cond.target_key,reference_key=cond.reference_key,
                               ref_regime=p['ref_regime'],protocol=p['protocol'],selection=p.get('selection','unfiltered'),
                               candidates=scored)))
        if verbose:
            print(f"rank={rank} step={step} condition={i} scored {len(scored)}",flush=True)
    all_records=sorted(sum(gather(records),[]),key=lambda r:r[0])
    if [i for i,_ in all_records]!=list(range(args.batch_conditions)):
        raise RuntimeError("Incomplete batch")
    groups=[r for i,r in all_records]
    for g,p in zip(groups,batch,strict=True):
        if (g['target_key'],g['reference_key'])!=(p['target_key'],p['reference_key']):
            raise RuntimeError("Pair order mismatch")
    if len({c["seed"] for g in groups for c in g["candidates"]}) != args.batch_conditions * args.group:
        raise RuntimeError("Expected a unique noise seed per candidate in the global batch")
    return groups,local

def update(args,source,ref,ema,opt,params,groups,local,advantages,step):
    total = args.batch_conditions * args.group
    if len(groups) != args.batch_conditions or advantages.shape != (args.batch_conditions, args.group):
        raise ValueError(f"Expected {args.batch_conditions} conditions x {args.group} candidates")
    opt.zero_grad(set_to_none=True)
    sums=torch.zeros(4,dtype=torch.float64)
    for b,(condition,endpoints,_) in local.items():
        for j,endpoint in enumerate(endpoints):
            seed=seed_for(args.seed,"renoise",step,groups[b]["target_key"],j)
            fm,drift=source.loss(endpoint,condition,ref,seed,args.mc)
            policy=advantages[b,j].item()*fm
            loss=(policy+args.beta*drift)/total
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite loss step={step} b={b} j={j}")
            loss.backward()
            sums+=torch.tensor([policy.item(),fm.item(),drift.item(),1.],dtype=torch.float64)
    local_calls = int(sums[3])
    if local_calls * dist.get_world_size() != total:
        raise RuntimeError(f"Unexpected backward count on this rank: {local_calls}")
    dist.all_reduce(sums)
    if int(sums[3])!=total:
        raise RuntimeError("Missing gradients")
    sum_gradients(params)
    norm=clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
    if norm<=0:
        raise RuntimeError("Zero gradient")
    opt.step()
    update_ema(ema,source.model,args.ema_decay)
    opt.zero_grad(set_to_none=True)
    means=dict(zip(("policy","fm","reference_velocity"),(sums[:3]/total).tolist()))
    means["total"]=means["policy"]+args.beta*means["reference_velocity"]
    return means, norm, local_calls

def policy_probe(params):
    # Cross-rank canary after the optimizer step. Probe each trainable tensor.
    with torch.no_grad():
        s=torch.stack([p.detach().reshape(-1)[p.numel()//2].float() for p in params if p.numel()])
        if not torch.isfinite(s).all():
            raise FloatingPointError("Nonfinite parameter")
        return s.cpu().numpy().tobytes()

def train_parallel(args,source,workers,pairs,dev,rank):
    reference=copy.deepcopy(source.model).eval().requires_grad_(False)
    ema=copy.deepcopy(reference).cpu()
    params=[p for p in source.model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.)
    # Serialize restore to avoid two writers if an interrupted final snapshot needs publication.
    if rank==1:dist.barrier()
    final_only = args.eval_every == 0
    start=restore(args.output,source.model,ema,opt,args.steps,mixed=True,final_only=final_only)
    if rank==0:dist.barrier()
    starts=gather((start,policy_probe(params)))
    if starts[0]!=starts[1] or len(pairs)!=args.steps*args.batch_conditions:
        raise RuntimeError("Different policy state or incomplete schedule")
    print(f"rank={rank} ready, resume={start}, training pairs={len(pairs)}",flush=True)
    with ExitStack() as stack:
        writer=None
        if rank==0:
            events=args.output/"events"
            writer=stack.enter_context(SummaryWriter(str(events),purge_step=start+1 if events.exists() else None))
        def validate(step):
            if rank==0:
                folder=args.output/'checkpoints'
                snapshot=folder/f'model_{BASE_UPDATE+step}.pt'
                if args.keep_eval_weights and not snapshot.exists():
                    publish_final(folder/'model_last.pt',snapshot)
                scorer,queue=workers[0]
                if not (args.output/'dev'/'step_000000.json').exists():
                    evaluate_dev(args,source,scorer,dev,0,writer,reference,queue)
                if not (args.output/'dev'/f'step_{step:06d}.json').exists():
                    try:
                        evaluate_dev(args,source,scorer,dev,step,writer,ema.to(source.device),queue)
                    finally:
                        ema.cpu()
            dist.barrier()
        if args.eval_every and start and start%args.eval_every==0:
            validate(start)
        for step in range(start+1,args.steps+1):
            tic=time.monotonic()
            torch.cuda.reset_peak_memory_stats(source.device)
            begin = (step - 1) * args.batch_conditions
            batch = pairs[begin:begin + args.batch_conditions]
            groups, local = collect(args, source, workers, batch, rank, step, step <= start + 2)
            gen=time.monotonic()-tic
            advantages, _, stats = relative_advantages(
                matrix(groups), args.weights, normalization=args.normalization
            )
            if step<=start+2:
                print(f"rank={rank} step={step} global={tuple(advantages.shape)} rollout={gen:.2f}s, "
                      f"starting {len(local) * args.group} backward calls", flush=True)
            means, norm, local_calls = update(args, source, reference, ema, opt, params, groups, local, advantages, step)
            probes=gather((norm,policy_probe(params)))
            if probes[0][1]!=probes[1][1] or abs(probes[0][0]-probes[1][0])>1e-6:
                raise RuntimeError("Ranks diverged after optimizer update")
            peaks=gather(torch.cuda.max_memory_allocated(source.device)/2**20)
            if rank==0:
                edits=[[c["wer"]["edits"] for c in g["candidates"]] for g in groups]
                stats.update(wer_mixed_groups=sum(min(e)==0<max(e) for e in edits),
                             wer_perfect_groups=sum(max(e)==0 for e in edits),
                             wer_untied_groups=sum(min(e)<max(e) for e in edits),
                             repeat_selected=0,unstable_selected=0,gradient_norm=norm,
                             rollout_seconds=gen,step_seconds=time.monotonic()-tic,
                             global_candidates=advantages.numel(), backward_calls_per_rank=local_calls,
                             policy0_peak_mib=peaks[0],policy1_peak_mib=peaks[1],ranks_synced=1)
                for label,record in [('loss',means),('rollout',stats)]:
                    for k,v in record.items():
                        writer.add_scalar(f'{label}/{k}',v,step)
                for b,g in enumerate(groups):
                    for j,c in enumerate(g['candidates']):
                        c['advantage']=advantages[b,j].item()
                atomic_json(args.output/'train'/f'step_{step:06d}.json',dict(step=step,groups=groups,stats=stats,loss=means))
                writer.flush()
                print(f"step={step}/{args.steps} active={stats['active_groups']}/{len(groups)} samples={advantages.numel()} synced=2 grad={norm:.6g} "
                      f"loss={means['total']:.6g} rollout={gen:.1f}s total={stats['step_seconds']:.1f}s peaks={peaks}",flush=True)
                save_checkpoint(args.output,source.model,ema,opt,step,args.steps,
                                recovery=(step==1 or step%25==0),final_only=final_only)
            del local,groups
            if step==1 or step%25==0:dist.barrier()
            if args.eval_every and (step%args.eval_every==0 or step==args.steps):
                validate(step)
    if rank==0:print(f"Completed VoxDub AWM at update {BASE_UPDATE+args.steps}",flush=True)
