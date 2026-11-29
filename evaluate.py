"""Verify generated designs and create report-ready figures and metrics."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, time
import numpy as np
import torch
import matplotlib.pyplot as plt
from config import *
from model import TinyUNet, DDPM
import solver


def diversity(images):
    if len(images) < 2: return 0.0
    vals=[np.mean(images[i] != images[j]) for i in range(len(images)) for j in range(i+1,len(images))]
    return float(np.mean(vals))


def metrics(targets, actual, designs, train_images):
    valid=[i for i,(w,_) in enumerate(actual) if w > 0]
    err=[np.abs(np.asarray(actual[i])-targets[i]).mean() for i in valid]
    novelty=[]
    for q in designs:
        quadrant=q[:train_images.shape[1],:train_images.shape[2]]
        novelty.append(np.min(np.mean(train_images != quadrant[None], axis=(1,2))))
    return {"validity_rate":len(valid)/max(1,len(actual)),
            "condition_mae_valid":float(np.mean(err)) if err else None,
            "diversity_hamming":diversity(designs), "novelty_hamming":float(np.mean(novelty))}


def main():
    started=time.time(); OUTPUT.mkdir(exist_ok=True)
    d=np.load(DATA_PATH); images=d["images"].astype(np.uint8); labels=d["targets"].astype(float)
    n=int(d["k_points"]); solver.K_POINTS_PER_SEGMENT=n
    ck=torch.load(MODEL_PATH,map_location="cpu",weights_only=False)
    model=TinyUNet(); model.load_state_dict(ck["model"]); model.eval(); ddpm=DDPM(model,ck["steps"])
    train_ids=ck["train_ids"].numpy(); test_ids=ck["test_ids"].numpy()
    train_images=images[train_ids]
    label_scale=np.maximum(labels[train_ids].std(axis=0),.05)
    valid_test=test_ids[labels[test_ids,0]>0]
    pool=valid_test if len(valid_test)>=3 else test_ids
    chosen=pool[np.linspace(0,len(pool)-1,min(30,len(pool)),dtype=int)]
    targets=labels[chosen]
    generated=[]; gen_actual=[]; random_designs=[]; random_actual=[]; nn_designs=[]; nn_actual=[]
    rng=np.random.default_rng(SEED+100)
    print(f"Evaluating {len(chosen)} held-out targets; {8*len(chosen)} generated designs will be checked by the solver.")
    for idx,target in enumerate(targets):
        with torch.no_grad():
            raw=ddpm.sample(torch.tensor(target[None],dtype=torch.float32).repeat(8,1),GUIDANCE)
        qs=(raw[:,0].numpy()>0).astype(np.uint8)
        full=[solver.mirror(q) for q in qs]
        actual=[solver.response(x,n)[:2] for x in full]
        generated.append(full); gen_actual.append(actual)
        rid=rng.choice(train_ids,8,replace=len(train_ids)<8)
        rfull=[solver.mirror(images[j]) for j in rid]
        random_designs.append(rfull); random_actual.append(labels[rid].tolist())
        dist=np.mean(np.abs((labels[train_ids]-target[None])/label_scale),axis=1)
        neighbors=train_ids[np.argsort(dist)[:8]]
        nf=[solver.mirror(images[j]) for j in neighbors]
        nn_designs.append(nf); nn_actual.append(labels[neighbors].tolist())
        print(f"Target {idx+1}/{len(chosen)}: gap={target[0]:.3f}, center={target[1]:.3f}")
    methods={"diffusion":(gen_actual,generated),"random":(random_actual,random_designs),"nearest_neighbor":(nn_actual,nn_designs)}
    summary={}
    for name,(actuals,design_groups) in methods.items():
        flat_actual=[a for group in actuals for a in group]; flat_design=[a for group in design_groups for a in group]
        flat_targets=[t for t in targets for _ in range(8)]
        summary[name]=metrics(flat_targets,flat_actual,flat_design,train_images)
        summary[name]["diversity_hamming"]=float(np.mean([diversity(group) for group in design_groups]))
    summary["settings"]={"targets":len(chosen),"designs_per_target":8,"grid":GRID,"k_points_per_segment":n,"guidance":GUIDANCE,"seed":SEED,"elapsed_seconds":round(time.time()-started,1)}
    summary["targets"]=targets.tolist()
    summary["per_target"]=[{"target":targets[i].tolist(),"diffusion_achieved":gen_actual[i],
                            "random_achieved":random_actual[i],"nearest_neighbor_achieved":nn_actual[i]}
                           for i in range(len(chosen))]
    with open(ROOT/"results.json","w",encoding="utf-8") as f: json.dump(summary,f,indent=2)
    # Three groups of generated alternatives for the same desired responses.
    fig,axes=plt.subplots(3,8,figsize=(14,5.5))
    for r in range(3):
        for c in range(8):
            axes[r,c].imshow(generated[r][c],cmap="gray_r",vmin=0,vmax=1)
            axes[r,c].set_title(f"gap {gen_actual[r][c][0]:.2f}",fontsize=8); axes[r,c].axis("off")
        axes[r,0].set_ylabel(f"target\n{targets[r,0]:.2f}",rotation=0,labelpad=30,va="center")
    fig.suptitle("One target, many solver-checked topologies"); fig.tight_layout()
    fig.savefig(OUTPUT/"generated_topologies.png",dpi=170); plt.close(fig)
    # Compare dispersion curves from two candidates for the same target.
    fig,ax=plt.subplots(figsize=(7,4))
    for j in range(2):
        bands=solver.band_structure(generated[0][j],n)
        for b in range(min(6,len(bands))): ax.plot(np.arange(bands.shape[1]),bands[b],color=f"C{j}",alpha=.7)
        ax.plot([],[],color=f"C{j}",label=f"candidate {j+1}, gap={gen_actual[0][j][0]:.2f}")
    ax.set(xlabel="Bloch wave-vector sample",ylabel="Normalized frequency",title=f"Band structure; target gap={targets[0,0]:.2f}")
    ax.legend(); fig.tight_layout(); fig.savefig(OUTPUT/"band_diagram.png",dpi=170); plt.close(fig)
    # Summary table as a standalone PNG.
    cols=["validity_rate","condition_mae_valid","diversity_hamming","novelty_hamming"]
    table=[[name]+["—" if summary[name][k] is None else f"{summary[name][k]:.3f}" for k in cols] for name in methods]
    fig,ax=plt.subplots(figsize=(11,2.4)); ax.axis("off")
    tab=ax.table(cellText=table,colLabels=["Method","Validity","Condition MAE*","Diversity","Novelty"],loc="center",cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(10); tab.scale(1,1.7)
    ax.set_title("Solver-verified evaluation (*valid designs only)"); fig.tight_layout()
    fig.savefig(OUTPUT/"results_table.png",dpi=170,bbox_inches="tight"); plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(7,4))
    for ax,q in zip(axes.flat,images[:8]): ax.imshow(q,cmap="gray_r",vmin=0,vmax=1); ax.axis("off")
    fig.suptitle("Examples from solver-labeled training data"); fig.tight_layout()
    fig.savefig(OUTPUT/"training_examples.png",dpi=170); plt.close(fig)
    print(json.dumps(summary,indent=2)); print(f"Evaluation elapsed {(time.time()-started)/60:.1f} min")


if __name__ == "__main__": main()
