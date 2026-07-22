from itertools import combinations, product
from pathlib import Path
import os
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr, rankdata

BASE = Path(os.environ.get("GVHD_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve()
OUT = BASE / "robustness_audit"
H5AD = BASE / "downloaded_project_data/GSE307215/GSE307215_adata_integrate.h5ad"
MODULE_FILE = Path(__file__).resolve().parents[1] / "modules" / "locked_module_definitions.csv"
EDGE_FILE = BASE / "mechanism_path_consistency/spatial_mechanism_path_edges_by_sample.csv"
SAMPLE_MAP_FILE = BASE / "expanded_spatial_correlation_by_sample.csv"
EVIDENCE_FILE = BASE / "multicohort_evidence_rank_fdr_corrected.csv"
CONTROL = "Endothelial_identity"
EDGES = [("Endothelial_activation", "Coagulation_thrombosis", "endothelial activation -> coagulation"), ("Endothelial_activation", "Leukocyte_adhesion_trafficking", "endothelial activation -> leukocyte adhesion"), ("Endothelial_activation", "ECM_fibrosis", "endothelial activation -> ECM/fibrosis"), ("Endothelial_activation", "Complement", "endothelial activation -> complement")]
PRIMARY = ["Coagulation_thrombosis", "Endothelial_activation", "Complement", "Endothelial_identity", "IFN_II_response", "IFN_I_response", "Leukocyte_adhesion_trafficking", "ECM_fibrosis"]
TIER1 = ["Coagulation_thrombosis", "Endothelial_activation", "Complement", "Endothelial_identity"]

def bh(p):
    p = np.asarray(p, float); order = np.argsort(p); q = p[order] * len(p) / np.arange(1, len(p)+1); q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[order] = np.minimum(q, 1); return out

def signflip(x):
    x = np.asarray(x, float); obs = x.mean(); null = np.array([(x*np.array(s)).mean() for s in product((-1,1), repeat=len(x))]); return float(np.mean(null >= obs-1e-15)), float(obs)

def partial(x, y, z):
    a = np.column_stack([x,y,z]); a = a[np.isfinite(a).all(1)]
    if len(a) < 4: return np.nan, np.nan
    r = np.column_stack([rankdata(a[:,i]) for i in range(3)]); d = np.column_stack([np.ones(len(r)),r[:,2]])
    xr = r[:,0]-d@np.linalg.lstsq(d,r[:,0],rcond=None)[0]; yr = r[:,1]-d@np.linalg.lstsq(d,r[:,1],rcond=None)[0]
    return pearsonr(xr,yr)

def patient_lopo(df, rho):
    p = df.groupby("patient", as_index=False)[rho].mean(); rows=[]
    for omitted in p.patient:
        x=p.loc[p.patient!=omitted,rho].to_numpy(); pv,mean=signflip(x); rows.append((omitted,mean,pv,int((x>0).sum()),len(x)))
    return p, rows

def decode(node):
    if isinstance(node,h5py.Dataset):
        x=node[:]; return np.array([v.decode() if isinstance(v,bytes) else v for v in x],dtype=object)
    cat=decode(node['categories']); codes=np.asarray(node['codes'][:],int); out=np.empty(len(codes),dtype=object); out[:]=None; ok=(codes>=0)&(codes<len(cat)); out[ok]=cat[codes[ok]]; return out

def run_lopo():
    edge=pd.read_csv(EDGE_FILE).merge(pd.read_csv(SAMPLE_MAP_FILE,usecols=['patient','sample']).drop_duplicates(),on='sample',validate='many_to_one')
    summary=[]; folds=[]
    for _,_,label in EDGES:
        s=edge[edge.path_edge==label][['patient','sample','partial_spearman_rho_control_endothelial_identity']].rename(columns={'partial_spearman_rho_control_endothelial_identity':'rho'})
        p, lopo=patient_lopo(s,'rho'); pv,mean=signflip(p.rho)
        summary.append({'path_edge':label,'patient_n':len(p),'patient_mean_rho':mean,'patient_median_rho':p.rho.median(),'positive_patient_n':int((p.rho>0).sum()),'exact_one_sided_p':pv})
        for omitted,fold_mean,fold_p,pos,n in lopo: folds.append({'path_edge':label,'omitted_patient':omitted,'retained_patient_n':n,'lopo_mean_rho':fold_mean,'positive_retained_patient_n':pos,'exact_one_sided_p':fold_p})
    out=pd.DataFrame(summary); out['bh_fdr_four_edges']=bh(out.exact_one_sided_p); out.to_csv(OUT/'01_patient_level_exact_inference.csv',index=False); pd.DataFrame(folds).to_csv(OUT/'02_leave_one_patient_out_stability.csv',index=False)

def run_bootstrap():
    rng=np.random.default_rng(20260722); rows=[]
    edge=pd.read_csv(EDGE_FILE).merge(pd.read_csv(SAMPLE_MAP_FILE,usecols=['patient','sample']).drop_duplicates(),on='sample',validate='many_to_one')
    for _,_,label in EDGES:
        s=edge[edge.path_edge==label][['patient','partial_spearman_rho_control_endothelial_identity']].rename(columns={'partial_spearman_rho_control_endothelial_identity':'rho'}); p=s.groupby('patient').rho.mean().to_numpy(); boot=np.array([rng.choice(p,len(p),replace=True).mean() for _ in range(10000)]); rows.append({'path_edge':label,'patient_n':len(p),'observed_patient_mean_rho':p.mean(),'bootstrap_95ci_low':np.quantile(boot,.025),'bootstrap_95ci_high':np.quantile(boot,.975),'bootstrap_replicates':10000,'random_seed':20260722})
    pd.DataFrame(rows).to_csv(OUT/'10_patient_cluster_bootstrap_ci.csv',index=False)

def run_overlap():
    m=pd.read_csv(MODULE_FILE); gs={k:set(v.gene.astype(str).str.upper()) for k,v in m.groupby('module')}; definitions=[]; clean={}
    for source,target,label in EDGES:
        a,b,c=gs[source],gs[target],gs[CONTROL]; ca=a-b-c; cb=b-a-c; cc=c-a-b; clean[label]=(ca,cb,cc)
        definitions.append({'path_edge':label,'source_original_n':len(a),'source_clean_n':len(ca),'target_original_n':len(b),'target_clean_n':len(cb),'control_original_n':len(c),'control_clean_n':len(cc),'source_target_shared':';'.join(sorted(a&b)),'source_control_shared':';'.join(sorted(a&c)),'target_control_shared':';'.join(sorted(b&c))})
    with h5py.File(H5AD,'r') as f:
        genes=decode(f['var']['_index']); lookup={str(g).upper():i for i,g in enumerate(genes)}; patient=decode(f['obs']['patient']); sample=decode(f['obs']['sample']); tissue=np.asarray(f['obs']['in_tissue'][:],int); ptr=np.asarray(f['X']['indptr'][:],np.int64); n=len(ptr)-1; scores={}
        for label,(a,b,c) in clean.items():
            scores[label]=[np.asarray([lookup[g] for g in sorted(s) if g in lookup],int) for s in (a,b,c)]
        vals={label:[np.full(n,np.nan,np.float32) for _ in range(3)] for label in clean}
        for start in range(0,n,5000):
            end=min(start+5000,n); first=int(ptr[start]); last=int(ptr[end]); data=np.asarray(f['X']['data'][first:last]); ind=np.asarray(f['X']['indices'][first:last],np.int32); ip=ptr[start:end+1]-first; block=sparse.csr_matrix((data,ind,ip),shape=(end-start,len(genes)))
            for label,sets in scores.items():
                for j,idx in enumerate(sets): vals[label][j][start:end]=np.asarray(block[:,idx].mean(1)).ravel()
    meta=pd.DataFrame({'patient':patient,'sample':sample,'tissue':tissue}); keep=(meta.tissue==1); rows=[]
    for _,_,label in EDGES:
        for s,ix in meta[keep].groupby('sample').groups.items():
            ix=np.asarray(ix); rho,p=partial(vals[label][0][ix],vals[label][1][ix],vals[label][2][ix]); rows.append({'patient':meta.iloc[ix[0]].patient,'sample':s,'path_edge':label,'overlap_excluded_rho':rho,'spot_p_descriptive_only':p})
    sample=pd.DataFrame(rows); summary=[]; folds=[]
    for _,_,label in EDGES:
        p,lopo=patient_lopo(sample[sample.path_edge==label][['patient','sample','overlap_excluded_rho']].rename(columns={'overlap_excluded_rho':'rho'}),'rho'); pv,mean=signflip(p.rho); summary.append({'path_edge':label,'patient_n':len(p),'overlap_excluded_patient_mean_rho':mean,'positive_patient_n':int((p.rho>0).sum()),'exact_one_sided_p':pv})
        for omit,fmean,fp,pos,n in lopo: folds.append({'path_edge':label,'omitted_patient':omit,'lopo_overlap_excluded_mean_rho':fmean,'positive_retained_patient_n':pos,'exact_one_sided_p':fp})
    out=pd.DataFrame(summary); out['bh_fdr_four_edges']=bh(out.exact_one_sided_p); pd.DataFrame(definitions).to_csv(OUT/'03_pairwise_overlap_exclusion_definitions.csv',index=False); sample.to_csv(OUT/'04_overlap_excluded_sample_rhos.csv',index=False); out.to_csv(OUT/'05_overlap_excluded_patient_inference.csv',index=False); pd.DataFrame(folds).to_csv(OUT/'06_overlap_excluded_lopo.csv',index=False)

def features(names,gs):
    sizes=[len(gs[x]) for x in names]; inter=[len(gs[a]&gs[b]) for a,b in combinations(names,2)]; jac=[len(gs[a]&gs[b])/len(gs[a]|gs[b]) for a,b in combinations(names,2)]; return {'total_gene_memberships':sum(sizes),'size_sd':float(np.std(sizes)),'shared_gene_count_sum':sum(inter),'overlapping_pair_n':sum(x>0 for x in inter),'max_pairwise_jaccard':max(jac),'mean_pairwise_jaccard':float(np.mean(jac))}

def metrics(d):
    p=pd.to_numeric(d.bulk_meta_fdr).clip(lower=1e-300); return {'mean_evidence_score':d.evidence_score_0_to_6.mean(),'mean_neglog10_meta_fdr':(-np.log10(p)).mean(),'tier1_or_tier2_n':int(d.evidence_tier.astype(str).str.contains('Tier 1|Tier 2').sum()),'direction_consistent_n':int(d.direction_consistent_all_layers.fillna(False).astype(bool).sum())}

def run_matched():
    m=pd.read_csv(MODULE_FILE); gs={k:set(v.gene.astype(str).str.upper()) for k,v in m.groupby('module')}; ev=pd.read_csv(EVIDENCE_FILE); avail=[x for x in ev.module if x in gs]; ev=ev[ev.module.isin(avail)]; allrows=[]; outrows=[]
    for setname,obsnames in [('primary_vascular_axis',PRIMARY),('core_tier1_axis',TIER1)]:
        obsnames=[x for x in obsnames if x in avail]; of=features(obsnames,gs); om=metrics(ev[ev.module.isin(obsnames)]); cand=[]
        for comb in combinations(avail,len(obsnames)):
            if set(comb)==set(obsnames): continue
            f=features(comb,gs); row={'set_name':setname,'module_set':';'.join(comb),**f,**metrics(ev[ev.module.isin(comb)])}; cand.append(row)
        c=pd.DataFrame(cand); st=max(2,round(of['total_gene_memberships']*.05)); sh=max(1,round(max(1,of['shared_gene_count_sum'])*.25)); pa=max(1,round(max(1,of['overlapping_pair_n'])*.25)); c=c[(abs(c.total_gene_memberships-of['total_gene_memberships'])<=st)&(abs(c.shared_gene_count_sum-of['shared_gene_count_sum'])<=sh)&(abs(c.overlapping_pair_n-of['overlapping_pair_n'])<=pa)&(abs(c.max_pairwise_jaccard-of['max_pairwise_jaccard'])<=.10)].copy(); c['matched_set_n']=len(c); allrows.append(c)
        for metric,value in om.items():
            null=c[metric].to_numpy(float); outrows.append({'set_name':setname,'metric':metric,'observed':value,'matched_set_n':len(null),'null_mean':np.mean(null) if len(null) else np.nan,'empirical_upper_tail_p':(np.sum(null>=value)+1)/(len(null)+1) if len(null) else np.nan,**{'observed_'+k:v for k,v in of.items()},'size_caliper':st,'shared_gene_caliper':sh,'overlap_pair_caliper':pa,'max_jaccard_caliper':.10})
    pd.concat(allrows,ignore_index=True).to_csv(OUT/'07_structurally_matched_module_sets.csv',index=False); pd.DataFrame(outrows).to_csv(OUT/'08_structurally_matched_results.csv',index=False)

def run_module_audit():
    modules=pd.read_csv(MODULE_FILE); qc=pd.read_csv(BASE/'expanded_module_gene_match_qc.csv'); gene_sets={k:set(v.gene.astype(str).str.upper()) for k,v in modules.groupby('module')}; rows=[]
    for module,genes in gene_sets.items():
        q=qc[qc.module==module].iloc[0] if (qc.module==module).any() else None; rows.append({'module':module,'defined_gene_n':len(genes),'matched_gene_n':int(q.matched_gene_n) if q is not None else np.nan,'missing_gene_n':int(q.missing_gene_n) if q is not None else np.nan,'missing_genes':q.missing_genes if q is not None else '', 'module_version':'ENDO_LOCK_2026-07-19_v1'})
    pairs=[]
    for a,b in combinations(sorted(gene_sets),2):
        inter=gene_sets[a]&gene_sets[b]; union=gene_sets[a]|gene_sets[b]; pairs.append({'module_a':a,'module_b':b,'module_a_gene_n':len(gene_sets[a]),'module_b_gene_n':len(gene_sets[b]),'shared_gene_n':len(inter),'jaccard':len(inter)/len(union),'shared_genes':';'.join(sorted(inter))})
    pd.DataFrame(rows).to_csv(OUT/'11_module_definition_audit.csv',index=False); pd.DataFrame(pairs).query('shared_gene_n > 0').to_csv(OUT/'12_module_overlap_audit.csv',index=False)

def main():
    run_lopo(); run_bootstrap(); run_overlap(); run_matched(); run_module_audit()
    text=['# Robustness audit summary','', 'Patient-level exact inference:',pd.read_csv(OUT/'01_patient_level_exact_inference.csv').to_csv(index=False),'','Overlap-excluded inference:',pd.read_csv(OUT/'05_overlap_excluded_patient_inference.csv').to_csv(index=False),'','Structurally matched permutation:',pd.read_csv(OUT/'08_structurally_matched_results.csv').to_csv(index=False),'','LOPO folds contain four patients, so the minimum attainable one-sided exact P value per fold is 0.0625; LOPO folds are interpreted primarily by effect direction and range.']
    (OUT/'09_robustness_audit_summary.md').write_text('\n'.join(text),encoding='utf-8')
    print((OUT/'09_robustness_audit_summary.md').read_text(encoding='utf-8'))

if __name__=='__main__': main()

