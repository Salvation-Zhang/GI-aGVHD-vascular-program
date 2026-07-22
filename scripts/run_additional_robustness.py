from itertools import product
from pathlib import Path
import os
import gzip
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, rankdata, t

BASE=Path(os.environ.get('GVHD_ANALYSIS_ROOT', Path(__file__).resolve().parents[1])).resolve(); OUT=BASE/'additional_robustness'; OUT.mkdir(exist_ok=True)
SPOT=BASE/'expanded_spatial_spot_scores_for_composite.csv'; MODS=Path(__file__).resolve().parents[1]/'modules'/'locked_module_definitions.csv'
G134=BASE/'external_validation_GSE134662/GSE134662_deep_module_scores.csv'; G215=BASE/'external_validation_GSE215068/GSE215068_manual_group_module_scores.csv'
E134=BASE/'external_validation_GSE134662/GSE134662_Clinical_Pairs.txt.gz'; E215=BASE/'external_validation_GSE215068/GSE215068_symbol_expression_matrix.csv'
M215=BASE/'external_validation_GSE215068/GSE215068_manual_group_template.csv'
VASC=['Endothelial_activation','Coagulation_thrombosis','Complement','IFN_II_response','Leukocyte_adhesion_trafficking','ECM_fibrosis']
OUTCOMES=['Vascular_injury_composite']+VASC+['IFN_I_response']
CELL_MARKERS={
'Endothelial_abundance':['PECAM1','CDH5','KDR','FLT1','EMCN','ESAM','CLDN5','RAMP2','RGCC','EPAS1'],
'T_cell_abundance':['CD3D','CD3E','CD3G','TRAC','TRBC1','TRBC2','CD2','CD247','LCK','IL7R'],
'Myeloid_abundance':['LYZ','LST1','TYROBP','FCER1G','CTSS','AIF1','CD68','SPI1','CSF1R','FCGR2A'],
'Fibroblast_abundance':['DCN','LUM','COL6A1','COL6A2','PDGFRA','PDGFRB','FBLN1','FBLN2','C7','C1S'],
'Epithelial_abundance':['EPCAM','KRT8','KRT18','KRT19','KRT20','MUC1','MUC2','VIL1','KRT7','TACSTD2'],
'Neutrophil_abundance':['FCGR3B','CSF3R','CXCR2','MMP8','ELANE','CEACAM8','OLFM4','FPR1','FPR2','MNDA']}

def bh(p):
 p=np.asarray(p,float); o=np.argsort(p); q=p[o]*len(p)/np.arange(1,len(p)+1); q=np.minimum.accumulate(q[::-1])[::-1]; z=np.empty_like(q); z[o]=np.minimum(q,1); return z
def signflip(x):
 x=np.asarray(x,float); obs=x.mean(); null=np.array([(x*np.array(s)).mean() for s in product((-1,1),repeat=len(x))]); return obs,float(np.mean(null>=obs-1e-15))
def zscore(x):
 x=np.asarray(x,float); sd=np.nanstd(x); return (x-np.nanmean(x))/sd if sd>0 else np.zeros(len(x))
def auc(y,s):
 y=np.asarray(y); s=np.asarray(s,float); u=mannwhitneyu(s[y==1],s[y==0],alternative='two-sided').statistic; return float(u/(sum(y==1)*sum(y==0)))
def boot_auc(y,s,seed=20260723,n=2000):
 rng=np.random.default_rng(seed); y=np.asarray(y); s=np.asarray(s,float); ip=np.where(y==1)[0]; ic=np.where(y==0)[0]; vals=[]
 for _ in range(n):
  ix=np.r_[rng.choice(ip,len(ip),True),rng.choice(ic,len(ic),True)]; vals.append(auc(y[ix],s[ix]))
 return auc(y,s),*np.quantile(vals,[.025,.975])
def signed_z(p,e): return np.sign(e if e!=0 else 1)*norm.isf(max(min(p,1),1e-300)/2)
def ols(y,X):
 X=np.asarray(X,float); y=np.asarray(y,float); ok=np.isfinite(y)&np.isfinite(X).all(1); X=X[ok]; y=y[ok]; b=np.linalg.lstsq(X,y,rcond=None)[0]; resid=y-X@b; df=len(y)-X.shape[1]; s2=(resid@resid)/df; cov=s2*np.linalg.pinv(X.T@X); se=np.sqrt(np.diag(cov)); tv=b/se; pv=2*t.sf(abs(tv),df); return b,se,pv,len(y),df

def add_comp(df,used):
 z=np.column_stack([zscore(df[m]) for m in used]); return z.mean(1)

def run_lomo():
 spots=pd.read_csv(SPOT); smap=spots[['patient','sample','sample_type','grade']].drop_duplicates(); rows=[]
 bulk={'GSE134662':(pd.read_csv(G134),'state','GVHD','Normal'),'GSE215068':(pd.read_csv(G215),'group','GVHD','Non_GVHD')}
 for dropped in ['none']+VASC:
  used=[m for m in VASC if m!=dropped]; spatial=[]
  for key,sub in spots.groupby(['patient','sample','sample_type','grade']):
   comp=np.column_stack([zscore(sub[m+'_score']) for m in used]).mean(1); hi=sub.endothelial_high.astype(bool).to_numpy(); spatial.append({'patient':key[0],'sample':key[1],'effect':comp[hi].mean()-comp[~hi].mean()})
  ps=pd.DataFrame(spatial).groupby('patient').effect.mean(); pmean,pp=signflip(ps)
  brow=[]
  for cohort,(df,gcol,pos,neg) in bulk.items():
   c=add_comp(df,used); y=(df[gcol]==pos).astype(int).to_numpy(); eff=c[y==1].mean()-c[y==0].mean(); mp=mannwhitneyu(c[y==1],c[y==0],alternative='two-sided').pvalue; a,lo,up=boot_auc(y,c,seed=20260723+(0 if cohort=='GSE134662' else 1)); brow.append((cohort,eff,mp,signed_z(mp,eff),a,lo,up,len(y)))
  mz=sum(x[3] for x in brow)/np.sqrt(2); meta=2*norm.sf(abs(mz))
  for cohort,eff,mp,z,a,lo,up,n in brow: rows.append({'dropped_module':dropped,'used_module_n':len(used),'used_modules':';'.join(used),'spatial_patient_mean_enrichment':pmean,'spatial_positive_patient_n':int((ps>0).sum()),'spatial_exact_one_sided_p':pp,'cohort':cohort,'bulk_effect':eff,'bulk_mannwhitney_p':mp,'bulk_signed_z':z,'auroc':a,'auroc_ci_low':lo,'auroc_ci_high':up,'cohort_n':n,'cross_cohort_stouffer_z':mz,'cross_cohort_p':meta})
 out=pd.DataFrame(rows); out['cross_cohort_bh_fdr_across_lomo_models']=bh(out.drop_duplicates('dropped_module').cross_cohort_p).repeat(2); out.to_csv(OUT/'01_vascular_composite_leave_one_module_out.csv',index=False)

def run_thresholds():
 s=pd.read_csv(SPOT); s['composite']=np.nan; blocks=[]
 for _,sub in s.groupby(['patient','sample']):
  x=sub.copy(); x['composite']=np.column_stack([zscore(x[m+'_score']) for m in VASC]).mean(1); blocks.append(x)
 s=pd.concat(blocks,ignore_index=True); nz=s.loc[s.endothelial_score>0,'endothelial_score']; globals={'nonzero':0,'global_nonzero_q50':nz.quantile(.5),'global_nonzero_q75':nz.quantile(.75),'global_nonzero_q90':nz.quantile(.9)}; rows=[]
 for name,cut in list(globals.items())+[('within_sample_q75',np.nan)]:
  sample=[]
  for key,sub in s.groupby(['patient','sample']):
   hi=(sub.endothelial_score>0) if name=='nonzero' else (sub.endothelial_score>= (sub.loc[sub.endothelial_score>0,'endothelial_score'].quantile(.75) if name=='within_sample_q75' else cut)); sample.append({'patient':key[0],'sample':key[1],'high_fraction':hi.mean(),'composite_effect':sub.loc[hi,'composite'].mean()-sub.loc[~hi,'composite'].mean(),**{m:sub.loc[hi,m+'_score'].mean()-sub.loc[~hi,m+'_score'].mean() for m in VASC}})
  d=pd.DataFrame(sample); patient=d.groupby('patient').mean(numeric_only=True); cm,cp=signflip(patient.composite_effect)
  for outcome in ['composite_effect']+VASC:
   vals=patient[outcome]; rows.append({'threshold':name,'global_cutoff':cut,'outcome':outcome,'patient_n':len(vals),'patient_mean_effect':vals.mean(),'patient_median_effect':vals.median(),'positive_patient_n':int((vals>0).sum()),'exact_one_sided_p':signflip(vals)[1],'mean_high_fraction':d.high_fraction.mean(),'composite_primary_p':cp if outcome=='composite_effect' else np.nan})
 pd.DataFrame(rows).to_csv(OUT/'02_endothelial_high_threshold_stability.csv',index=False)

def read_expr():
 e134=pd.read_csv(E134,sep='\t',compression='gzip',index_col=0); e134=e134.apply(pd.to_numeric,errors='coerce').groupby(level=0).mean(); m134=pd.read_csv(G134)[['sample','state']].rename(columns={'state':'group'})
 raw=pd.read_csv(E215,index_col=0); sample_cols=[c for c in raw.columns if str(c).startswith('PK')]; e215=raw[sample_cols].apply(pd.to_numeric,errors='coerce').groupby(level=0).mean(); m215=pd.read_csv(G215)[['sample','group']]
 return {'GSE134662':(e134,m134,pd.read_csv(G134)),'GSE215068':(e215,m215,pd.read_csv(G215))}

def abundance(expr):
 ranks=expr.rank(axis=0,pct=True); out={}; qc=[]
 for name,genes in CELL_MARKERS.items():
  hit=[g for g in genes if g in ranks.index]; out[name]=ranks.loc[hit].mean(axis=0) if hit else np.nan; qc.append({'cell_score':name,'defined_gene_n':len(genes),'matched_gene_n':len(hit),'matched_genes':';'.join(hit),'missing_genes':';'.join([g for g in genes if g not in hit])})
 return pd.DataFrame(out),qc

def run_composition():
 rows=[]; qc=[]
 for cohort,(expr,meta,scores) in read_expr().items():
  ab,q=abundance(expr); qc += [dict(cohort=cohort,**x) for x in q]; common=[x for x in scores['sample'] if x in ab.index]; d=scores.set_index('sample').loc[common].copy(); a=ab.loc[common].copy(); y=(d['state']=='GVHD').astype(int) if cohort=='GSE134662' else (d['group']=='GVHD').astype(int); cov=np.column_stack([zscore(a[c]) for c in a.columns]); X=np.column_stack([np.ones(len(y)),y.to_numpy(),cov]);
  for outcome in OUTCOMES:
   if outcome not in d.columns: d[outcome]=add_comp(d,VASC)
   b,se,p,n,df=ols(zscore(d[outcome]),X); rows.append({'cohort':cohort,'outcome':outcome,'n':n,'gvhd_n':int(y.sum()),'comparator_n':int((1-y).sum()),'adjusted_beta_gvhd':b[1],'standard_error':se[1],'ci95_low':b[1]-t.ppf(.975,df)*se[1],'ci95_high':b[1]+t.ppf(.975,df)*se[1],'nominal_p':p[1],'covariates':';'.join(a.columns),'method':'within-sample gene-rank marker abundance adjustment'})
 out=pd.DataFrame(rows); out['bh_fdr_within_cohort']=out.groupby('cohort').nominal_p.transform(lambda x:bh(x)); out.to_csv(OUT/'03_independent_marker_abundance_adjusted_models.csv',index=False); pd.DataFrame(qc).to_csv(OUT/'04_cell_abundance_marker_coverage.csv',index=False)

def main():
 run_lomo(); run_thresholds(); run_composition(); print(pd.read_csv(OUT/'01_vascular_composite_leave_one_module_out.csv').to_string(index=False)); print(pd.read_csv(OUT/'03_independent_marker_abundance_adjusted_models.csv').to_string(index=False))
if __name__=='__main__': main()

