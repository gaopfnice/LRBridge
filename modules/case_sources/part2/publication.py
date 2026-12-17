#!/usr/bin/env python3
"""CRC Part II publication figures. No model training or new LR inference."""
import argparse, hashlib, io, json, os, shutil, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.transforms import Affine2D
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

PAT=["P1CRC","P2CRC","P5CRC"]
CL=["Collagen","Other core matrisome","Other or not in gene set"]
CL_SHORT=["Collagen","Other core ECM","Other ligands"]
PAL=["#007F86","#5268A9","#B4BBC5"]
CELL={"CAF":"#008B88","Tumor":"#D86B49","TAM":"#864FA3","CD8_T":"#2E6CAF",
      "CD4_T":"#79A4C5","Endothelial":"#E2AF51","B":"#6C9F52",
      "Epithelial":"#C5A28A","Mast":"#B96896","NK":"#82915C","Unknown":"#E2E3E2"}
DIR={"Tumor":"#C65B35","CD8_T":"#2E6CAF"}
INK="#20262D"; MUTED="#656D75"; GRID="#E4E6E8"; ZERO="#BEC4C7"; TISSUE="#E9EBEB"
METH=["CRLM_Expanded","CRLM_Known","CRLM_Predicted","CRLM_Context","CRLM_ContextExpanded",
      "LIANA_natmi","LIANA_singlecellsignalr","LIANA_cellphonedb","LIANA_consensus","Native_icellnet"]
ML=["Expanded","Known","Predicted","Context","ContextExpanded","NATMI (LIANA)","SingleCellSignalR (LIANA)","CellPhoneDB (LIANA)","LIANA consensus","ICELLNET"]
RESULT_HASH="44c423c49184cf304862bf751a0a342e007fda58f2318e32786ab854b6ec4577"
CODE_HASH="6cf0819a7283d377783669f9ccebcdc4ea04227b1c8aee682c724f0ecb5416df"

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for x in iter(lambda:f.read(1<<20),b""):h.update(x)
    return h.hexdigest()
def req(ok,msg):
    if not ok: raise ValueError(msg)
def writej(p,v):
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def tsv(x,p):
    x.to_csv(p,sep="\t",index=False,na_rep="NA",float_format="%.15g")
def read(p):
    return pd.read_csv(p,sep="\t")
def boolcol(a):
    s=a.astype(str).str.lower().str.strip()
    req(s.isin(["true","false","1","0"]).all(),"nonboolean detection")
    return s.isin(["true","1"])
def coords(d):
    x=d[["row","col"]].apply(pd.to_numeric,errors="raise").to_numpy()
    req(np.isfinite(x).all() and np.equal(x,np.rint(x)).all(),"noninteger grid")
    req((x>=0).all(),"negative grid index")
    return x.astype(int)
def same_coords(a,b):
    req(np.array_equal(coords(a),coords(b)),"coordinate/order mismatch")
def verify_archive(path,expected):
    req(sha(path)==expected,"Unexpected archive SHA256: "+str(path))
    z=zipfile.ZipFile(path)
    req(len(z.namelist())==len(set(z.namelist())),"duplicate zip member")
    m={x["member"]:x for x in json.loads(z.read("MANIFEST.json"))}
    req(set(z.namelist())==set(m)|{"MANIFEST.json"},"manifest members differ")
    for k,r in m.items():
        h=hashlib.sha256(); n=0
        with z.open(k) as f:
            for b in iter(lambda:f.read(1<<20),b""): h.update(b);n+=len(b)
        req(n==r["bytes"] and h.hexdigest()==r["sha256"],"member mismatch: "+k)
    return z

def prepare(result_zip,code_zip,out):
    d=out/"source_data"; d.mkdir(parents=True,exist_ok=False)
    with verify_archive(result_zip,RESULT_HASH) as z, verify_archive(code_zip,CODE_HASH) as c:
        files={"results/caf_tumor_lr.tsv":"A_CAF_Tumor_LR.tsv",
          "results/ligand_class_contribution.tsv":"A_original_summary.tsv",
          "results/reference_recovery_original.tsv":"C_reference_all_950.tsv",
          "results/history/frozen_panel.tsv":"C_frozen_panel.tsv",
          "results/history/literature_audit.tsv":"C_literature_audit.tsv",
          "results/spp1_spatial.tsv":"B_SPP1_spatial.tsv"}
        for p in PAT:
            for stem in ["grid","spp1_maps"]:
                files[f"results/spatial_reused/{stem}_{p}.tsv.gz"]=f"{stem}_{p}.tsv.gz"
            files[f"results/ecm_spatial/spatial_input_{p}.json"]=f"spatial_input_{p}.json"
        for k,v in files.items(): (d/v).write_bytes(z.read(k))
        for k,v in [("part2_refined/collagen_genes.tsv","NABA_COLLAGENS.tsv"),
                    ("part2_refined/audit/NABA_CORE_MATRISOME.gmt","NABA_CORE_MATRISOME.gmt"),
                    ("part2_refined/audit/NABA_CORE_MATRISOME.source.json","NABA_CORE_MATRISOME.source.json")]:
            (d/v).write_bytes(c.read(k))
        # Keep the exact sparse maps; do not reconstruct from a PDF.
        writej(out/"source_archives.json",{"results":RESULT_HASH,"code":CODE_HASH})
    validate_sources(d)
    print("Verified archives and retained source tables",flush=True)

def gene_sets(d):
    col=set(read(d/"NABA_COLLAGENS.tsv").gene)
    gmt=(d/"NABA_CORE_MATRISOME.gmt").read_text().strip().split("\t")
    req(gmt[0]=="NABA_CORE_MATRISOME","GMT name")
    core=set(gmt[2:]);req(len(col)==44 and col<=core,"gene sets differ")
    return col,core

def validate_sources(d):
    raw=read(d/"A_CAF_Tumor_LR.tsv")
    col,core=gene_sets(d)
    req(len(raw)==1832 and raw.resource.eq("Expanded").all() and raw.sender.eq("CAF").all() and raw.receiver.eq("Tumor").all(),"CAF scope")
    req(not raw.duplicated(["patient","ligand","receptor"]).any(),"duplicate CAF pairs")
    req(np.isfinite(raw.expression_product).all() and raw.expression_product.gt(0).all(),"invalid CAF scores")
    cls=np.select([raw.ligand.isin(col),raw.ligand.isin(core)],CL[:2],default=CL[2])
    req(np.array_equal(cls,raw.ligand_class),"class mapping")
    a=raw.groupby(["patient","ligand_class"],as_index=False).agg(n_lr=("expression_product","size"),score_sum=("expression_product","sum"),mean_score=("expression_product","mean"))
    a["fraction"]=a.score_sum/a.groupby("patient").score_sum.transform("sum")
    orig=read(d/"A_original_summary.tsv").query("resource=='Expanded' and sender=='CAF' and receiver=='Tumor'")
    x=a.merge(orig,on=["patient","ligand_class"],validate="one_to_one",suffixes=("_new","_old"))
    req(len(x)==len(a)==len(orig),"CAF categories missing")
    for k in ["n_lr","score_sum","mean_score","fraction"]:
        req(np.allclose(x[k+"_new"],x[k+"_old"],rtol=1e-10,atol=1e-12),"CAF mismatch "+k)
    ref=read(d/"C_reference_all_950.tsv");panel=read(d/"C_frozen_panel.tsv")
    req(len(ref)==950 and not ref.duplicated(["panel_id","patient","method"]).any(),"reference records")
    req(set(ref.method)==set(METH) and len(panel)==19 and panel.scope.eq("primary").sum()==16,"reference panel")
    req(set(read(d/"C_literature_audit.tsv").panel_id)==set(panel.panel_id),"literature audit")
    sel=ref[ref.scope.eq("primary") & ref.patient.isin(PAT)].copy()
    sel["eligible"]=sel.ligand_status.eq("PASS")&sel.receptor_status.eq("PASS")
    sel["hit"]=boolcol(sel.detected); sel["member"]=sel.in_resource.astype(str).str.lower().isin(["true","1"])
    sel["member_known"]=sel.in_resource.astype(str).str.lower().isin(["true","1","false","0"])
    e=sel[sel.method.eq("CRLM_Expanded")]
    req(len(e)==48 and e.eligible.sum()==11 and e.hit.sum()==8 and (e.eligible&e.member).sum()==8 and (e.hit&e.eligible&e.member).sum()==8,"reference totals differ")
    k=sel[sel.method.eq("CRLM_Known")].set_index(["patient","panel_id"]).hit
    req(k.sort_index().equals(e.set_index(["patient","panel_id"]).hit.sort_index()),"Known recovery differs")
    sp=read(d/"B_SPP1_spatial.tsv"); whole=sp[sp.region.eq("whole")]
    req(len(sp)==24 and len(whole)==6 and whole.status.eq("OK").all(),"SPP1 records")
    req(np.allclose(whole.effect,(whole.near_score-whole.far_score)/(whole.near_score+whole.far_score),rtol=1e-10,atol=1e-12),"effect")
    spp=ref[ref.panel_id.isin(["R17","R18"])&ref.method.eq("CRLM_Expanded")&ref.patient.isin(PAT)]
    req(len(spp)==6 and boolcol(spp.detected).all(),"SPP1 recovery")
    checks=[]
    for p,n in zip(PAT,[507684,545913,541968]):
        grid=read(d/f"grid_{p}.tsv.gz"); m=read(d/f"spp1_maps_{p}.tsv.gz")
        req(len(grid)==n and not grid.duplicated(["row","col"]).any(),"grid size")
        req(len(m)==2*n and set(m.panel_id)=={"R17","R18"},"SPP1 map size")
        req(set(grid.cell_type)<=set(CELL),"unknown original cell label")
        for panel_id in ["R17","R18"]:
            q=m[m.panel_id.eq(panel_id)]
            same_coords(q,grid)
            w=whole[(whole.patient==p)&(whole.panel_id==panel_id)].iloc[0]
            near=q.near_local.to_numpy(); far=q.far_local.to_numpy()
            req(np.array_equal(np.isfinite(near),np.isfinite(far)),"near/far masks differ")
            req(np.isfinite(near).sum()==w.n_receivers,"receiver coverage")
            req(np.allclose([np.nanmean(near),np.nanmean(far)],[w.near_score,w.far_score],rtol=1e-8,atol=1e-10),"SPP1 map mean differs")
            checks.append(dict(patient=p,panel_id=panel_id,n_bins=n,n_common=int(np.isfinite(near).sum()),n_nonzero=int((near>0).sum())))
    ao=raw.groupby(["patient","origin","ligand_class"],as_index=False).agg(n_lr=("expression_product","size"),score_sum=("expression_product","sum"))
    ao["fraction"]=ao.score_sum/ao.groupby("patient").score_sum.transform("sum")
    tsv(ao,d/"A_origin_contribution.tsv")
    tsv(a,d/"A_category_summary.tsv");tsv(pd.DataFrame(checks),d/"B_map_audit.tsv")
    return raw,a,sel,spp,sp

def raw_paths(root,d):
    paths={}
    for p in PAT:
        dd=root/"inputs"/f"{p}_HD8"
        audit=json.loads((d/f"spatial_input_{p}.json").read_text())
        h={Path(k).name:v for k,v in audit.items()}
        for name in ["counts.npz","genes.tsv","obs.tsv","provenance.json"]:
            req((dd/name).is_file() and sha(dd/name)==h[name],"raw input mismatch: "+str(dd/name))
        paths[p]=dd
    return paths

def mean_log_cp10k(X,indices,lib,chunk=32):
    req(len(indices)>0,"no measured gene")
    s=np.zeros(X.shape[0],dtype=np.float64)
    scale=np.divide(1e4,lib,out=np.zeros(len(lib),float),where=lib>0)
    for i in range(0,len(indices),chunk):
        y=X[:,indices[i:i+chunk]].astype(np.float64).multiply(scale[:,None]).tocsr()
        y.data=np.log1p(y.data)
        s+=np.asarray(y.sum(axis=1)).ravel()
    s/=len(indices);s[lib<=0]=np.nan
    return s

def expression(root,out):
    d=out/"source_data"; paths=raw_paths(root,d)
    col,core=gene_sets(d)
    measured={p:read(paths[p]/"genes.tsv").gene.astype(str).tolist() for p in PAT}
    for p,v in measured.items(): req(len(v)==len(set(v)),f"duplicate genes {p}")
    common=set.intersection(*[set(v) for v in measured.values()])
    fixed={"Collagen":sorted(col&common),"Core matrisome":sorted(core&common)}
    req(all(fixed.values()),"no common measured genes")
    # Full core includes collagen, as in the authoritative set; not added twice.
    tsv(pd.DataFrame([dict(gene_set=k,gene=g) for k,gs in fixed.items() for g in gs]),d/"A_spatial_fixed_genes.tsv")
    coverage=[]
    for p,genes in measured.items():
        for k,full in [("Collagen",col),("Core matrisome",core)]:
            coverage.append(dict(patient=p,gene_set=k,n_defined=len(full),n_measured=len(full&set(genes)),n_common=len(fixed[k])))
    tsv(pd.DataFrame(coverage),d/"A_spatial_gene_coverage.tsv")
    for p,dd in paths.items():
        grid=read(d/f"grid_{p}.tsv.gz")
        obs=read(dd/"obs.tsv"); same_coords(obs,grid)
        req(obs.cell_type.astype(str).equals(grid.cell_type.astype(str)),"cell annotations changed")
        req(obs.barcode.is_unique,"duplicate barcode")
        X=sparse.load_npz(dd/"counts.npz").tocsr()
        genes=measured[p];req(X.shape==(len(grid),len(genes)),"raw dimensions")
        req(np.isfinite(X.data).all() and (X.data>=0).all() and np.allclose(X.data,np.rint(X.data),rtol=0,atol=1e-6),"raw counts required")
        lib=np.asarray(X.sum(axis=1,dtype=np.float64)).ravel()
        idx={g:i for i,g in enumerate(genes)}
        f=grid.copy(); f["valid_library"]=lib>0
        for k,gs in fixed.items():
            f["collagen_expr" if k=="Collagen" else "core_expr"]=mean_log_cp10k(X,[idx[g] for g in gs],lib)
        del X
        tsv(f,d/f"A_gene_maps_{p}.tsv.gz")
        print("Gene-set expression complete",p,flush=True)
    raw_paths(root,d) # reverify after read
    writej(out/"expression_protocol.json",{"raw_hashes":{p:json.loads((d/f"spatial_input_{p}.json").read_text()) for p in PAT},"map_sha256":{p:sha(d/f"A_gene_maps_{p}.tsv.gz") for p in PAT},"normalization":"mean of per-gene log1p(CP10K), using all measured genes in library size",
        "same_gene_sets_across_patients":True,"zero_library":"NA","genes":{k:len(v) for k,v in fixed.items()},
        "not_communication_score":True})

def configure():
    # Project-local OFL font assets; shared environments and system fonts remain unchanged.
    for asset in sorted((Path(__file__).resolve().parent / "font_assets").rglob("LiberationSans-*.ttf")):
        font_manager.fontManager.addfont(str(asset))
    fonts={f.name for f in font_manager.fontManager.ttflist}
    requested=os.environ.get("CRC_FIGURE_FONT","Arial")
    font=next((f for f in [requested,"Liberation Sans","DejaVu Sans"] if f in fonts),"DejaVu Sans")
    plt.rcParams.update({"font.family":font,"font.size":7,"axes.titlesize":7.5,"axes.labelsize":7,
        "xtick.labelsize":6.5,"ytick.labelsize":6.5,"pdf.fonttype":42,"ps.fonttype":42,
        "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.55,"xtick.major.width":.55,"ytick.major.width":.55,
        "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"figure.facecolor":"white"})
    return font

def panel(ax,letter,title):
    ax.set_title(title,loc="left",fontweight="normal",pad=4)
    ax.text(-.015,1.035,letter,transform=ax.transAxes,ha="right",va="bottom",fontsize=9,fontweight="bold")
def page(title,h=222):
    f=plt.figure(figsize=(180/25.4,h/25.4),facecolor="white")
    f.text(.055,.968,title,ha="left",va="top",fontsize=11,fontweight="bold")
    return f
def foot(f,s):
    f.text(.055,.018,s,ha="left",va="bottom",fontsize=6.4,color=MUTED,linespacing=1.25)
def clean_axis(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(length=2)
def grid_array(grid,value,fill=np.nan):
    rc=coords(grid); a=np.full((rc[:,0].max()+1,rc[:,1].max()+1),fill,float)
    a[rc[:,0],rc[:,1]]=value
    return a
def load_registration(cfg,p,grid):
    # Affine pixel -> physical grid coordinates in micrometres.
    # No automatic image guesses. Only accept independently reviewed registration.
    if cfg is None or p not in cfg:return None
    from PIL import Image
    r=cfg[p]
    req(r.get("reviewed") is True and r.get("source") and r.get("coordinate_frame")=="grid_col_row_um","H&E registration not audited")
    img=Path(r["path"]);req(img.is_file() and sha(img)==r["sha256"],"H&E hash")
    a=np.asarray(r["pixel_to_um"],float);req(a.shape==(3,3) and np.allclose(a[2],[0,0,1]) and abs(np.linalg.det(a[:2,:2]))>1e-12,"invalid affine")
    pts=np.asarray(r["landmarks_pixel"],float); dst=np.asarray(r["landmarks_um"],float)
    req(len(pts)>=6 and pts.shape==dst.shape and pts.shape[1]==2,"registration landmarks")
    req(r.get("landmarks_independent") is True,"registration requires independent landmarks")
    pred=np.c_[pts,np.ones(len(pts))]@a.T; err=np.linalg.norm(pred[:,:2]-dst,axis=1)
    req(np.linalg.matrix_rank(np.c_[pts,np.ones(len(pts))])==3,"collinear landmarks")
    req(np.max(err)<=16,"registration residual exceeds 2 bins")
    im=np.asarray(Image.open(img).convert("RGB"))
    req(((pts>=0)&(pts<np.array([im.shape[1],im.shape[0]]))).all(),"landmark outside image")
    return im,a,float(np.max(err))
def im_grid(ax,arr,cmap,norm=None,alpha=1):
    ax.imshow(np.ma.masked_invalid(arr),cmap=cmap,norm=norm,interpolation="nearest",
        origin="upper",extent=(-4,(arr.shape[1]-.5)*8,(arr.shape[0]-.5)*8,-4),alpha=alpha,rasterized=True)
def bounds(grid,roi=None):
    if roi is not None:
        r,c=roi; return (c*8-4,(c+100)*8-4,(r+100)*8-4,r*8-4)
    rc=coords(grid); return (rc[:,1].min()*8-12,rc[:,1].max()*8+12,rc[:,0].max()*8+12,rc[:,0].min()*8-12)
def setup_map(ax,grid,roi=None,scale=500,reg=None):
    x0,x1,y1,y0=bounds(grid,roi)
    if reg is not None:
        img,a,_=reg
        ax.imshow(img,origin="upper",extent=(-.5,img.shape[1]-.5,img.shape[0]-.5,-.5),
          transform=Affine2D(a)+ax.transData,interpolation="nearest",rasterized=True)
    else:
        im_grid(ax,grid_array(grid,np.ones(len(grid))),colors.ListedColormap([TISSUE]),colors.Normalize(0,1))
    ax.set(xlim=(x0,x1),ylim=(y1,y0),aspect="equal")
    ax.set_axis_off()
    # Physical scale bar, not data-dependent screen length.
    xx=x0+.05*(x1-x0); yy=y1-.045*(y1-y0)
    ax.plot([xx,xx+scale],[yy,yy],color=INK,lw=1.15,solid_capstyle="butt",zorder=9)
    ax.text(xx+scale/2,yy-.017*(y1-y0),f"{scale} µm",fontsize=5.2,ha="center",va="bottom",zorder=10,
            bbox=dict(facecolor="white",alpha=.82,edgecolor="none",pad=.4))
def cellmap(ax,g,focus,reg=None):
    setup_map(ax,g,reg=reg)
    v=np.full(len(g),np.nan)
    for i,k in enumerate(focus):v[g.cell_type.eq(k)]=i
    im_grid(ax,grid_array(g,v),colors.ListedColormap([CELL[x] for x in focus]),colors.BoundaryNorm(np.arange(len(focus)+1)-.5,len(focus)))
def cmap_seq(color):
    return colors.LinearSegmentedColormap.from_list("science",["#E09B3C","#D8653B",color,"#342052"])
def vmax_shared(vals):
    x=np.concatenate([np.asarray(v)[np.isfinite(v)&(np.asarray(v)>0)] for v in vals])
    return max(float(np.quantile(x,.99)),np.finfo(float).tiny) if len(x) else 1.
def map_value(ax,g,v,norm,cmap,roi=None,rect=None,context=None,reg=None):
    setup_map(ax,g,roi,scale=200 if roi else 500,reg=reg)
    v=np.asarray(v,float)
    # distinguish eligible measured zero from unmeasured/inapplicable tissue
    im_grid(ax,grid_array(g,np.where(np.isfinite(v)&(v==0),1,np.nan)),colors.ListedColormap([ZERO]),colors.Normalize(0,1))
    if context:
        labels=np.full(len(g),np.nan)
        for i,k in enumerate(context):labels[g.cell_type.eq(k)]=i
        im_grid(ax,grid_array(g,labels),colors.ListedColormap([CELL[x] for x in context]),colors.BoundaryNorm(np.arange(len(context)+1)-.5,len(context)),alpha=.36)
    im_grid(ax,grid_array(g,np.where(v>0,v,np.nan)),cmap,norm)
    if rect:
        r,c=rect
        ax.add_patch(Rectangle((c*8-4,r*8-4),800,800,fill=False,edgecolor=INK,lw=.65,ls="--"))
def colorbar(f,ax,norm,cmap,label):
    cb=f.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=ax,orientation="horizontal",extend="max")
    cb.outline.set_linewidth(.4);cb.ax.tick_params(labelsize=5.5,length=2)
    cb.set_label(label,fontsize=6,labelpad=2)
def roi_rule(g,values):
    # Deterministic disjoint 800-µm tiles, selected for illustrative positive-score density.
    # All sections remain displayed, and no statistics are derived from these crops.
    x=coords(g); ok=np.isfinite(values)&(np.asarray(values)>0)
    if not ok.any():return None
    q=pd.DataFrame({"r":x[ok,0]//100,"c":x[ok,1]//100}).value_counts().rename("n").reset_index()
    q=q.sort_values(["n","r","c"],ascending=[False,True,True])
    return int(q.iloc[0].r*100),int(q.iloc[0].c*100)

def network(ax,raw):
    # Fixed descriptive selection: six relations present in all three patients,
    # ranked by median contribution to total CAF→Tumor score.
    x=raw[raw.patient.isin(PAT)].copy()
    x["fraction"]=x.expression_product/x.groupby("patient").expression_product.transform("sum")
    q=x.groupby(["ligand","receptor","origin"],as_index=False).agg(n=("patient","nunique"),fraction=("fraction","median"))
    q=q[q.n==3].sort_values(["fraction","ligand","receptor","origin"],ascending=[False,True,True,True]).head(6)
    req(len(q)>0,"no common network edges")
    left=list(dict.fromkeys(q.ligand));right=list(dict.fromkeys(q.receptor))
    yl={v:y for v,y in zip(left,np.linspace(.80,.12,len(left)))};yr={v:y for v,y in zip(right,np.linspace(.80,.12,len(right)))}
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    for r in q.itertuples():
        x0,y0=.31,yl[r.ligand];x1,y1=.69,yr[r.receptor]
        path=MPath([(x0,y0),(.46,y0),(.54,y1),(x1,y1)],[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4])
        clr="#C17B27" if r.origin=="Predicted" else "#267F83"
        ax.add_patch(PathPatch(path,fc="none",ec=clr,lw=.8+3*r.fraction/q.fraction.max(),ls="--" if r.origin=="Predicted" else "-",alpha=.85))
    for n,y in yl.items():
        ax.text(.27,y,n,ha="right",va="center",fontsize=6.6);ax.plot(.30,y,"o",ms=3.2,color=PAL[0])
    for n,y in yr.items():
        ax.text(.73,y,n,ha="left",va="center",fontsize=6.6);ax.plot(.70,y,"o",ms=3.2,color=DIR["Tumor"])
    ax.text(.29,.93,"Ligand",ha="right",fontsize=6,color=MUTED)
    ax.text(.71,.93,"Receptor",ha="left",fontsize=6,color=MUTED)
    return q

def ecdf(ax,raw,p):
    x=raw[raw.patient.eq(p)]
    for k,c in zip(CL,PAL):
        v=np.sort(x.loc[x.ligand_class.eq(k),"expression_product"].to_numpy())
        if len(v):ax.step(np.r_[0,v],np.r_[0,np.arange(1,len(v)+1)/len(v)],where="post",color=c,lw=1.15)
    ax.set(xlim=(0,None),ylim=(0,1.01),title=p[:2]);ax.set_xscale("symlog",linthresh=.1)
    ax.set_yticks([0,.5,1]);ax.grid(axis="y",color=GRID,lw=.45)
    clean_axis(ax)

def flow(ax,sel):
    e=sel[sel.method.eq("CRLM_Expanded")]
    total=len(e); eligible=int(e.eligible.sum()); hit=int((e.hit&e.eligible).sum())
    ineligible=total-eligible; missing=eligible-hit
    req(int((e.eligible&~e.member).sum())==missing and not (e.hit&~e.eligible).any(),"unexpected flow categories")
    # Widths encode the measured counts.
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    # layout, with 1 observation = .014 vertical units
    def node(x,y,n,color):
        ax.add_patch(Rectangle((x,y),.035,n*.014,fc=color,ec="none"));return y,y+n*.014
    def ribbon(x0,y0,x1,y1,n,c):
        h=n*.014
        v=[(x0,y0),(x0+.18,y0),(x1-.18,y1),(x1,y1),
           (x1,y1+h),(x1-.18,y1+h),(x0+.18,y0+h),(x0,y0+h),(x0,y0)]
        codes=[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4,MPath.LINETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4,MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(v,codes),fc=c,ec="none",alpha=.42))
    a=.07;b=.48;c=.83;y=.16
    elig=.70; fail=.10; rec=.79; miss=.61
    ribbon(a+.035,y+ineligible*.014,b,elig,eligible,PAL[0]);ribbon(a+.035,y,b,fail,ineligible,ZERO)
    ribbon(b+.035,elig+missing*.014,c,rec,hit,PAL[0]);ribbon(b+.035,elig,c,miss,missing,"#CB8B36")
    node(a,y,total,"#778CA2");node(b,elig,eligible,PAL[0]);node(b,fail,ineligible,ZERO)
    node(c,rec,hit,PAL[0]);node(c,miss,missing,"#CB8B36")
    ax.text(a,.88,f"Fixed panel\n{total} observations",ha="left",fontsize=7)
    ax.text(b,.89,f"Expression-eligible\n{eligible}",ha="left",fontsize=7)
    ax.text(b,.07,f"Expression-ineligible: {ineligible}",ha="left",va="top",fontsize=6.4)
    ax.text(c,rec+.13,f"Recovered: {hit}",ha="left",fontsize=6.5)
    ax.text(c,miss-.025,f"Not in database: {missing}",ha="center",va="top",fontsize=6.3)

def status_matrix(ax,sel):
    e=sel[sel.method.eq("CRLM_Expanded")].copy()
    ids=sorted(e.panel_id.unique())
    e["category"]=np.select([e.hit,e.eligible&~e.member], [2,1],default=0)
    piv=e.pivot(index="panel_id",columns="patient",values="category").reindex(index=ids,columns=PAT)
    names=e.drop_duplicates("panel_id").set_index("panel_id")
    # A compact categorical evidence matrix; not a quantitative heatmap.
    ax.imshow(piv,cmap=colors.ListedColormap([ZERO,"#CB8B36",PAL[0]]),vmin=0,vmax=2,aspect="auto",interpolation="nearest")
    labels=[f"{names.loc[i,'ligand']}–{names.loc[i,'receptor']}  |  {names.loc[i,'sender']}→{names.loc[i,'receiver']}" for i in ids]
    ax.set(xticks=range(3),xticklabels=[p[:2] for p in PAT],yticks=range(len(ids)),yticklabels=labels)
    ax.tick_params(length=0,labelsize=5.7)
    for sp in ax.spines.values():sp.set_visible(False)
    for i in range(len(ids)+1):ax.axhline(i-.5,color="white",lw=.65)
    for j in range(4):ax.axvline(j-.5,color="white",lw=.65)

def plot(out,registration=None,preview_only=False):
    d=out/"source_data"
    raw,a,sel,spp,sp=validate_sources(d)
    font=configure(); regs=json.loads(Path(registration).read_text()) if registration else None
    grids={p:read(d/f"grid_{p}.tsv.gz") for p in PAT}
    maps={}
    for p in PAT:
        m=read(d/f"spp1_maps_{p}.tsv.gz")
        maps[p]={k:m[m.panel_id.eq(k)].reset_index(drop=True) for k in ["R17","R18"]}
    expression_maps={}
    if not preview_only:
        for p in PAT:
            expression_maps[p]=read(d/f"A_gene_maps_{p}.tsv.gz")
            same_coords(grids[p],expression_maps[p])
    he={p:load_registration(regs,p,grids[p]) for p in PAT}
    figindex=[];roirows=[]
    # All new official pages are written into one PDF only.
    name="CRC_PART2_PUBLICATION_FIGURES.pdf" if not preview_only else "SMOKE_TEST_ONLY.pdf"
    cmap=cmap_seq("#AC4979")
    with PdfPages(out/name,metadata={"Title":"CRC Part II | Biological relevance of inferred communication"}) as pdf:
        if not preview_only:
            f=page("CAF-mediated extracellular matrix communication",236)
            gs=f.add_gridspec(4,6,left=.15,right=.91,bottom=.15,top=.91,hspace=.39,wspace=.32,height_ratios=[1,1,1,1.15])
            norms={}
            for i,k in enumerate(["collagen_expr","core_expr"]):
                norms[k]=colors.Normalize(0,vmax_shared([expression_maps[p][k].to_numpy() for p in PAT]),clip=True)
            for i,p in enumerate(PAT):
                g=grids[p]
                ax=f.add_subplot(gs[0,2*i:2*i+2]);cellmap(ax,g,["CAF","Tumor"],he[p]);ax.set_title(p[:2],fontweight="bold",fontsize=8)
                if i==0:
                    pos=gs[0,0:2].get_position(f)
                    f.text(.035,(pos.y0+pos.y1)/2,"a",fontweight="bold",fontsize=9,va="center")
                    f.text(.055,(pos.y0+pos.y1)/2,"CAF /\nTumor",fontsize=7,va="center")
                for j,k in enumerate(["collagen_expr","core_expr"],1):
                    ax=f.add_subplot(gs[j,2*i:2*i+2]);map_value(ax,g,expression_maps[p][k],norms[k],cmap)
                    if i==0:
                        pos=gs[j,0:2].get_position(f)
                        f.text(.035,(pos.y0+pos.y1)/2,"bc"[j-1],fontweight="bold",fontsize=9,va="center")
                        f.text(.055,(pos.y0+pos.y1)/2,["Collagen\nexpression","Core ECM\nexpression"][j-1],fontsize=7,va="center")
                    val=a[(a.patient==p)&(a.ligand_class==CL[0])].fraction.iloc[0]
                    core=a[(a.patient==p)&a.ligand_class.isin(CL[:2])].fraction.sum()
                    ax.set_title(f"{p[:2]} | {val if j==1 else core:.1%} score share",fontsize=6.5)
            # Explicit color scales at the bottom of map rows, placed using gridspec bounds.
            for row,k in [(1,"collagen_expr"),(2,"core_expr")]:
                pos=gs[row,4:6].get_position(f)
                cbax=f.add_axes([.918,pos.y0+.15*pos.height,.009,.7*pos.height])
                cb=f.colorbar(plt.cm.ScalarMappable(norm=norms[k],cmap=cmap),cax=cbax,extend="max")
                cb.outline.set_linewidth(.4);cb.ax.tick_params(labelsize=5.4,length=2)
                cb.set_label("Mean log1p(CP10K)",fontsize=5.5,labelpad=1)
            ax=f.add_subplot(gs[3,:3]);panel(ax,"d","CAF ligand–receptor network")
            edges=network(ax,raw);tsv(edges,d/"A_network_display_edges.tsv")
            # Three equally sized ECDFs in a nested grid.
            sub=gs[3,3:].subgridspec(1,3,wspace=.40)
            for i,p in enumerate(PAT):
                ax=f.add_subplot(sub[0,i]);ecdf(ax,raw,p)
                if i==0:
                    ax.text(-.20,1.08,"e",transform=ax.transAxes,fontsize=9,fontweight="bold")
                    ax.set_ylabel("ECDF")
                if i==1:ax.set_xlabel("L–R score")
                if i>0:ax.set_yticklabels([])
            f.legend(handles=[Line2D([],[],color=CELL[k],marker="s",ls="",label=k) for k in ["CAF","Tumor"]]+
                [Line2D([],[],color=c,label=k) for c,k in zip(PAL,CL_SHORT)]+
                [Line2D([],[],color="#267F83",label="Known edge"),Line2D([],[],color="#C17B27",ls="--",label="Predicted edge")],
                loc="lower center",bbox_to_anchor=(.5,.075),ncol=4,frameon=False,fontsize=6.5)
            ao=read(d/"A_origin_contribution.tsv")
            pred=ao[ao.origin.eq("Predicted")].groupby("patient").fraction.sum()
            f.text(.055,.048,"Predicted score share: "+"   ·   ".join(f"{p[:2]} {pred.loc[p]:.1%}" for p in PAT),fontsize=6.6,color=INK)
            foot(f,"Spatial maps: gene-set expression, not L–R communication. Shared measured genes and shared scale per row.\nNetwork: six shared high-contribution relations; widths encode median score share; predictions are unvalidated.")
            pdf.savefig(f,dpi=600);plt.close(f);figindex.append(("A","CAF/ECM tissue, expression and communication"))
        # Figure B: show ALL patients and both directions; individual maps retain NA and zeros.
        f=page("SPP1–CD44 | spatial organization and neighborhood scores",232)
        gs=f.add_gridspec(5,3,left=.185,right=.96,bottom=.12,top=.92,hspace=.18,wspace=.12)
        specs=[("R17","ligand_expr","SPP1 in TAM"),
               ("R17","receptor_expr","CD44 in tumor"),
               ("R17","near_local","TAM → Tumor"),
               ("R18","receptor_expr","CD44 in CD8 T"),
               ("R18","near_local","TAM → CD8 T")]
        scalevals={}
        for k,v,label in specs:
            group="near_local" if v=="near_local" else v
            if group not in scalevals:
                if v in ["near_local","receptor_expr"]:
                    vs=[maps[p][k0][v].to_numpy() for p in PAT for k0 in ["R17","R18"]]
                else:vs=[maps[p][k][v].to_numpy() for p in PAT]
                scalevals[group]=colors.Normalize(0,vmax_shared(vs),clip=True)
        for j,(k,v,label) in enumerate(specs):
            for i,p in enumerate(PAT):
                g=grids[p];m=maps[p][k];value=m[v].to_numpy()
                ax=f.add_subplot(gs[j,i])
                rr=roi_rule(g,value) if v=="near_local" else None
                if v=="near_local":roirows.append(dict(patient=p,panel_id=k,roi_row=rr[0] if rr else np.nan,roi_col=rr[1] if rr else np.nan,rule="tile with most positive bins; tie row then col",tile_um=800))
                map_value(ax,g,value,scalevals[v],cmap,rect=rr)
                if i==0:
                    pos=gs[j,0].get_position(f)
                    rowlabel={"SPP1 in TAM":"SPP1\nin TAM","CD44 in tumor":"CD44\nin tumor","TAM → Tumor":"TAM →\nTumor","CD44 in CD8 T":"CD44\nin CD8 T","TAM → CD8 T":"TAM →\nCD8 T"}[label]
                    f.text(.045,(pos.y0+pos.y1)/2,chr(97+j),fontweight="bold",fontsize=9,va="center")
                    f.text(.069,(pos.y0+pos.y1)/2,rowlabel,fontsize=7,va="center")
                if j==0:ax.set_title(p[:2],fontweight="bold",fontsize=8)
                if v=="near_local":
                    ax.text(.99,.98,f"{(value>0).sum():,} positive",transform=ax.transAxes,ha="right",va="top",fontsize=5.9,
                            bbox=dict(fc="white",ec="none",alpha=.88,pad=1))
        for i,(k,lab) in enumerate([("ligand_expr","SPP1 expression"),("receptor_expr","CD44 expression"),("near_local","Near score")]):
            ca=f.add_axes([.10+i*.30,.085,.23,.008]);colorbar(f,ca,scalevals[k],cmap,lab)
        foot(f,"Expression: log1p(CP10K); local near score from frozen analysis. Gray = tissue / measured zero (darker).\nAll panels use identical row-specific scales; top 1% of positive values clipped for display only. Boxes identify illustrative 800 µm tiles.")
        pdf.savefig(f,dpi=600);plt.close(f);figindex.append(("B1","SPP1 and CD44 tissue maps; both communication directions"))
        f=page("SPP1–CD44 | local detail and patient heterogeneity",194)
        gs=f.add_gridspec(3,6,left=.17,right=.96,bottom=.16,top=.90,wspace=.48,hspace=.32,height_ratios=[1,1,.82])
        for j,k in enumerate(["R17","R18"]):
            for i,p in enumerate(PAT):
                ax=f.add_subplot(gs[j,2*i:2*i+2]);g=grids[p];v=maps[p][k].near_local.to_numpy();rr=roi_rule(g,v)
                context=["TAM","Tumor" if k=="R17" else "CD8_T"]
                if rr is not None:map_value(ax,g,v,scalevals["near_local"],cmap,roi=rr,context=context,reg=he[p])
                else:map_value(ax,g,v,scalevals["near_local"],cmap,context=context,reg=he[p])
                if j==0:ax.set_title(p[:2],fontsize=8,fontweight="bold")
                if i==0:
                    pos=gs[j,:].get_position(f)
                    f.text(.045,(pos.y0+pos.y1)/2,"ab"[j],fontweight="bold",fontsize=9,va="center")
                    f.text(.065,(pos.y0+pos.y1)/2,("Tumor" if k=="R17" else "CD8 T")+"\nreceiver",fontsize=7,va="center")
        ax=f.add_subplot(gs[2,:3]);panel(ax,"c","Within-direction ranking")
        for rec,clr in DIR.items():
            q=spp[spp.receiver.eq(rec)].set_index("patient").reindex(PAT)
            ax.plot(range(3),q.rank_fraction,marker="o",ms=3.3,lw=1.05,color=clr,label=rec)
            for i,r in enumerate(q.itertuples()):ax.annotate(f"{int(r.rank)}/{int(r.n_rank)}",(i,r.rank_fraction),xytext=(0,5 if rec=="Tumor" else -8),textcoords="offset points",ha="center",fontsize=5.8)
        ax.set(xticks=range(3),xticklabels=[p[:2] for p in PAT],ylim=(.68,-.06),xlim=(-.15,2.22),ylabel="Rank / scored L–R");ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis="y",color=GRID,lw=.5)
        ax=f.add_subplot(gs[2,3:]);panel(ax,"d","Whole-section spatial effect")
        for rec,clr in DIR.items():
            q=sp[sp.receiver.eq(rec)&sp.region.eq("whole")].set_index("patient").reindex(PAT)
            ax.plot(range(3),q.effect,marker="o",ms=3.3,lw=1.05,color=clr,label=rec)
        ax.axhline(0,lw=.6,color=MUTED,ls="--");ax.set(xticks=range(3),xticklabels=[p[:2] for p in PAT],ylabel="(Near − far) / (Near + far)")
        ax.legend(frameon=False,fontsize=6,loc="lower left");ax.grid(axis="y",color=GRID,lw=.5)
        f.legend(handles=[Line2D([],[],marker="s",ls="",color=colors.to_rgba(CELL[k],.5),label=k.replace("_"," ")) for k in ["TAM","Tumor","CD8_T"]],loc="lower center",bbox_to_anchor=(.5,.065),frameon=False,ncol=3,fontsize=6.5,title="Cell-type context (translucent)",title_fontsize=6)
        foot(f,"Insets: fixed positive-bin tile rule, for display only. Near-score color scale is identical to B1.\nBoth directions detected in all patients; effects heterogeneous. Links compare patients, not time.")
        pdf.savefig(f,dpi=600);plt.close(f);figindex.append(("B2","SPP1–CD44 detail, ranks and patient heterogeneity"))
        tsv(pd.DataFrame(roirows),d/"B_display_roi.tsv")
        # Figure C: data flow plus reference-level recovery and method counts.
        f=page("Observability of established CRC communication",200)
        gs=f.add_gridspec(2,2,left=.08,right=.94,bottom=.12,top=.915,height_ratios=[.85,1.15],width_ratios=[1.3,1],hspace=.37,wspace=.48)
        ax=f.add_subplot(gs[0,:]);panel(ax,"a","Fixed literature panel and expression eligibility");flow(ax,sel)
        ax=f.add_subplot(gs[1,0]);panel(ax,"b","Reference-level recovery")
        pos=ax.get_position();ax.set_position([pos.x0+.165,pos.y0,pos.width-.165,pos.height]);status_matrix(ax,sel)
        ax=f.add_subplot(gs[1,1]);panel(ax,"c","Recovery by method")
        q=sel.groupby(["method","patient"]).hit.sum().unstack().reindex(index=METH,columns=PAT)
        for i,p in enumerate(PAT):
            ax.scatter(q[p],np.arange(len(q))+(i-1)*.20,s=14,marker=["o","s","^"][i],color=["#007F86","#5268A9","#CC7A37"][i],label=p[:2],zorder=3)
        ax.set(yticks=np.arange(len(q)),yticklabels=ML,xlim=(-.25,16.3),xticks=[0,4,8,12,16],xlabel="Detected primary directions / 16")
        ax.invert_yaxis();ax.grid(axis="x",color=GRID,lw=.5);ax.tick_params(axis="y",labelsize=5.8)
        ax.legend(frameon=False,loc="lower right",fontsize=6)
        f.legend(handles=[Line2D([],[],marker="s",ls="",color=c,label=l) for c,l in [(PAL[0],"Recovered"),("#CB8B36","Eligible; not in resource"),(ZERO,"Expression-ineligible")]],loc="lower left",bbox_to_anchor=(.065,.065),frameon=False,fontsize=6,ncol=3)
        foot(f,"48 fixed observations: 8/48 recovered; 8/11 conditional on expression; 8/8 conditional on expression and membership.\nThese are descriptive recovery fractions, not accuracy. Known and Expanded recover the same observations; HGF Methods pending.")
        pdf.savefig(f,dpi=600);plt.close(f);figindex.append(("C","Literature reference observability and recovery"))
    tsv(pd.DataFrame([dict(page=i+1,figure=x[0],title=x[1]) for i,x in enumerate(figindex)]),out/"figure_index.tsv")
    writej(out/"render_protocol.json",{"font":font,"font_reason":"default publication sans-serif; CRC_FIGURE_FONT can override","he_registration":{p:("REGISTERED" if he[p] is not None else "NOT_USED_UNVERIFIED") for p in PAT},"pages":len(figindex),"preview_only":preview_only,
        "near_display_cap":scalevals["near_local"].vmax,"same_near_cap_all_six":True,"no_smoothing":True})
    return name

def finish(out,name):
    from pypdf import PdfReader
    pdf=out/name
    req(name=="CRC_PART2_PUBLICATION_FIGURES.pdf","smoke output not formal")
    req(len(PdfReader(str(pdf)).pages)==4,"page count")
    req((out/"expression_protocol.json").exists(),"missing expression stage")
    d=out/"source_data"; ep=json.loads((out/"expression_protocol.json").read_text())
    req(ep.get("same_gene_sets_across_patients") is True and ep.get("not_communication_score") is True,"expression protocol")
    for p in PAT:
        path=d/f"A_gene_maps_{p}.tsv.gz"
        req(sha(path)==ep["map_sha256"][p],"gene map hash changed")
        m=read(path);g=read(d/f"grid_{p}.tsv.gz");same_coords(m,g)
        req(m.cell_type.astype(str).equals(g.cell_type.astype(str)),"gene map labels changed")
        valid=boolcol(m.valid_library)
        for k in ["collagen_expr","core_expr"]:
            v=m[k].to_numpy()
            req(np.array_equal(np.isfinite(v),valid.to_numpy()) and (v[valid]>=0).all(),"invalid expression/NA semantics")
    validate_sources(d)
    hashes={str(f.relative_to(out)):sha(f) for f in sorted(out.rglob("*")) if f.is_file() and f.name not in {"FINAL_MANIFEST.json","VISUAL_ACCEPTANCE.json","VALIDATION.json","CLEANUP_DONE.json"}}
    writej(out/"FINAL_MANIFEST.json",hashes)
    writej(out/"VALIDATION.json",{"status":"PASS_COMPUTATION","visual_acceptance":"REQUIRED","pdf_sha256":sha(pdf),"pages":4,"source_records":950,"spatial_bins":1595565})
def main():
    a=argparse.ArgumentParser();a.add_argument("--stage",choices=["prepare","expression","plot","validate","smoke"],required=True)
    a.add_argument("--base",type=Path);a.add_argument("--out",type=Path,required=True);a.add_argument("--results",type=Path);a.add_argument("--code",type=Path)
    a.add_argument("--registration",type=Path)
    args=a.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    if args.stage=="prepare":prepare(args.results,args.code,out)
    elif args.stage=="expression":expression(args.base,out)
    elif args.stage in ["plot","smoke"]:plot(out,args.registration,args.stage=="smoke")
    else:finish(out,"CRC_PART2_PUBLICATION_FIGURES.pdf")
if __name__=="__main__":main()
