import argparse, re, html, random, time, math, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, cohen_kappa_score, roc_auc_score, confusion_matrix, silhouette_score
from sklearn.manifold import TSNE
from scipy.stats import t, rankdata
import matplotlib.pyplot as plt

CUES = ['Suspense Level','Crime Investigation','World-Building','Emotional Tone','Fear and Violence','Character Relationship','Science Innovation','Historical Context','Conflict Intensity','Travel Setting']
LEX = [s.split(', ') for s in ['danger, pursuit, threat, hidden, tension, escape, mystery, suspense, secret, uncertainty, anticipation, conspiracy, chase, trap, betrayal, suspicion, revelation, survival, disappearance, ambush','detective, evidence, suspect, murder, police, investigation, criminal, witness, clue, victim, forensic, interrogation, arrest, robbery, homicide, confession, culprit, prosecutor, alibi, surveillance, kidnapping, crime scene, offender, case file','kingdom, realm, tribe, magic, empire, civilization, mythology, sorcery, wizard, dragon, prophecy, enchanted, mythical, supernatural, legend, ritual, deity, fortress, ancient world, magical power, imaginary land, mythical creature','grief, love, anger, joy, sadness, distress, happiness, sorrow, hope, despair, guilt, regret, loneliness, compassion, sympathy, anxiety, jealousy, affection, frustration, excitement, disappointment, emotional turmoil, resentment','fear, blood, attack, nightmare, death, violence, terror, horror, scream, monster, darkness, haunting, ghost, torture, brutality, panic, cruelty, corpse, dreadful, disturbing, frightening, possession, slaughter, trauma, bloodshed','family, friend, lover, brother, mother, relationship, father, sister, marriage, friendship, romance, partner, husband, wife, companion, sibling, loyalty, betrayal, intimacy, attachment, separation, reunion, affection, kinship','experiment, technology, clone, laboratory, device, engineered, invention, robot, spacecraft, artificial intelligence, simulation, genetics, mutation, discovery, scientist, research, innovation, futuristic, quantum, algorithm, cybernetic, biotechnology, alien, space exploration, automation, time travel','war, century, empire, historical, dynasty, revolution, ancient, medieval, colonial, monarchy, emperor, kingdom, heritage, tradition, civilization, rebellion, conquest, occupation, independence, historical event, political reform, archaeology, cultural heritage','battle, struggle, fight, rivalry, confrontation, threat, conflict, dispute, resistance, aggression, opposition, competition, warfare, rebellion, revenge, hostility, tension, betrayal, combat, disagreement, crisis, power struggle','journey, road, voyage, migration, destination, expedition, adventure, exploration, traveler, tourism, landscape, route, pilgrimage, navigation, wilderness, foreign land, transportation, discovery, border, departure, arrival']]
MODELS={'XLNet':'xlnet/xlnet-base-cased','Longformer':'allenai/longformer-base-4096','RoBERTa':'FacebookAI/roberta-base','DeBERTa':'microsoft/deberta-v3-base','NSCL-GenreNet':'microsoft/deberta-v3-base'}
VARIANTS=['full','no_cues','no_consistency','no_contrastive_module','no_contrastive_loss','no_fusion','semantic_only']
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def seed():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)

def clean(s):
    s=html.unescape(str(s)).lower(); s=re.sub(r'<[^>]+>|https?://\S+',' ',s)
    return re.sub(r'\s+',' ',re.sub(r'[^\w\s.,!?;:\-\'\"]',' ',s)).strip()

def pool(h,m):
    return (h*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True).clamp_min(1)

@torch.no_grad()
def cue_features(texts,lex,length):
    tok=AutoTokenizer.from_pretrained(MODELS['DeBERTa']); enc=AutoModel.from_pretrained(MODELS['DeBERTa']).to(DEVICE).eval()
    def embed(ss):
        out=[]
        for i in range(0,len(ss),16):
            x=tok(ss[i:i+16],padding=True,truncation=True,max_length=length,return_tensors='pt').to(DEVICE)
            out.append(F.normalize(pool(enc(**x).last_hidden_state,x.attention_mask),dim=-1).cpu())
        return torch.cat(out)
    refs=torch.stack([F.normalize(embed(g).mean(0),dim=0) for g in lex]); sem=((embed(texts)@refs.T+1)/2).clamp(0,1).numpy()
    raw=np.array([[sum(len(re.findall(r'(?<!\w)'+re.escape(w)+r'(?!\w)',s)) for w in g)/max(1,len(s.split())) for g in lex] for s in texts],dtype=np.float32)
    del enc
    return raw,sem

class Records(Dataset):
    def __init__(self,texts,y,cues,tok,ids,length):
        self.texts=texts; self.y=y; self.cues=cues; self.tok=tok; self.ids=np.asarray(ids); self.length=length
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        j=self.ids[i]; return self.texts[j],self.y[j],self.cues[j],j
    def collate(self,rows):
        s,y,c,j=zip(*rows); x=self.tok(list(s),padding=True,truncation=True,max_length=self.length,return_tensors='pt'); return x,torch.tensor(y),torch.tensor(np.stack(c)),np.array(j)

class Balanced(Sampler):
    def __init__(self,y): self.y=np.asarray(y); self.rng=np.random.default_rng(42); self.groups=np.unique(y)
    def __len__(self): return math.ceil(len(self.y)/16)
    def __iter__(self):
        for _ in range(len(self)):
            g=self.rng.choice(self.groups,4,replace=False); yield np.concatenate([self.rng.choice(np.flatnonzero(self.y==k),4,replace=False) for k in g]).tolist()

class GenreNet(nn.Module):
    def __init__(self,name,n,variant='full',dropout=.3):
        super().__init__(); self.encoder=AutoModel.from_pretrained(MODELS[name]); self.proposed=name=='NSCL-GenreNet'; self.variant=variant; d=self.encoder.config.hidden_size
        self.cue_projection=nn.Linear(1,d); self.cue_identity=nn.Parameter(torch.randn(10,d)*.02); self.attention=nn.MultiheadAttention(d,12,batch_first=True,dropout=dropout); self.fusion=nn.Sequential(nn.Linear(d,512),nn.GELU(),nn.Dropout(dropout)); self.projection=nn.Linear(512,256); self.direct=nn.Linear(d,256); self.head=nn.Sequential(nn.Linear(256,512),nn.GELU(),nn.Dropout(dropout),nn.Linear(512,n)); self.baseline=nn.Sequential(nn.Dropout(dropout),nn.Linear(d,n)); self.reconstruct=nn.Linear(512,10)
    def forward(self,x,c,mask=None):
        h=self.encoder(**x).last_hidden_state; m=x['attention_mask']; s=pool(h,m)
        if not self.proposed: return self.baseline(s),F.normalize(s,dim=-1),None,None
        if self.variant in ['no_cues','semantic_only']: c=torch.zeros_like(c)
        if mask is not None: c=c*mask
        q=self.cue_projection(c.unsqueeze(-1))+self.cue_identity
        a,w=self.attention(h,q,q,need_weights=True,average_attn_weights=False)
        fused=pool(h+a,m) if self.variant not in ['no_cues','no_fusion','semantic_only'] else s
        f=self.fusion(fused); z=F.normalize(self.projection(f),dim=-1)
        if self.variant in ['no_contrastive_module','semantic_only']: z=F.normalize(self.direct(s if self.variant=='semantic_only' else fused),dim=-1)
        return self.head(z),z,torch.sigmoid(self.reconstruct(f)),w

def objective(model,outputs,y,c,args):
    logits,z,r,_=outputs; loss=F.cross_entropy(logits,y)
    if model.proposed and model.variant not in ['no_contrastive_module','no_contrastive_loss','semantic_only']:
        g,inv=torch.unique(y,return_inverse=True); proto=F.normalize(torch.stack([z[y==k].mean(0) for k in g]),dim=-1); loss=loss+args.contrastive*F.cross_entropy(z@proto.T/.07,inv)
    if model.proposed and model.variant not in ['no_cues','no_consistency','semantic_only']: loss=loss+args.consistency*F.mse_loss(r,c)
    return loss

@torch.no_grad()
def predict(model,loader,mask=None):
    model.eval(); ys=[]; ps=[]; zs=[]; ids=[]; lat=[]
    for x,y,c,j in loader:
        x=x.to(DEVICE); c=c.to(DEVICE)
        if DEVICE.type=='cuda': torch.cuda.synchronize()
        start=time.perf_counter(); o=model(x,c,mask)
        if DEVICE.type=='cuda': torch.cuda.synchronize()
        lat.append((time.perf_counter()-start)*1000/len(y)); ys.extend(y.numpy()); ps.extend(o[0].softmax(-1).cpu().numpy()); zs.extend(o[1].cpu().numpy()); ids.extend(j)
    return np.array(ys),np.array(ps),np.array(zs),np.array(ids),np.mean(lat)

def metrics(y,p,n):
    pred=p.argmax(1); labels=np.arange(n); conf=p.max(1); ok=pred==y; ece=0
    for lo in np.arange(0,1,.1):
        m=(conf>=lo)&(conf<(lo+.1) if lo<.9 else conf<=1)
        if m.any(): ece+=m.mean()*abs(ok[m].mean()-conf[m].mean())
    return dict(accuracy=accuracy_score(y,pred)*100,macro_f1=f1_score(y,pred,labels=labels,average='macro',zero_division=0)*100,weighted_f1=f1_score(y,pred,average='weighted',zero_division=0)*100,mcc=matthews_corrcoef(y,pred),kappa=cohen_kappa_score(y,pred),auc=roc_auc_score(y,p,multi_class='ovr',average='macro',labels=labels),ece=ece)

def run(name,variant,train,val,raw,sem,texts,y,args,out,epochs=None):
    seed(); out.mkdir(parents=True,exist_ok=True); scale=np.maximum(raw[train].max(0),1e-8); c=(.4*np.clip(raw/scale,0,1)+.6*sem).astype('float32'); tok=AutoTokenizer.from_pretrained(MODELS[name]); model=GenreNet(name,len(np.unique(y)),variant,args.dropout).to(DEVICE)
    def loader(ids,batch=16,training=False):
        ds=Records(texts,y,c,tok,ids,args.length)
        if training and model.proposed: return DataLoader(ds,batch_sampler=Balanced(y[ids]),collate_fn=ds.collate)
        return DataLoader(ds,batch_size=batch,shuffle=training,collate_fn=ds.collate)
    tr=loader(train,training=True); va=loader(val); opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=50); best=-1; wait=0; history=[]; start=time.perf_counter()
    if DEVICE.type=='cuda': torch.cuda.reset_peak_memory_stats()
    for epoch in range(epochs or args.epochs):
        model.train(); losses=[]; correct=total=0
        for x,b,cue,_ in tr:
            x=x.to(DEVICE); b=b.to(DEVICE); cue=cue.to(DEVICE); opt.zero_grad(); o=model(x,cue); loss=objective(model,o,b,cue,args); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); losses.append(loss.item()); correct+=(o[0].argmax(1)==b).sum().item(); total+=len(b)
        sched.step(); row=dict(epoch=epoch+1,train_loss=np.mean(losses),train_accuracy=100*correct/total)
        if epochs is None:
            yy,pp,*_=predict(model,va); score=metrics(yy,pp,len(np.unique(y))); row.update(score); row['validation_loss']=-np.log(pp[np.arange(len(yy)),yy].clip(1e-12)).mean()
            if score['macro_f1']>best: best=score['macro_f1']; wait=0; torch.save(model.state_dict(),out/'model.pt'); best_epoch=epoch+1
            else: wait+=1
        history.append(row)
        if epochs is None and wait>=5: break
    training_minutes=(time.perf_counter()-start)/60; memory=torch.cuda.max_memory_allocated()/1e9 if DEVICE.type=='cuda' else np.nan
    if epochs is None: model.load_state_dict(torch.load(out/'model.pt',map_location=DEVICE))
    else: best_epoch=epochs; torch.save(model.state_dict(),out/'model.pt')
    pd.DataFrame(history).to_csv(out/'history.csv',index=False); np.save(out/'lexical_scale.npy',scale)
    yy,pp,zz,ii,_=predict(model,va); result=metrics(yy,pp,len(np.unique(y))); result['best_epoch']=best_epoch; result['training_minutes']=training_minutes; result['parameters_m']=sum(p.numel() for p in model.parameters())/1e6; result['peak_training_gpu_gb']=memory
    single=loader(val,1); _,_,_,_,_=predict(model,single); _,_,_,_,lat=predict(model,single); result['inference_ms']=lat
    np.savez_compressed(out/'predictions.npz',y=yy,p=pp,z=zz,ids=ii,cues=c[ii]); pd.DataFrame([result]).to_csv(out/'metrics.csv',index=False)
    if model.proposed and variant=='full' and epochs is not None:
        scores=[]
        for k in range(10):
            mask=torch.ones(10,device=DEVICE); mask[k]=0; _,p2,_,_,_=predict(model,va,mask); scores.append(np.abs(pp[np.arange(len(yy)),pp.argmax(1)]-p2[np.arange(len(yy)),pp.argmax(1)]).mean())
        pd.DataFrame({'cue':CUES,'sensitivity':scores,'percentage':100*np.array(scores)/max(sum(scores),1e-12)}).to_csv(out/'cue_contribution.csv',index=False)
    del model,opt; torch.cuda.empty_cache(); return result

def saveplot(out,name):
    plt.tight_layout(); plt.savefig(out/(name+'.png'),dpi=300); plt.close()

def figures(out,labels,names):
    rows=[]; genre=[]; minority=np.array([x.lower() in ['romance','psychology','sports','travel'] for x in labels]); groups=[]
    for name in names:
        folder=out/name/'test'; d=np.load(folder/'predictions.npz'); y,p,z=d['y'],d['p'],d['z']; pred=p.argmax(1); f=f1_score(y,pred,labels=np.arange(len(labels)),average=None,zero_division=0)*100; genre.append(pd.Series(f,index=labels,name=name)); groups.append(dict(model=name,majority=f[~minority].mean(),minority=f[minority].mean(),gap=f[~minority].mean()-f[minority].mean(),worst=f.min(),macro=f.mean())); rows.append(dict(model=name,**pd.read_csv(folder/'metrics.csv').iloc[0].to_dict()))
        cm=confusion_matrix(y,pred,labels=np.arange(len(labels)),normalize='true')*100; plt.figure(figsize=(10,8)); plt.imshow(cm,cmap='Greens' if name=='NSCL-GenreNet' else 'Blues',vmin=0,vmax=100); plt.colorbar(); plt.xticks(range(len(labels)),labels,rotation=45,ha='right'); plt.yticks(range(len(labels)),labels)
        for i in range(len(labels)):
            for j in range(len(labels)): plt.text(j,i,f'{cm[i,j]:.1f}',ha='center',va='center',color='white' if cm[i,j]>60 else 'black',fontsize=8)
        saveplot(out,name+'_confusion'); plt.figure(); plt.hist(p.max(1),bins=20); plt.xlabel('Confidence'); saveplot(out,name+'_confidence')
        conf=p.max(1); ok=pred==y; a=[]; b=[]
        for lo in np.arange(0,1,.1):
            m=(conf>=lo)&(conf<(lo+.1) if lo<.9 else conf<=1)
            if m.any(): a.append(conf[m].mean()); b.append(ok[m].mean())
        plt.figure(); plt.plot([0,1],[0,1],'--'); plt.plot(a,b,'o-'); plt.xlabel('Confidence'); plt.ylabel('Accuracy'); saveplot(out,name+'_reliability')
        if name=='NSCL-GenreNet':
            xy=TSNE(n_components=2,random_state=42,init='pca',learning_rate='auto').fit_transform(z); plt.figure(figsize=(9,7))
            for k,label in enumerate(labels): plt.scatter(*xy[y==k].T,s=8,label=label)
            plt.legend(); saveplot(out,'genre_tsne'); pd.DataFrame({'silhouette':[silhouette_score(z,y)]}).to_csv(out/'separability.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'classification_and_efficiency.csv',index=False); pd.DataFrame(genre).T.to_csv(out/'genre_f1.csv'); pd.DataFrame(groups).to_csv(out/'minority_performance.csv',index=False)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='data.csv'); ap.add_argument('--out',default='results'); ap.add_argument('--epochs',type=int,default=50); ap.add_argument('--length',type=int,default=512); ap.add_argument('--dropout',type=float,default=.3); ap.add_argument('--contrastive',type=float,default=.5); ap.add_argument('--consistency',type=float,default=.3); ap.add_argument('--lexicon',choices=['documented','expanded'],default='documented'); ap.add_argument('--models',nargs='+',choices=list(MODELS),default=list(MODELS)); ap.add_argument('--ablation',action='store_true'); args=ap.parse_args(); seed(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.data).dropna(subset=['summary','genre']).copy(); df['summary']=df.summary.map(clean); df=df[df.summary.str.len()>0].drop_duplicates('summary').reset_index(drop=True); texts=df.summary.tolist(); labels=sorted(df.genre.unique()); y=pd.Categorical(df.genre,categories=labels).codes.astype('int64'); dev,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42); lex=[g[:6] for g in LEX] if args.lexicon=='documented' else LEX; (out/'configuration.json').write_text(json.dumps(vars(args)|{'labels':labels,'lexicons':dict(zip(CUES,lex))},indent=2)); df.assign(partition=np.where(np.isin(np.arange(len(y)),test),'test','development')).to_csv(out/'split_records.csv',index=False); df.genre.value_counts().to_csv(out/'class_counts.csv'); raw,sem=cue_features(texts,lex,args.length); folds=list(StratifiedKFold(7,shuffle=True,random_state=42).split(dev,y[dev])); scores={}; epochs={}
    for name in args.models:
        rs=[run(name,'full',dev[a],dev[b],raw,sem,texts,y,args,out/name/f'fold_{k+1}') for k,(a,b) in enumerate(folds)]; scores[name]=[r['macro_f1'] for r in rs]; epochs[name]=max(1,round(np.median([r['best_epoch'] for r in rs]))); run(name,'full',dev,test,raw,sem,texts,y,args,out/name/'test',epochs[name])
    cv=pd.DataFrame(scores); cv.to_csv(out/'fold_scores.csv',index=False); cv.agg(['mean','std','min','max']).to_csv(out/'fold_summary.csv'); cv.apply(lambda r:rankdata(-r),axis=1,result_type='expand').mean().to_csv(out/'average_ranks.csv'); comparisons=[]
    if 'NSCL-GenreNet' in scores:
        for name in args.models:
            if name=='NSCL-GenreNet': continue
            d=cv['NSCL-GenreNet']-cv[name]; se=d.std()*np.sqrt(1/7+1/6); stat=d.mean()/se if se else np.nan; delta=t.ppf(.975,6)*se; comparisons.append(dict(model=name,mean_difference=d.mean(),sd=d.std(),t=stat,lower=d.mean()-delta,upper=d.mean()+delta,p=2*t.sf(abs(stat),6)))
        if comparisons:
            tab=pd.DataFrame(comparisons).sort_values('p'); tab['holm_p']=np.minimum(1,np.maximum.accumulate(tab.p.to_numpy()*np.arange(len(tab),0,-1))); tab.to_csv(out/'corrected_statistics.csv',index=False)
        if args.ablation:
            rows=[]
            for variant in VARIANTS[1:]:
                rs=[run('NSCL-GenreNet',variant,dev[a],dev[b],raw,sem,texts,y,args,out/'ablation'/variant/f'fold_{k+1}') for k,(a,b) in enumerate(folds)]; ep=max(1,round(np.median([r['best_epoch'] for r in rs]))); rows.append(dict(variant=variant,**run('NSCL-GenreNet',variant,dev,test,raw,sem,texts,y,args,out/'ablation'/variant/'test',ep)))
            pd.DataFrame(rows).to_csv(out/'ablation.csv',index=False)
    figures(out,labels,args.models)

if __name__=='__main__': main()
