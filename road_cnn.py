"""Road damage classification, four classes. PyTorch implementation."""
from pathlib import Path
import os, random, hashlib, json, re, time, zipfile, tarfile, shutil, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import matplotlib.pyplot as plt

CLASSES = ['Normal', 'Pothole', 'Longitudinal Crack', 'Transverse Crack']
VN = ['Đường bình thường (không có nhãn hư hỏng)', 'Ổ gà', 'Nứt dọc', 'Nứt ngang']
LABELS = {'d40':1,'pothole':1,'d00':2,'d10':3}
SIZE = 224

def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def extract_rdd2020(archive, dest):
    """Unpack ZIP or TAR.GZ safely; separate cache for each archive."""
    archive=Path(archive); dest=Path(dest)
    if archive.is_dir():
        if not any(archive.rglob('*.xml')): raise ValueError(f'Thư mục không chứa XML: {archive}')
        if not any(p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png'} for p in archive.rglob('*')): raise ValueError(f'Thư mục không chứa ảnh: {archive}')
        print('Đọc trực tiếp thư mục đã giải nén:',archive,flush=True)
        return archive
    if not archive.is_file(): raise FileNotFoundError(archive)
    marker=dest/'.complete.json'
    sig={'path':str(archive),'bytes':archive.stat().st_size,'mtime':archive.stat().st_mtime_ns,'loader':3}
    if marker.is_file() and json.loads(marker.read_text())==sig and any(dest.rglob('*.xml')):
        print('Dùng lại dữ liệu đã giải nén:',dest,flush=True); return dest
    tmp=dest.with_name(dest.name+'_partial')
    if tmp.exists(): shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    def target_for(name):
        target=(tmp/name).resolve()
        if not target.is_relative_to(tmp.resolve()): raise ValueError('Unsafe archive path: '+name)
        return target
    count=0
    try:
        if archive.name.lower().endswith('.zip'):
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    target=target_for(info.filename)
                    if ((info.external_attr >> 16)&0o170000)==0o120000: raise ValueError('ZIP symlink: '+info.filename)
                    if info.is_dir(): target.mkdir(parents=True,exist_ok=True); continue
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(info) as inp,target.open('wb') as out: shutil.copyfileobj(inp,out)
                    count+=1
                    if count%5000==0: print(archive.name,'đã giải nén',count,'file',flush=True)
        elif archive.name.lower().endswith(('.tar.gz','.tgz')):
            with tarfile.open(archive,'r|gz') as tar:
                for m in tar:
                    target=target_for(m.name)
                    if m.isdir(): target.mkdir(parents=True,exist_ok=True); continue
                    if not m.isfile(): raise ValueError('Unsupported TAR member: '+m.name)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with tar.extractfile(m) as inp,target.open('wb') as out: shutil.copyfileobj(inp,out)
                    count+=1
                    if count%5000==0: print(archive.name,'đã giải nén',count,'file',flush=True)
        else: raise ValueError('Chỉ hỗ trợ ZIP và TAR.GZ: '+str(archive))
        if not any(tmp.rglob('*.xml')): raise ValueError('Archive không chứa nhãn XML: '+str(archive))
        if not any(p.suffix.lower() in {'.jpg','.jpeg','.png'} for p in tmp.rglob('*')): raise ValueError('Archive không chứa ảnh: '+str(archive))
        (tmp/'.complete.json').write_text(json.dumps(sig))
        if dest.exists(): shutil.rmtree(dest)
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True); raise
    print('Giải nén xong:',archive.name,count,'file',flush=True); return dest

def extract(archive, dest):
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if not (dest/info.filename).resolve().is_relative_to(dest.resolve()): raise ValueError('Unsafe ZIP path')
        z.extractall(dest)
    return dest

# V3.1.2: deterministic threaded scan, progress and validated per-country cache.
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
SCAN_WORKERS = 4
SCAN_CACHE = None
SCAN_RESUME_ROOTS = []
LOCAL_TRAIN_IMAGES = True
SCAN_SCHEMA = 'v312-voc-exif-rgb-dhash-1'

def dhash_pixels(pix):
    a=np.asarray(pix.convert('L').resize((9,8),Image.Resampling.LANCZOS))
    return int(''.join('1' if b else '0' for b in (a[:,1:]>a[:,:-1]).reshape(-1)),2)

def progress_iter(items, fn, desc):
    total=len(items); result=[None]*total; start=time.monotonic(); last=start
    print(f'{desc}: 0/{total:,} | workers={SCAN_WORKERS}',flush=True)
    # A bounded set of futures avoids retaining a large pending queue.
    with ThreadPoolExecutor(max_workers=max(1,int(SCAN_WORKERS))) as ex:
        from concurrent.futures import wait, FIRST_COMPLETED
        it=iter(enumerate(items)); pending={}
        def submit():
            for _ in range(max(1,int(SCAN_WORKERS))*4-len(pending)):
                try: i,x=next(it)
                except StopIteration: break
                pending[ex.submit(fn,x)]=i
        submit(); done_count=0
        while pending:
            done,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for future in done:
                i=pending.pop(future); result[i]=future.result(); done_count+=1
            now=time.monotonic()
            if now-last>=10 or done_count==total:
                print(f'{desc}: {done_count:,}/{total:,} | {now-start:.1f}s | {done_count/max(now-start,.01):.1f}/s',flush=True); last=now
            submit()
    return result

def scan_voc(root, source, external=False):
    root=Path(root); index=defaultdict(list); xmls=[]; files=[]; audit=Counter()
    print(f'[{source}] lập danh sách ảnh/XML tại {root}',flush=True)
    for folder, dirs, names in os.walk(root):
        dirs.sort()
        for name in sorted(names):
            p=Path(folder)/name
            if p.suffix.lower() in {'.jpg','.jpeg','.png'}:
                index[p.stem.lower()].append(p); files.append(p)
            elif p.suffix=='.xml': xmls.append(p); files.append(p)
    xmls.sort()
    print(f'[{source}] {len(xmls):,} XML, {len(files)-len(xmls):,} ảnh',flush=True)
    # Kaggle Input versions are read-only. Cache identity includes source path,
    # relative names, sizes and nanosecond mtimes; a changed inventory invalidates it.
    cachefile=None; signature=None
    if SCAN_CACHE is not None and not external:
        h=hashlib.sha256((SCAN_SCHEMA+str(root.resolve())+source+str(sorted(LABELS.items()))).encode())
        def stat_token(p):
            s=p.stat(); return f'{p.relative_to(root)}\0{s.st_size}\0{s.st_mtime_ns}\n'.encode()
        for b in progress_iter(sorted(files),stat_token,f'[{source}] kiểm tra dấu vân tay nguồn'): h.update(b)
        signature=h.hexdigest(); cachefile=Path(SCAN_CACHE)/f'{source}_{signature}.json'; cachefile.parent.mkdir(parents=True,exist_ok=True)
        for cand in [cachefile,*[Path(x)/cachefile.name for x in SCAN_RESUME_ROOTS]]:
            if not cand.is_file(): continue
            try:
                envelope=json.loads(cand.read_text()); payload=envelope['payload']
                if envelope['sha256']!=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest(): raise ValueError('cache checksum')
                if payload['signature']!=signature: raise ValueError('cache signature')
                if not all(Path(x['path']).is_relative_to(root.resolve()) for x in payload['records']): raise ValueError('cache path')
                if cand!=cachefile: shutil.copy2(cand,cachefile)
                print(f'[{source}] CACHE HIT: {len(payload["records"]):,} ảnh',flush=True)
                return pd.DataFrame(payload['records']),payload['audit']
            except (OSError,ValueError,KeyError,TypeError) as e: print(f'[{source}] cache không hợp lệ, quét lại: {e}',flush=True)
    def process(xml):
        try:
            ann=ET.parse(xml).getroot(); candidates=index.get(xml.stem.lower(),[])
            if len(candidates)!=1: return None,'missing_or_ambiguous_image'
            p=candidates[0]; data=p.read_bytes()
            with Image.open(BytesIO(data)) as im:
                w,h=im.size; im.verify()
            objects=ann.findall('object'); names={str(o.findtext('name','')).strip().lower() for o in objects}
            if names-set(LABELS): return None,'out_of_scope'
            ys={LABELS[n] for n in names}
            if len(ys)>1: return None,'mixed_classes'
            boxes=[]
            for o in objects:
                b=o.find('bndbox'); x1,y1,x2,y2=[float(b.findtext(k)) for k in ['xmin','ymin','xmax','ymax']]
                if not (0<=x1<x2<=w and 0<=y1<y2<=h): return None,'invalid_box'
                boxes.append([x1,y1,x2,y2])
            y=next(iter(ys),0)
            if external and y!=1: return None,'external_non_pothole'
            m=re.match(r'^(.*?)(\d+)$',p.stem)
            group=f'{source}:{m[1]}:{int(m[2])//50}' if m else f'{source}:{p.parent.name}:{p.stem}'
            sha=hashlib.sha256(data).hexdigest()
            with Image.open(BytesIO(data)) as im:
                pix=ImageOps.exif_transpose(im).convert('RGB')
                pixel_sha=hashlib.sha256(str(pix.size).encode()+pix.tobytes()).hexdigest()
                # Match original grayscale conversion exactly (including unusual modes).
                dh=dhash_pixels(ImageOps.exif_transpose(im))
            return dict(path=str(p.resolve()),label=y,source=source,group=group,sha256=sha,pixel_sha=pixel_sha,boxes=json.dumps(boxes),label_quality='weak_negative' if y==0 else 'annotated',dhash_hex=f'{dh:016x}'),'accepted'
        except (OSError,ValueError,TypeError,AttributeError,ET.ParseError,OverflowError): return None,'invalid_xml_or_image'
    records=[]
    for row,status in progress_iter(xmls,process,f'[{source}] kiểm tra XML/ảnh + SHA256 + dHash'):
        audit[status]+=1
        if row is not None: records.append(row)
    if cachefile is not None:
        payload={'signature':signature,'records':records,'audit':dict(audit)}
        envelope={'payload':payload,'sha256':hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()}
        tmp=cachefile.with_suffix('.tmp'); tmp.write_text(json.dumps(envelope,ensure_ascii=False)); os.replace(tmp,cachefile)
        print(f'[{source}] lưu cache: {cachefile}',flush=True)
    return pd.DataFrame(records),dict(audit)

def stage_selected_images(df, data_dir):
    if not LOCAL_TRAIN_IMAGES: return df
    dest=Path(data_dir)/'selected_images_v312'; dest.mkdir(parents=True,exist_ok=True)
    def copy(row):
        p=Path(row.path); target=dest/(row.sha256+p.suffix.lower())
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest()==row.sha256: return str(target)
        b=p.read_bytes()
        if hashlib.sha256(b).hexdigest()!=row.sha256: raise RuntimeError(f'Ảnh thay đổi sau kiểm toán: {p}')
        tmp=target.with_suffix(target.suffix+'.tmp'); tmp.write_bytes(b); os.replace(tmp,target)
        return str(target)
    df=df.copy(); df['input_path']=df.path
    df['path']=progress_iter(list(df.itertuples(index=False)),copy,'Sao chép ảnh đã chọn sang ổ cục bộ')
    return df

def dedup(df):
    if df.empty: raise ValueError('Dataset rỗng. Kiểm tra archive và cấu trúc XML.')
    # Gộp nhóm nếu ảnh giống hệt xuất hiện dưới ID khác, tránh rò rỉ nhóm qua các tập.
    df=df.copy(); parent={g:g for g in df.group.unique()}
    def find(g):
        while parent[g]!=g:
            parent[g]=parent[parent[g]]; g=parent[g]
        return g
    for _, rows in df[df.pixel_sha.duplicated(keep=False)].groupby('pixel_sha'):
        groups=rows.group.unique(); a=find(groups[0])
        for g in groups[1:]:
            b=find(g)
            if a!=b: parent[b]=a
    df['group']=df.group.map(find)
    conflicts=df.groupby('pixel_sha').label.transform('nunique')>1
    return df[~conflicts].drop_duplicates('pixel_sha').reset_index(drop=True)

def split_data(df, seed=42, cap=1500):
    df=dedup(df)
    # Limit per class before split; deterministic. cap=None retains all.
    if cap:
        df=pd.concat([g.sample(min(cap,len(g)),random_state=seed) for _,g in df.groupby('label')],ignore_index=True)
    if set(df.label)!=set(range(4)) or df.label.value_counts().min()<20: raise ValueError('Cần đủ 4 lớp và ít nhất 20 ảnh/lớp; bổ sung RDD2020 hoặc dữ liệu đã kiểm duyệt.')
    y=df.label.to_numpy(); groups=df.group.to_numpy(); overall=np.bincount(y,minlength=4)
    best=None
    for tr,rest in GroupShuffleSplit(n_splits=80,test_size=.30,random_state=seed).split(df,y,groups):
        if len(set(y[tr]))<4: continue
        for va_,te_ in GroupShuffleSplit(n_splits=12,test_size=.5,random_state=seed).split(rest,y[rest],groups[rest]):
            va,te=rest[va_],rest[te_]
            if min(len(set(y[va])),len(set(y[te])))<4: continue
            score=sum(np.abs(np.bincount(y[ix],minlength=4)/overall-ratio).mean() for ix,ratio in [(tr,.70),(va,.15),(te,.15)])
            if best is None or score<best[0]: best=(score,tr,va,te)
    if best is None: raise ValueError('Không chia được đủ 4 lớp theo nhóm; cần thêm nguồn/nhóm.')
    out=df.copy(); out['split']=''
    for ix,s in zip(best[1:],['train','val','test']): out.loc[ix,'split']=s
    assert out.groupby('group').split.nunique().max()==1
    assert out.groupby('pixel_sha').split.nunique().max()==1
    return out

def save_model(model,name,path):
    torch.save({'architecture':name,'classes':CLASSES,'image_size':SIZE,'state_dict':{k:v.cpu() for k,v in model.state_dict().items()}},path)

def load_model(path,device='cpu'):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    assert obj['classes']==CLASSES and obj['image_size']==SIZE
    m=build(obj['architecture']); m.load_state_dict(obj['state_dict']); return m.to(device).eval()

def plot_history(history,path):
    df=pd.DataFrame(history); df.to_csv(Path(path).with_suffix('.csv'),index=False)
    fig,axs=plt.subplots(1,3,figsize=(13,4)); x=np.arange(1,len(df)+1)
    for ax,k in zip(axs,['loss','accuracy','macro_f1']):
        ax.plot(x,df['train_'+k],label='Train'); ax.plot(x,df['val_'+k],label='Validation'); ax.set(title=k,xlabel='Epoch'); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)

def sync(device):
    if torch.device(device).type=='cuda': torch.cuda.synchronize()

def evaluate(model,df,device,name,out,model_file):
    out=Path(out); slug=name.replace(' ','_'); ds=RoadDataset(df); loader=DataLoader(ds,batch_size=2,shuffle=False)
    model.eval(); probs=[]
    with torch.inference_mode():
        for i,(x,y) in enumerate(loader):
            if i%16==0: memory_guard('test evaluation')
            probs.extend(model(x.to(device)).softmax(1).cpu().numpy())
        x=ds[0][0].unsqueeze(0).to(device)
        for _ in range(5): model(x)
        sync(device); times=[]
        for _ in range(30):
            start=time.perf_counter(); model(x); sync(device); times.append((time.perf_counter()-start)*1000)
    probs=np.array(probs); y=df.label.to_numpy(); pred=probs.argmax(1)
    rep=classification_report(y,pred,labels=list(range(4)),target_names=CLASSES,output_dict=True,zero_division=0)
    pd.DataFrame(rep).T.to_csv(out/f'{slug}_classification.csv')
    predictions=df.copy(); predictions['predicted']=pred; predictions['confidence']=probs.max(1)
    for i in range(4): predictions[f'p_{i}']=probs[:,i]
    predictions.to_csv(out/f'{slug}_predictions.csv',index=False)
    predictions[pred!=y].sort_values('confidence',ascending=False).to_csv(out/f'{slug}_errors.csv',index=False)
    cm=confusion_matrix(y,pred,labels=range(4)); fig,ax=plt.subplots(figsize=(7,6)); ax.imshow(cm,cmap='Blues')
    for i in range(4):
        for j in range(4): ax.text(j,i,str(cm[i,j]),ha='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set(xticks=range(4),yticks=range(4),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='True',title=name); plt.setp(ax.get_xticklabels(),rotation=25,ha='right'); fig.tight_layout(); fig.savefig(out/f'{slug}_confusion.png',dpi=160); plt.close(fig)
    return {'model':name,'accuracy':float(rep['accuracy']),'macro_precision':rep['macro avg']['precision'],'macro_recall':rep['macro avg']['recall'],'macro_f1':rep['macro avg']['f1-score'],'latency_median_ms':float(np.median(times)),'latency_p95_ms':float(np.percentile(times,95)),'size_mb':Path(model_file).stat().st_size/1e6,'parameters':sum(p.numel() for p in model.parameters()),'device':str(device),'test_n':len(y)}

def gradcam(model,image,device='cpu',target=None):
    """True gradient of selected pre-softmax logit wrt last spatial features."""
    image=ImageOps.exif_transpose(image).convert('RGB'); x=transform()(image).unsqueeze(0).to(device).requires_grad_(True)
    model.eval(); cache={}
    def hook(module,inputs,output): cache['features']=output
    h=model.cam_layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits=model(x); probs=logits.softmax(1)[0]; idx=int(probs.argmax()) if target is None else int(target)
            a=cache['features']; g=torch.autograd.grad(logits[0,idx],a)[0]; cam=(g.mean((2,3),keepdim=True)*a).sum(1).relu()[0]; cam=cam/(cam.max()+1e-8)
            heat=cam.detach().cpu().numpy(); p=probs.detach().cpu().numpy()
    finally: h.remove()
    heat=np.array(Image.fromarray(np.uint8(heat*255)).resize(image.size,Image.Resampling.BILINEAR))/255.
    color=(plt.get_cmap('jet')(heat)[...,:3]*255).astype('uint8'); orig=np.array(image); alpha=.45*heat[...,None]; overlay=np.uint8(orig*(1-alpha)+color*alpha)
    return p,Image.fromarray(overlay),heat

def error_gallery(model,df,device,out,name):
    slug=name.replace(' ','_'); errors=pd.read_csv(Path(out)/f'{slug}_errors.csv').head(8)
    if errors.empty: return
    fig,axs=plt.subplots(len(errors),2,figsize=(8,3*len(errors)),squeeze=False)
    for i,r in enumerate(errors.itertuples()):
        with Image.open(r.path) as im:
            orig=ImageOps.exif_transpose(im).convert('RGB'); p,overlay,_=gradcam(model,orig,device)
        axs[i,0].imshow(orig); axs[i,0].set_title('True: '+CLASSES[r.label]); axs[i,1].imshow(overlay); axs[i,1].set_title(f'Pred: {CLASSES[r.predicted]} ({r.confidence:.2%})')
        for a in axs[i]: a.axis('off')
    fig.tight_layout(); fig.savefig(Path(out)/f'{slug}_error_gallery.png',dpi=120); plt.close(fig)

def prepare_rdd2020(archives, data_dir, out, countries=('India','Japan','Czech'), cap=1500, seed=42, require_reviewed_normal=False, scan_only=False):
    data_dir=Path(data_dir); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if isinstance(archives,(str,Path)): archives=[archives]
    archives=[Path(a) for a in archives]
    frames=[]; audit={'dataset':'RDD2020','archives':{},'hash_method':'SHA-256 decoded RGB pixels + size; raw file SHA-256 also recorded'}
    aliases={'India':{'india'},'Japan':{'japan'},'Czech':{'czech','czechrepublic','czechia'}}
    for archive in archives:
        print('Đang xử lý:',archive,flush=True)
        key=hashlib.sha256(str(archive).encode()).hexdigest()[:12]
        folder=extract_rdd2020(archive,data_dir/('RDD2020_'+key))
        aa={'path':str(archive),'bytes':archive.stat().st_size if archive.is_file() else None,'countries':{}}
        for country in countries:
            print(f'Đang tìm thư mục {country}...',flush=True)
            names=aliases.get(country,{country.casefold()})
            candidates=[p for p in folder.rglob('*') if p.is_dir() and re.sub(r'[^a-z]','',p.name.casefold()) in names and any(p.rglob('*.xml'))]
            # Nếu một thư mục nước nằm lồng trong thư mục trùng tên, giữ cấp trên.
            candidates=[p for p in candidates if not any(q in p.parents for q in candidates)]
            if not candidates:
                aa['countries'][country]={'status':'not_found'}; continue
            if len(candidates)>1: raise ValueError(f'Nhiều thư mục {country} trong {archive.name}: {candidates}')
            df,a=scan_voc(candidates[0],country); aa['countries'][country]=a
            if not df.empty:
                df['archive']=archive.name; frames.append(df)
            print(archive.name,country,'accepted:',len(df),a,flush=True)
        if not any(a.get('accepted',0) for a in aa['countries'].values()):
            raise ValueError(f'{archive.name} không có ảnh XML phù hợp trong thư mục quốc gia. Kiểm tra cấu trúc giải nén tại {folder}.')
        audit['archives'][archive.name]=aa
    if not frames: raise ValueError('Không có ảnh hợp lệ trong RDD2020.')
    raw=pd.concat(frames,ignore_index=True)
    raw.to_csv(out/'raw_manifest.csv',index=False)
    conflicts=raw.groupby('pixel_sha').label.transform('nunique')>1
    conflict_rows=raw[conflicts]; conflict_rows.to_csv(out/'label_conflicts.csv',index=False)
    duplicates=raw[raw.pixel_sha.duplicated(keep=False)]; duplicates.to_csv(out/'duplicate_images.csv',index=False)
    pool=dedup(raw)
    audit['raw_accepted']=len(raw)
    audit['duplicate_rows_same_label']=int(len(raw)-len(conflict_rows)-len(pool))
    audit['conflicting_label_rows']=len(conflict_rows)
    audit['unique_accepted']=len(pool)
    audit['cross_archive_duplicate_images']=int((raw.groupby('pixel_sha').archive.nunique()>1).sum())
    audit['raw_class_counts']={str(k):int(v) for k,v in raw.label.value_counts().sort_index().items()}
    audit['unique_class_counts']={str(k):int(v) for k,v in pool.label.value_counts().sort_index().items()}
    print('Số ảnh trước lọc:',len(raw),'| ảnh duy nhất:',len(pool),'| bản sao bị loại:',audit['duplicate_rows_same_label'],'| dòng xung đột:',len(conflict_rows),flush=True)
    print('Ảnh xuất hiện trong cả hai archive:',audit['cross_archive_duplicate_images'],flush=True)
    pool.to_csv(out/'candidate_manifest.csv',index=False)
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
    if scan_only: return pool
    # Optional human-reviewed corrections. CSV columns pixel_sha, decision (accept/reject).
    review=data_dir/'review.csv'
    if review.exists():
        r=pd.read_csv(review); rejected=set(r.loc[r.decision.str.lower()=='reject','pixel_sha']); pool=pool[~pool.pixel_sha.isin(rejected)].copy()
        accepted=set(r.loc[r.decision.str.lower()=='accept','pixel_sha']); pool.loc[(pool.label==0)&pool.pixel_sha.isin(accepted),'label_quality']='reviewed_negative'
    if require_reviewed_normal:
        pool=pool[(pool.label!=0)|(pool.label_quality=='reviewed_negative')].copy()
    df=split_data(pool,seed,cap)
    df.to_csv(out/'manifest.csv',index=False)
    counts=pd.crosstab(df.split,df.label).reindex(index=['train','val','test'],columns=range(4),fill_value=0); counts.columns=CLASSES; counts.to_csv(out/'class_distribution.csv')
    ax=counts.T.plot.bar(figsize=(9,5),rot=15); ax.set_ylabel('Images'); ax.figure.tight_layout(); ax.figure.savefig(out/'class_distribution.png',dpi=150); plt.close(ax.figure)
    audit['split_counts']=counts.to_dict(); audit['pool_after_review']=len(pool); audit['weak_negatives_selected']=int((df.label_quality=='weak_negative').sum()); audit['group_count']=int(df.group.nunique()); audit['seed']=seed; audit['require_reviewed_normal']=require_reviewed_normal
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)); print(counts); print(json.dumps(audit,indent=2,ensure_ascii=False)); return df

def external_pothole(archive,out,model,device,main_df):
    if not Path(archive).exists(): print('Bỏ qua kiểm thử ngoài: chưa có Dataset.zip'); return None
    df,a=scan_voc(extract(archive,Path(archive).parent/'original_pothole'), 'original_pothole',external=True); df=dedup(df)
    df=df[~df.pixel_sha.isin(main_df.pixel_sha)].reset_index(drop=True)
    if df.empty: print('Bỏ qua kiểm thử ngoài: không có mẫu độc lập'); return None
    pred=[]; conf=[]
    with torch.inference_mode():
        for x,y in DataLoader(RoadDataset(df),batch_size=4):
            p=model(x.to(device)).softmax(1); pred.extend(p.argmax(1).cpu().tolist()); conf.extend(p.max(1).values.cpu().tolist())
    df['predicted']=pred; df['confidence']=conf; df.to_csv(Path(out)/'external_pothole_predictions.csv',index=False)
    result={'n':len(df),'pothole_recall':float(np.mean(np.array(pred)==1)),'audit':a,'note':'Positive-only external set; cannot estimate specificity or 4-class accuracy.'}
    (Path(out)/'external_pothole.json').write_text(json.dumps(result,indent=2)); print(result); return result

def example_cams(model,df,out,device):
    fig,axs=plt.subplots(4,2,figsize=(9,13)); test=df[df.split=='test']
    for i in range(4):
        r=test[test.label==i].iloc[0]
        with Image.open(r.path) as im:
            im=ImageOps.exif_transpose(im).convert('RGB'); p,overlay,_=gradcam(model,im,device); axs[i,0].imshow(im); axs[i,1].imshow(overlay)
        axs[i,0].set_title('True: '+CLASSES[i]); axs[i,1].set_title(f'Pred: {CLASSES[p.argmax()]} ({p.max():.2%})')
        for ax in axs[i]: ax.axis('off')
    fig.tight_layout(); fig.savefig(Path(out)/'gradcam_examples.png',dpi=150); plt.close(fig)


# V2.4: preserve the historical evaluation protocol, expand TRAIN only.
from torch.nn import functional as F
from contextlib import nullcontext

SIZE = 384
MODEL_NAMES = ['Custom CNN','MobileNetV2','EfficientNetB3','ResNet50']

def prepare_v24(archive, data_dir, out, countries, seed, previous_zip, train_cap=2500, reviewed_train=False):
    out=Path(out); data_dir=Path(data_dir); archive=Path(archive)
    # Use the proven official archive, and scan once. Ignore the unlabelled ZIP.
    print('Bắt đầu quét dữ liệu RDD2020...',flush=True)
    raw=prepare_rdd2020([archive],data_dir,out,countries,1500,seed,False,scan_only=True)
    print('Đối chiếu manifest V2.3...',flush=True)
    previous_zip=Path(previous_zip)
    if previous_zip.is_dir():
        candidates=sorted(previous_zip.rglob('manifest.csv'))
        if len(candidates)!=1: raise ValueError(f'Thư mục V2.3 phải chứa đúng một manifest.csv: {candidates}')
        old=pd.read_csv(candidates[0])
        oldcmp=sorted(previous_zip.rglob('comparison.csv'))
        if len(oldcmp)==1: pd.read_csv(oldcmp[0]).to_csv(out/'v23_reference.csv',index=False)
    elif previous_zip.is_file():
        with zipfile.ZipFile(previous_zip) as z:
            candidates=[n for n in z.namelist() if Path(n).name=='manifest.csv']
            if len(candidates)!=1: raise ValueError('ZIP V2.3 phải chứa đúng một manifest.csv')
            with z.open(candidates[0]) as f: old=pd.read_csv(f)
            oldcmp=[n for n in z.namelist() if Path(n).name=='comparison.csv']
            if len(oldcmp)==1:
                with z.open(oldcmp[0]) as f: pd.read_csv(f).to_csv(out/'v23_reference.csv',index=False)
    else: raise FileNotFoundError(f'Cần kết quả V2.3 để khóa tập đối chứng: {previous_zip}')
    if not old.pixel_sha.is_unique or old.groupby('group').split.nunique().max()!=1: raise ValueError('Manifest V2.3 không hợp lệ')
    current=raw.set_index('pixel_sha',drop=False)
    if not set(old.pixel_sha)<=set(current.index): raise ValueError('RDD2020 hiện tại khác manifest V2.3; không thể so sánh cùng tập')
    linked=current.loc[old.pixel_sha].reset_index(drop=True)
    if not np.array_equal(linked.label.to_numpy(),old.label.to_numpy()) or not np.array_equal(linked.group.to_numpy(),old.group.to_numpy()): raise ValueError('Nhãn hoặc nhóm không khớp V2.3')
    linked['split']=old.split.to_numpy()
    hold=linked[linked.split.isin(['val','test'])].copy()
    train0=linked[linked.split=='train'].copy()
    train=raw[~raw.group.isin(hold.group)&~raw.pixel_sha.isin(train0.pixel_sha)].copy(); train['split']='train'
    # Never discard historical TRAIN due to cap; add only remaining quota.
    added=[]
    for y,g in train.groupby('label'):
        n=max(0,train_cap-int((train0.label==y).sum())) if train_cap else len(g)
        if n: added.append(g.sample(min(n,len(g)),random_state=seed))
    train=pd.concat([train0,*added],ignore_index=True)
    # Review may clean TRAIN only; historical val/test are frozen for comparison.
    review=data_dir/'review.csv'
    accepted=set(); rejected=set()
    if review.is_file():
        r=pd.read_csv(review,dtype=str); decisions=r.decision.str.strip().str.lower()
        accepted=set(r.loc[decisions=='accept','pixel_sha']); rejected=set(r.loc[decisions=='reject','pixel_sha'])
        accepted-=rejected
    train=train[~train.pixel_sha.isin(rejected)].copy()
    train.loc[(train.label==0)&train.pixel_sha.isin(accepted),'label_quality']='reviewed_negative'
    # Export candidates for manual review, BEFORE filtering in strict mode.
    review_rows=train[train.label==0].copy(); review_rows['decision']=''; review_rows.to_csv(out/'normal_train_review_template.csv',index=False)
    # Kaggle input read-only; template already written under out.
    if reviewed_train: train=train[(train.label!=0)|(train.label_quality=='reviewed_negative')].copy()
    if set(train.label)!=set(range(4)) or train.label.value_counts().min()<20: raise ValueError('TRAIN thiếu lớp; cần duyệt thêm Normal hoặc bổ sung dữ liệu hợp lệ.')
    df=pd.concat([train,hold],ignore_index=True)
    assert df.pixel_sha.is_unique and df.sha256.is_unique
    assert df.groupby('group').split.nunique().max()==1
    for s in ['val','test']:
        assert set(df[df.split==s].pixel_sha)==set(old[old.split==s].pixel_sha)
    df.to_csv(out/'manifest.csv',index=False)
    counts=pd.crosstab(df.split,df.label).reindex(index=['train','val','test'],columns=range(4),fill_value=0); counts.columns=CLASSES; counts.to_csv(out/'class_distribution.csv')
    ax=counts.T.plot.bar(figsize=(9,5),rot=15); ax.set_ylabel('Images'); ax.figure.tight_layout(); ax.figure.savefig(out/'class_distribution.png',dpi=150); plt.close(ax.figure)
    audit=json.loads((out/'data_audit.json').read_text()); audit.update(split_counts=counts.to_dict(),weak_negatives_selected=int((df.label_quality=='weak_negative').sum()),group_count=int(df.group.nunique()),comparison_protocol='historical V2.3 val/test locked; retrospective, not a fresh blind test',previous_zip=str(previous_zip),train_extra=int((~train.pixel_sha.isin(train0.pixel_sha)).sum()),train_reviewed=int((train.label_quality=='reviewed_negative').sum()),require_reviewed_normal=reviewed_train)
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)); print(counts); return df

def transform(train=False):
    ops=[transforms.Resize((SIZE,SIZE),antialias=True)]
    if train:
        ops += [transforms.RandomHorizontalFlip(),transforms.RandomRotation(10,interpolation=transforms.InterpolationMode.BILINEAR),transforms.ColorJitter(brightness=.25,contrast=.25,saturation=.12),transforms.RandomApply([transforms.GaussianBlur(3,sigma=(.1,1.2))],p=.12)]
    return transforms.Compose(ops+[transforms.ToTensor()])

class RoadDataset(Dataset):
    def __init__(self,df,train=False,roi_prob=.35):
        self.df=df.reset_index(drop=True); self.t=transform(train); self.train=train; self.roi_prob=roi_prob
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        row=self.df.iloc[i]
        with Image.open(row.path) as im:
            image=ImageOps.exif_transpose(im).convert('RGB')
            # For positive TRAIN samples only: zoom to one annotated box with generous context.
            # Never used on val/test/demo. Keep a substantial fraction of full images.
            if self.train and int(row.label)!=0 and random.random()<self.roi_prob:
                boxes=json.loads(row.boxes)
                if boxes:
                    x1,y1,x2,y2=random.choice(boxes); w,h=image.size
                    cx,cy=(x1+x2)/2,(y1+y2)/2
                    side=max(x2-x1,y2-y1,min(w,h)*.45)*random.uniform(1.2,1.8)
                    l=max(0,int(cx-side/2)); t=max(0,int(cy-side/2)); r=min(w,int(cx+side/2+1)); b=min(h,int(cy+side/2+1))
                    if r>l and b>t and min(r-l,b-t)>=32: image=image.crop((l,t,r,b))
            x=self.t(image)
        return x,int(row.label)

def loaders(df,batch=16,seed=42,roi_prob=.35,workers=2):
    return {s:DataLoader(RoadDataset(df[df.split==s],s=='train',roi_prob),batch_size=batch,shuffle=s=='train',num_workers=workers,persistent_workers=False,pin_memory=False,generator=torch.Generator().manual_seed(seed)) for s in ['train','val','test']}

class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__(); blocks=[]; c=3
        for n in [32,64,128,256]:
            blocks.extend([nn.Conv2d(c,n,3,padding=1,bias=False),nn.BatchNorm2d(n),nn.ReLU(),nn.Conv2d(n,n,3,padding=1,bias=False),nn.BatchNorm2d(n),nn.ReLU(),nn.MaxPool2d(2)]); c=n
        self.features=nn.Sequential(*blocks)
        self.classifier=nn.Sequential(nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Dropout(.4),nn.Linear(256*16,128),nn.ReLU(),nn.Linear(128,4))
    def forward(self,x): return self.classifier(self.features(x))
    @property
    def cam_layer(self): return self.features[-2]

class TransferCNN(nn.Module):
    def __init__(self,name,pretrained=False):
        super().__init__(); self.name=name
        if name=='MobileNetV2':
            m=models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None); self.features=m.features; n=1280
        elif name=='EfficientNetB3':
            m=models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT if pretrained else None); self.features=m.features; n=m.classifier[-1].in_features
        elif name=='ResNet50':
            m=models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None); self.features=nn.Sequential(m.conv1,m.bn1,m.relu,m.maxpool,m.layer1,m.layer2,m.layer3,m.layer4); n=m.fc.in_features
        else: raise ValueError(name)
        self.classifier=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.35),nn.Linear(n,4))
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1)); self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
        self.set_stage(False)
    def set_stage(self,fine):
        for p in self.features.parameters(): p.requires_grad=False
        if fine:
            n=max(2,int(len(self.features)*.6))
            for p in self.features[-n:].parameters(): p.requires_grad=True
        for m in self.features.modules():
            if isinstance(m,nn.BatchNorm2d):
                m.eval()
                for p in m.parameters(): p.requires_grad=False
    def train(self,mode=True):
        super().train(mode)
        for m in self.features.modules():
            if isinstance(m,nn.BatchNorm2d): m.eval()
        return self
    def forward(self,x): return self.classifier(self.features((x-self.mean)/self.std))
    @property
    def cam_layer(self): return self.features[-1]

def build(name,pretrained=False):
    if name=='Custom CNN': return CustomCNN()
    return TransferCNN(name,pretrained)

def loss_for(logits,y,weight=None,gamma=0.,smoothing=0.):
    if gamma>0:
        logp=F.log_softmax(logits.float(),dim=1); lp=logp.gather(1,y[:,None]).squeeze(1); loss=-(1-lp.exp()).pow(gamma)*lp
        return (loss*(weight[y] if weight is not None else 1)).mean()
    return F.cross_entropy(logits.float(),y,weight=weight,label_smoothing=smoothing)

def pass_epoch_v24(model,loader,device,opt=None,scaler=None,weight=None,gamma=0.,smoothing=0.):
    train=opt is not None; model.train(train); total=0.; ys=[]; preds=[]; amp=torch.device(device).type=='cuda'
    with torch.set_grad_enabled(train):
        for x,y in loader:
            x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True)
            if train: opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.float16) if amp else nullcontext(): logits=model(x)
            loss=loss_for(logits,y,weight if train else None,gamma if train else 0.,smoothing if train else 0.)
            if train:
                scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),5.); scaler.step(opt); scaler.update()
            total+=loss.item()*len(y); ys.extend(y.cpu().tolist()); preds.extend(logits.argmax(1).detach().cpu().tolist())
    if not ys: raise ValueError('Empty loader')
    return dict(loss=total/len(ys),accuracy=accuracy_score(ys,preds),macro_f1=f1_score(ys,preds,labels=range(4),average='macro',zero_division=0))

def fit_v24(model,dl,device,epochs,lr,stage,weight,gamma,patience=6):
    if stage=='fine_tune':
        groups=[{'params':[p for p in model.features.parameters() if p.requires_grad],'lr':lr},{'params':model.classifier.parameters(),'lr':lr*5}]
    else: groups=[{'params':[p for p in model.parameters() if p.requires_grad],'lr':lr}]
    opt=torch.optim.AdamW(groups,weight_decay=1e-4); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2)
    scaler=torch.amp.GradScaler('cuda',enabled=torch.device(device).type=='cuda'); best=-1.; state=None; stale=0; history=[]
    for ep in range(1,epochs+1):
        tr=pass_epoch_v24(model,dl['train'],device,opt,scaler,weight,gamma,.03 if gamma==0 else 0.)
        va=pass_epoch_v24(model,dl['val'],device); score=va['macro_f1']; sched.step(score)
        row={'stage':stage,'epoch':ep,'lr':opt.param_groups[0]['lr'],**{'train_'+k:v for k,v in tr.items()},**{'val_'+k:v for k,v in va.items()}}; history.append(row)
        print(stage,ep,'train loss',round(tr['loss'],4),'val F1',round(score,4),flush=True)
        if score>best+1e-5: best=score; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=patience: break
    if state is None: raise RuntimeError('No valid checkpoint')
    model.load_state_dict(state); return history,best

def train_models_v24(df,out,device,seed,batch,epochs_custom,epochs_head,epochs_fine,cache,model_names,try_focal=False,roi_prob=.35,workers=2):
    import platform, torchvision, sklearn
    out=Path(out); cache=Path(cache); counts=df[df.split=='train'].label.value_counts().reindex(range(4)).to_numpy()
    weights=np.sqrt(counts.sum()/(4*counts)); weights=weights/weights.mean(); weight=torch.tensor(weights,dtype=torch.float32,device=device)
    variants=[(n,n,0.) for n in model_names]
    if try_focal: variants.append(('MobileNetV2 Focal','MobileNetV2',2.))
    config=dict(version='2.4.0',seed=seed,batch=batch,image_size=SIZE,epochs_custom=epochs_custom,epochs_head=epochs_head,epochs_fine=epochs_fine,roi_prob=roi_prob,variants=variants,weight=weights.tolist(),train_class_counts=counts.tolist(),torch=str(torch.__version__),torchvision=torchvision.__version__,sklearn=sklearn.__version__,python=platform.python_version(),device=str(device),hardware=torch.cuda.get_device_name(0) if torch.device(device).type=='cuda' else platform.machine())
    fingerprint=hashlib.sha256((json.dumps(config,sort_keys=True)+df[['pixel_sha','label','split']].sort_values('pixel_sha').to_csv(index=False)).encode()).hexdigest()[:20]
    config['fingerprint']=fingerprint; cache=cache/fingerprint; cache.mkdir(parents=True,exist_ok=True); (out/'run_config.json').write_text(json.dumps(config,indent=2)); print('Checkpoint cache:',cache)
    selection=[]
    for label,arch,gamma in variants:
        slug=label.replace(' ','_'); path=out/f'{slug}.pt'; done=cache/f'{slug}.json'; histfile=cache/f'{slug}_history.csv'
        if done.is_file() and histfile.is_file() and (cache/path.name).is_file():
            item=json.loads(done.read_text()); shutil.copy2(cache/path.name,path); hist=pd.read_csv(histfile).to_dict('records'); restored=load_model(path,device); del restored; plot_history(hist,out/f'{slug}_history.png'); selection.append(item); print('Dùng lại mô hình đã hoàn thành:',label); continue
        seed_all(seed); dl=loaders(df,batch,seed,roi_prob,workers); model=build(arch,pretrained=arch!='Custom CNN').to(device)
        print('Training:',label,flush=True)
        if arch=='Custom CNN': hist,best=fit_v24(model,dl,device,epochs_custom,.001,'custom',weight,gamma)
        else:
            hist,best=fit_v24(model,dl,device,epochs_head,.001,'frozen_head',weight,gamma); frozen={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            model.set_stage(True); h2,b2=fit_v24(model,dl,device,epochs_fine,2e-5,'fine_tune',weight,gamma); hist+=h2
            if b2<best: model.load_state_dict(frozen)
            best=max(best,b2)
        save_model(model,arch,path); plot_history(hist,out/f'{slug}_history.png')
        restored=load_model(path,device); x=RoadDataset(df[df.split=='val'])[0][0].unsqueeze(0).to(device); model.eval()
        with torch.inference_mode(): torch.testing.assert_close(model(x),restored(x))
        item={'model':label,'validation_macro_f1':best,'checkpoint':path.name}; selection.append(item)
        # Commit checkpoint and history first; completion marker last.
        shutil.copy2(path,cache/path.name); pd.DataFrame(hist).to_csv(histfile,index=False); done.write_text(json.dumps(item,indent=2))
        del restored,model,dl
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    sel=pd.DataFrame(selection); sel.to_csv(out/'validation_selection.csv',index=False); best=sel.sort_values('validation_macro_f1',ascending=False,kind='stable').iloc[0].to_dict(); (out/'selected_model.json').write_text(json.dumps(best,indent=2))
    # No test inference until ALL validation-based selections are frozen.
    results=[]; test=df[df.split=='test'].reset_index(drop=True)
    for item in selection:
        path=out/item['checkpoint']; model=load_model(path,device); results.append(evaluate(model,test,device,item['model'],out,path)); error_gallery(model,test,device,out,item['model']); del model
    compare=pd.DataFrame(results); compare.to_csv(out/'comparison.csv',index=False)
    if (out/'v23_reference.csv').exists():
        ref=pd.read_csv(out/'v23_reference.csv'); pd.concat([ref.assign(version='V2.3'),compare.assign(version='V2.4')],ignore_index=True).to_csv(out/'version_comparison.csv',index=False)
    print(compare.to_string(index=False)); return best,compare

# V3.1 additions — all candidate selection is validation-only.
from itertools import product
from collections import defaultdict
from PIL import ImageDraw
import gc

V30_VERSION='3.1.3'
TRAIN_GPU_IDS = []  # set by notebook after import; model checkpoints always unwrapped

def dhash64(path):
    with Image.open(path) as im:
        a=np.asarray(ImageOps.exif_transpose(im).convert('L').resize((9,8),Image.Resampling.LANCZOS))
    bits=(a[:,1:]>a[:,:-1]).reshape(-1)
    return int(''.join('1' if b else '0' for b in bits),2)

def near_duplicate_filter(df,out,threshold=4):
    if not 0<=threshold<=4: raise ValueError('Bộ chia 5 dải chỉ bảo đảm truy xuất với threshold <=4')
    out=Path(out); df=df.copy().reset_index(drop=True)
    if 'dhash_hex' in df and df.dhash_hex.notna().all():
        hashes=[int(h,16) for h in df.dhash_hex]
        print('dHash: sử dụng kết quả đã tính trong bước quét',flush=True)
    else: hashes=progress_iter(df.path.tolist(),dhash64,'Tính dHash')
    buckets=defaultdict(list); removed=set(); links=[]; widths=[13,13,13,13,12]
    splits=df.split.tolist(); labels=df.label.tolist(); quality=df.label_quality.tolist(); pixels=df.pixel_sha.tolist()
    def keys(h):
        shift=0
        for k,w in enumerate(widths):
            yield (k,(h>>shift)&((1<<w)-1)); shift+=w
    order=sorted(range(len(df)),key=lambda i:(splits[i]=='train',quality[i]!='reviewed_negative',str(pixels[i])))
    start=last=time.monotonic()
    print(f'Kiểm tra ảnh gần trùng: 0/{len(order):,}',flush=True)
    for count,i in enumerate(order,1):
        h=hashes[i]; split=splits[i]; ks=list(keys(h)); candidates=set(j for k in ks for j in buckets[k]); blocked=False
        for j in sorted(candidates):
            d=(h^hashes[j]).bit_count()
            if d>threshold: continue
            sj=splits[j]; conflict=int(labels[i])!=int(labels[j]); action='audit_only'
            if split=='train' and sj!='train': blocked=True; action='remove_train_near_holdout'
            elif split==sj=='train':
                blocked=True; action='remove_train_near_duplicate'
                if conflict: removed.add(j); action='remove_both_conflicting_train'
            elif split!=sj: action='holdout_cross_split_warning'
            links.append({'pixel_sha_a':pixels[i],'pixel_sha_b':pixels[j],'split_a':split,'split_b':sj,'distance':d,'label_conflict':conflict,'action':action})
        if blocked: removed.add(i)
        for k in ks: buckets[k].append(i)
        now=time.monotonic()
        if now-last>=10 or count==len(order):
            print(f'Kiểm tra ảnh gần trùng: {count:,}/{len(order):,} | {len(removed):,} Train bị loại | {now-start:.1f}s',flush=True); last=now
    pd.DataFrame(links,columns=['pixel_sha_a','pixel_sha_b','split_a','split_b','distance','label_conflict','action']).to_csv(out/'near_duplicate_audit.csv',index=False)
    keep=df.drop(index=list(removed)).reset_index(drop=True)
    assert set(keep[keep.split!='train'].pixel_sha)==set(df[df.split!='train'].pixel_sha)
    return keep,{'threshold':threshold,'train_removed':len(removed),'pairs_flagged':len(links),'cross_holdout_pairs':sum(x['action']=='holdout_cross_split_warning' for x in links),'note':'dHash heuristic; historical holdout unchanged; may miss or overflag near duplicates.'}

def review_sheets(df,out,limit=240):
    # All weak Normal training candidates listed; limited contact sheets for initial review.
    out=Path(out); rows=df[(df.split=='train')&(df.label==0)&(df.label_quality=='weak_negative')].copy()
    rows=rows.sample(frac=1,random_state=42).reset_index(drop=True); rows['review_id']=np.arange(1,len(rows)+1); rows['decision']=''
    rows[['review_id','pixel_sha','decision','source','path']].to_csv(out/'normal_review_v30.csv',index=False)
    folder=out/'normal_review_sheets'; folder.mkdir(exist_ok=True)
    for start in range(0,min(limit,len(rows)),48):
        sheet=Image.new('RGB',(6*180,8*135),'white'); draw=ImageDraw.Draw(sheet)
        for k,r in enumerate(rows.iloc[start:start+48].itertuples()):
            x=(k%6)*180; y=(k//6)*135
            with Image.open(r.path) as im: thumb=ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'),(174,110))
            sheet.paste(thumb,(x+(180-thumb.width)//2,y)); draw.text((x+5,y+112),f'ID {r.review_id} | {r.source}',fill='black')
        sheet.save(folder/f'sheet_{start//48+1:03d}.jpg',quality=88)
    return len(rows)

def prepare_v30(archive,data_dir,out,countries,seed,previous_zip,train_cap,reviewed_train,near_check=True,review_limit=240):
    df=prepare_v24(archive,data_dir,out,countries,seed,previous_zip,train_cap,reviewed_train)
    print('Bắt đầu kiểm tra gần trùng...',flush=True)
    if near_check: df,near=near_duplicate_filter(df,out)
    else: near={'note':'Disabled by configuration'}
    if set(df[df.split=='train'].label)!=set(range(4)) or df[df.split=='train'].label.value_counts().min()<20: raise ValueError('Train thiếu dữ liệu sau lọc near-duplicate; cần bổ sung/duyệt ảnh, không hạ tiêu chuẩn âm thầm.')
    assert df.groupby('group').split.nunique().max()==1 and df.pixel_sha.is_unique and df.sha256.is_unique
    df=stage_selected_images(df,data_dir)
    df.to_csv(Path(out)/'manifest.csv',index=False)
    counts=pd.crosstab(df.split,df.label).reindex(index=['train','val','test'],columns=range(4),fill_value=0); counts.columns=CLASSES; counts.to_csv(Path(out)/'class_distribution.csv')
    ax=counts.T.plot.bar(figsize=(9,5),rot=15); ax.figure.tight_layout(); ax.figure.savefig(Path(out)/'class_distribution.png',dpi=150); plt.close(ax.figure)
    audit=json.loads((Path(out)/'data_audit.json').read_text()); audit.update(near_duplicates=near,split_counts=counts.to_dict(),weak_negatives_selected=int((df.label_quality=='weak_negative').sum()),group_count=int(df.group.nunique()),normal_review_candidates=review_sheets(df,out,review_limit))
    (Path(out)/'data_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)); print('Near duplicate:',near,flush=True); print(counts); return df

class ModernCNN(TransferCNN):
    def __init__(self,name,pretrained=False):
        if name not in ('ConvNeXtTiny','EfficientNetV2S'):
            super().__init__(name,pretrained); return
        nn.Module.__init__(self); self.name=name
        if name=='ConvNeXtTiny':
            m=models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None); self.features=m.features; n=m.classifier[-1].in_features
        else:
            m=models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None); self.features=m.features; n=m.classifier[-1].in_features
        self.classifier=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.LayerNorm(n),nn.Dropout(.35),nn.Linear(n,4))
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1)); self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1)); self.set_stage(False)
    def set_stage(self,fine):
        fraction=0 if not fine else (1. if fine=='full' else .55)
        for p in self.features.parameters(): p.requires_grad=False
        if fraction:
            for p in self.features[-max(2,int(len(self.features)*fraction)):].parameters(): p.requires_grad=True
        for m in self.features.modules():
            if isinstance(m,nn.BatchNorm2d):
                m.eval()
                for p in m.parameters(): p.requires_grad=False

class SizedCNN(nn.Module):
    def __init__(self,core,resolution):
        super().__init__(); self.core=core; self.resolution=int(resolution)
    def forward(self,x):
        if x.shape[-2:]!=(self.resolution,self.resolution): x=F.interpolate(x,size=(self.resolution,self.resolution),mode='bilinear',align_corners=False,antialias=True)
        return self.core(x)
    @property
    def features(self): return self.core.features
    @property
    def classifier(self): return self.core.classifier
    @property
    def cam_layer(self): return self.core.cam_layer
    def set_stage(self,fine): self.core.set_stage(fine)

def build(name,pretrained=False):
    arch,sep,sz=name.partition('@'); core=CustomCNN() if arch=='Custom CNN' else ModernCNN(arch,pretrained)
    return SizedCNN(core,int(sz)) if sep else core

# Reweight by a validation-selected exponent. The weak Normal labels remain explicitly marked.
KAGGLE_DEADLINE = None
KAGGLE_RESUME_ROOTS = []

class KaggleBudgetReached(RuntimeError):
    pass

def budget_reached():
    return KAGGLE_DEADLINE is not None and time.monotonic() >= KAGGLE_DEADLINE

def restore_kaggle_cache(cache, fp):
    """Restore only the fingerprint-matching cache from one attached read-only output."""
    cache=Path(cache)
    cache.mkdir(parents=True,exist_ok=True)
    # Local session takes precedence over attached older output.
    if any(cache.iterdir()): return
    hits=[Path(r)/fp for r in KAGGLE_RESUME_ROOTS if (Path(r)/fp).is_dir()]
    if len(hits)>1:
        raise RuntimeError('Nhiều checkpoint Input khớp cấu hình; chọn đúng CHECKPOINT_INPUT_OVERRIDE.')
    if not hits:
        if KAGGLE_RESUME_ROOTS: print('Không có checkpoint khớp fingerprint; sẽ huấn luyện mới. Kiểm tra cấu hình/GPU/thư viện.',flush=True)
        return
    for p in hits[0].iterdir():
        if p.is_file() and p.suffix in ('.pt','.json','.csv'):
            tmp=cache/(p.name+'.copying'); shutil.copy2(p,tmp); os.replace(tmp,cache/p.name)
    print('Đã khôi phục checkpoint:',hits[0],flush=True)

def training_parallel(model,device):
    """Wrap only the epoch computation. Optimizer/checkpoints retain the original module."""
    if torch.device(device).type != 'cuda' or len(TRAIN_GPU_IDS) < 2:
        return model
    if torch.cuda.device_count() <= max(TRAIN_GPU_IDS):
        raise RuntimeError('Configured training GPUs are no longer visible')
    if TRAIN_GPU_IDS[0] != 0 or len(set(TRAIN_GPU_IDS)) != len(TRAIN_GPU_IDS):
        raise ValueError('Training GPU list must start at cuda:0 with unique IDs')
    if next(model.parameters()).device != torch.device('cuda:0'):
        raise RuntimeError('Original model must be on cuda:0 before DataParallel')
    return nn.DataParallel(model,device_ids=TRAIN_GPU_IDS,output_device=TRAIN_GPU_IDS[0])


ACCUM_STEPS=2
RAM_STOP=.85
RAM_WARN=.75

class MemoryBudgetReached(KaggleBudgetReached):
    pass

def ram_snapshot():
    import psutil
    v=psutil.virtual_memory()
    choices=[(int(v.total-v.available),int(v.total),'system')]
    for base,usage,limit in [('/sys/fs/cgroup','memory.current','memory.max'),('/sys/fs/cgroup/memory','memory.usage_in_bytes','memory.limit_in_bytes')]:
        try:
            base=Path(base); used=int((base/usage).read_text()); cap=int((base/limit).read_text())
            stat=dict(line.split() for line in (base/'memory.stat').read_text().splitlines())
            inactive=int(stat.get('total_inactive_file',stat.get('inactive_file',0)))
            if 0<cap<2**60: choices.append((max(0,used-inactive),cap,'cgroup'))
        except (OSError,ValueError): pass
    used,cap,src=max(choices,key=lambda a:a[0]/a[1]); return used/cap,used/2**30,cap/2**30,src

def memory_guard(where,verbose=False):
    ratio,used,cap,src=ram_snapshot()
    if verbose or ratio>=RAM_WARN:
        print(f'RAM {where}: {used:.2f}/{cap:.2f} GiB ({ratio:.1%}, {src})',flush=True)
    if ratio>=RAM_STOP:
        raise MemoryBudgetReached(f'RAM {ratio:.1%} tại {where}; dừng an toàn, giữ epoch hoàn tất gần nhất.')

def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError,AttributeError): pass

def pass_epoch_v313(model,loader,device,opt=None,scaler=None,weight=None,gamma=0.,smoothing=0.):
    train=opt is not None; model.train(train); total=0.; ys=[]; preds=[]; amp=torch.device(device).type=='cuda'
    accum=max(1,ACCUM_STEPS) if train else 1
    if train:
        opt.zero_grad(set_to_none=True)
        # model.train() recursively switches BN back on. Keep frozen BN in eval mode.
        core=model.module if isinstance(model,nn.DataParallel) else model
        if not isinstance(getattr(core,'core',core),CustomCNN):
            for m in core.modules():
                if isinstance(m,nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()): m.eval()
    with torch.set_grad_enabled(train):
        for i,(x,y) in enumerate(loader):
            if i%16==0:
                memory_guard('batch '+str(i))
                if budget_reached(): raise KaggleBudgetReached('Hết ngân sách giữa epoch; giữ checkpoint epoch trước.')
            x,y=x.to(device),y.to(device)
            with torch.autocast(device_type='cuda',dtype=torch.float16) if amp else nullcontext(): logits=model(x)
            loss=loss_for(logits,y,weight if train else None,gamma if train else 0.,smoothing if train else 0.)
            if train:
                window=min(accum,len(loader)-(i//accum)*accum)
                scaler.scale(loss/window).backward()
                if (i+1)%accum==0 or i+1==len(loader):
                    scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),5.); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            total+=loss.item()*len(y); ys.extend(y.cpu().tolist()); preds.extend(logits.argmax(1).detach().cpu().tolist())
            del x,y,logits,loss
    if not ys: raise ValueError('Empty loader')
    return dict(loss=total/len(ys),accuracy=accuracy_score(ys,preds),macro_f1=f1_score(ys,preds,labels=range(4),average='macro',zero_division=0))

def fit_v30(model,dl,device,epochs,lr,stage,weight,gamma,cache_path,seed,patience=5,save_every=1):
    if stage in ('partial','full'):
        groups=[{'params':[p for p in model.features.parameters() if p.requires_grad],'lr':lr},{'params':model.classifier.parameters(),'lr':lr*4}]
    else: groups=[{'params':[p for p in model.parameters() if p.requires_grad],'lr':lr}]
    opt=torch.optim.AdamW(groups,weight_decay=1e-4); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2)
    scaler=torch.amp.GradScaler('cuda',enabled=torch.device(device).type=='cuda'); best=-1.; state=None; stale=0; hist=[]; start=1
    cache_path=Path(cache_path)
    if cache_path.is_file():
        c=torch.load(cache_path,map_location='cpu',weights_only=True); model.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); sched.load_state_dict(c['scheduler']); scaler.load_state_dict(c['scaler']); best=c['best']; state=c['best_state']; stale=c['stale']; hist=c['history']; start=c['epoch']+1
        print('Resume',stage,'from epoch',start,flush=True)
        del c; cleanup_memory()
    parallel_model=training_parallel(model,device)
    for ep in range(start,epochs+1):
        if stale>=patience: break
        if budget_reached(): raise KaggleBudgetReached('Hết thời lượng trước epoch tiếp theo.')
        seed_all(seed+ep); dl['train'].generator.manual_seed(seed+ep)
        memory_guard(stage+' epoch '+str(ep),True)
        started=time.perf_counter()
        gpu_ids=TRAIN_GPU_IDS if torch.device(device).type=='cuda' else []
        for gid in gpu_ids: torch.cuda.reset_peak_memory_stats(gid)
        try:
            tr=pass_epoch_v313(parallel_model,dl['train'],device,opt,scaler,weight,gamma,.03 if gamma==0 else 0.)
            va=pass_epoch_v313(parallel_model,dl['val'],device)
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError('GPU thiếu VRAM. Hãy lưu Output đã có và giảm BATCH_SIZE (12→8→6), sau đó chạy phiên mới. Thay đổi batch tạo fingerprint mới để tránh resume sai cấu hình.') from exc
        for gid in gpu_ids: torch.cuda.synchronize(gid)
        elapsed=time.perf_counter()-started
        peaks={f'gpu{gid}_peak_gib':torch.cuda.max_memory_allocated(gid)/1024**3 for gid in gpu_ids}
        score=float(va['macro_f1']); sched.step(score)
        ram_ratio,ram_gib,ram_cap,ram_src=ram_snapshot()
        hist.append({'ram_ratio':ram_ratio,'ram_used_gib':ram_gib,'ram_limit_gib':ram_cap,'stage':stage,'epoch':ep,'lr':opt.param_groups[0]['lr'],'epoch_seconds':elapsed,**peaks,**{'train_'+k:float(v) for k,v in tr.items()},**{'val_'+k:float(v) for k,v in va.items()}})
        if score>best+1e-6: best=score; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
        else: stale+=1
        print(stage,ep,'train loss',round(tr['loss'],4),'val macro F1',round(score,4),'seconds',round(elapsed,1),'peak GPU GiB',{k:round(v,2) for k,v in peaks.items()},flush=True)
        stop=budget_reached()
        if ep%save_every==0 or ep==epochs or stale>=patience or stop:
            tmp=cache_path.with_suffix('.tmp'); torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),'best':best,'best_state':state,'stale':stale,'history':hist,'epoch':ep},tmp); os.replace(tmp,cache_path)
        cleanup_memory()
        memory_guard(stage+' after checkpoint',True)
        if stop: raise KaggleBudgetReached(f'Đã lưu {stage} epoch {ep}; tiếp tục ở phiên sau.')
    if state is None: raise RuntimeError('No valid checkpoint')
    del parallel_model,opt,sched,scaler
    model.load_state_dict(state); del state; cleanup_memory(); return hist,best

@torch.inference_mode()
def collect_probs(model,df,device,batch=8):
    plain=[]; flipped=[]; model.eval()
    for i,(x,_) in enumerate(DataLoader(RoadDataset(df),batch_size=batch,shuffle=False)):
        if i%16==0:
            memory_guard('collect validation')
            if budget_reached(): raise KaggleBudgetReached('Hết ngân sách suy luận Validation')
        x=x.to(device); p=model(x).float().softmax(1); q=model(x.flip(-1)).float().softmax(1); plain.append(p.cpu().numpy()); flipped.append(((p+q)/2).cpu().numpy())
    return np.concatenate(plain),np.concatenate(flipped)

def nll(p,y): return float(-np.log(np.clip(p[np.arange(len(y)),y],1e-9,1)).mean())
def ece(p,y,bins=15):
    conf=p.max(1); correct=p.argmax(1)==y; ans=0.
    for i in range(bins):
        mask=(conf>=i/bins)&((conf<(i+1)/bins) if i<bins-1 else (conf<=1))
        if mask.any(): ans+=mask.mean()*abs(correct[mask].mean()-conf[mask].mean())
    return float(ans)
def temp_scale(p,t):
    z=np.log(np.clip(p,1e-9,1))/t; z-=z.max(1,keepdims=True); z=np.exp(z); return z/z.sum(1,keepdims=True)

def choose_ensemble(predictions,y):
    # TTA policy, shortlist and convex weights chosen on validation only.
    candidates=[]
    def add(parts,p):
        f=float(f1_score(y,p.argmax(1),labels=range(4),average='macro',zero_division=0)); candidates.append((f,float(accuracy_score(y,p.argmax(1))),-nll(p,y),parts,p))
    for name,(p,q) in predictions.items():
        add([(name,False,1.)],p); add([(name,True,1.)],q)
    singles=sorted(candidates,key=lambda x:x[:3],reverse=True); top=[]
    for item in singles:
        if item[3][0][0] not in [x[0] for x in top]: top.append(item[3][0])
        if len(top)==3: break
    if len(top)>=2:
        for units in product(range(5),repeat=len(top)):
            if sum(units)!=4 or sum(u>0 for u in units)<2: continue
            parts=[(n,t,u/4) for (n,t,_),u in zip(top,units) if u]; p=sum(w*predictions[n][int(t)] for n,t,w in parts); add(parts,p)
    # Prefer simpler candidate on exact ties.
    best=max(candidates,key=lambda x:(*x[:3],-len(x[3]))); p=best[4]
    temps=np.exp(np.linspace(np.log(.35),np.log(4),101)); t=float(min(temps,key=lambda t:nll(temp_scale(p,t),y)))
    calibrated=temp_scale(p,t)
    table=pd.DataFrame([{'members':json.dumps(x[3]),'validation_macro_f1':x[0],'validation_accuracy':x[1],'validation_nll':-x[2]} for x in candidates]).sort_values('validation_macro_f1',ascending=False)
    return best[3],t,{'validation_macro_f1':best[0],'validation_accuracy':best[1],'validation_nll_before':nll(p,y),'validation_nll_after':nll(calibrated,y),'validation_ece_before':ece(p,y),'validation_ece_after':ece(calibrated,y),'temperature':t},table

class CalibratedEnsemble(nn.Module):
    def __init__(self,members,parts,temperature):
        super().__init__(); self.members=nn.ModuleList(members); self.parts=parts; self.temperature=float(temperature)
    def uncalibrated(self,x):
        result=0
        for m,part in zip(self.members,self.parts):
            p=m(x).float().softmax(1)
            if part['tta']: p=(p+m(x.flip(-1)).float().softmax(1))/2
            result=result+float(part['weight'])*p
        return result
    def forward(self,x): return self.uncalibrated(x).clamp_min(1e-9).log()/self.temperature

_load_single_v30=load_model
_gradcam_single_v30=gradcam

def load_model(path,device='cpu'):
    path=Path(path)
    if path.suffix=='.json':
        spec=json.loads(path.read_text()); assert spec['image_size']==SIZE and spec['classes']==CLASSES
        members=[_load_single_v30(path.parent/part['checkpoint'],device) for part in spec['parts']]
        return CalibratedEnsemble(members,spec['parts'],spec['temperature']).to(device).eval()
    return _load_single_v30(path,device)

def gradcam(model,image,device='cpu',target=None):
    if not isinstance(model,CalibratedEnsemble): return _gradcam_single_v30(model,image,device,target)
    image=ImageOps.exif_transpose(image).convert('RGB'); x=transform()(image).unsqueeze(0).to(device)
    with torch.inference_mode(): p=model(x).softmax(1)[0].cpu().numpy()
    idx=int(p.argmax()) if target is None else int(target); heat=np.zeros((image.height,image.width),dtype=np.float32)
    for m,part in zip(model.members,model.parts):
        _,_,h=_gradcam_single_v30(m,image,device,idx)
        if part['tta']:
            _,_,hf=_gradcam_single_v30(m,ImageOps.mirror(image),device,idx); h=(h+hf[:,::-1])/2
        heat+=float(part['weight'])*h
    heat=np.clip(heat,0,1); color=(plt.get_cmap('jet')(heat)[...,:3]*255).astype('uint8'); alpha=.45*heat[...,None]; overlay=np.uint8(np.asarray(image)*(1-alpha)+color*alpha)
    return p,Image.fromarray(overlay),heat

# Use small eval batches for T4 memory. Existing evaluation exports per-class metrics and confusion.
def train_models_v30(df,out,device,seed,batch,epochs_custom,epochs_head,epochs_fine,epochs_full,cache,variants,roi_prob=.25,workers=0,only_candidate=None,finalize=True):
    import platform, torchvision, sklearn
    out=Path(out); cache=Path(cache); counts=df[df.split=='train'].label.value_counts().reindex(range(4)).to_numpy()
    config=dict(version=V30_VERSION,parallelism='DataParallel' if torch.device(device).type=='cuda' and len(TRAIN_GPU_IDS)>1 else 'single',training_gpu_ids=TRAIN_GPU_IDS if torch.device(device).type=='cuda' else [],training_gpu_names=[torch.cuda.get_device_name(i) for i in TRAIN_GPU_IDS] if torch.device(device).type=='cuda' else [],workers=workers,accum_steps=ACCUM_STEPS,seed=seed,batch=batch,image_size=SIZE,epochs_custom=epochs_custom,epochs_head=epochs_head,epochs_fine=epochs_fine,epochs_full=epochs_full,roi_prob=roi_prob,variants=variants,train_class_counts=counts.tolist(),torch=str(torch.__version__),torchvision=torchvision.__version__,sklearn=sklearn.__version__,device=str(device),hardware=torch.cuda.get_device_name(0) if torch.device(device).type=='cuda' else platform.machine())
    fp=hashlib.sha256((json.dumps(config,sort_keys=True)+df[['pixel_sha','label','split','boxes','label_quality']].sort_values('pixel_sha').to_csv(index=False)+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()[:20]; config['fingerprint']=fp; cache=cache/fp; cache.mkdir(parents=True,exist_ok=True); (out/'run_config.json').write_text(json.dumps(config,indent=2)); print('Checkpoint cache:',cache,flush=True)
    restore_kaggle_cache(cache,fp)
    if only_candidate=='__probe__': return None,pd.DataFrame()
    val=df[df.split=='val'].reset_index(drop=True); y=val.label.to_numpy(); selection=[]; predictions={}
    for spec in variants:
        if only_candidate is not None and spec[0]!=only_candidate: continue
        if budget_reached(): raise KaggleBudgetReached('Hết thời lượng trước ứng viên tiếp theo.')
        label,arch,gamma,exponent,lr=spec; slug=label.replace(' ','_'); path=out/f'{slug}.pt'; done=cache/f'{slug}.json'; histfile=cache/f'{slug}_history.csv'
        if done.is_file() and histfile.is_file() and (cache/path.name).is_file():
            item=json.loads(done.read_text()); shutil.copy2(cache/path.name,path); hist=pd.read_csv(histfile).to_dict('records'); plot_history(hist,out/f'{slug}_history.png'); model=load_model(path,device); print('Reuse completed',label,flush=True)
        else:
            if finalize: raise RuntimeError(f'Chưa có checkpoint hoàn tất: {label}')
            memory_guard('before '+label,True)
            seed_all(seed); dl=loaders(df,batch,seed,roi_prob,workers)
            # A resume checkpoint contains all weights; avoid downloading ImageNet again.
            # If only a later stage exists but earlier checkpoints are missing, do not silently train randomly.
            head_available=(cache/f'{slug}_head_resume.pt').is_file() or (cache/f'{slug}_head_stage.pt').is_file()
            try: model=build(arch,pretrained=not arch.startswith('Custom CNN') and not head_available).to(device)
            except Exception as exc:
                raise RuntimeError(f'Không thể khởi tạo {arch}. Bật Internet trên Kaggle để tải ImageNet, kiểm tra CUDA/VRAM. Không thay bằng trọng số ngẫu nhiên.') from exc
            w=(counts.sum()/(4*counts))**exponent; weight=torch.tensor(w/w.mean(),dtype=torch.float32,device=device)
            stages=[('custom',epochs_custom,lr)] if arch.startswith('Custom CNN') else [('head',epochs_head,lr),('partial',epochs_fine,lr*.03),('full',epochs_full,lr*.008)]
            hist=[]; best=-1.; best_state=None
            for j,(stage,n,rate) in enumerate(stages):
                if n<=0: continue
                if stage!='custom': model.set_stage(False if stage=='head' else ('full' if stage=='full' else True))
                stage_done=cache/f'{slug}_{stage}_stage.pt'
                if stage_done.is_file():
                    sd=torch.load(stage_done,map_location='cpu',weights_only=True); model.load_state_dict(sd['weights']); h=sd['history']; s=sd['score']; del sd
                else:
                    h,s=fit_v30(model,dl,device,n,rate,stage,weight,gamma,cache/f'{slug}_{stage}_resume.pt',seed+j*1000)
                    tmp=stage_done.with_suffix('.tmp'); torch.save({'weights':{k:v.detach().cpu() for k,v in model.state_dict().items()},'history':h,'score':s},tmp); os.replace(tmp,stage_done)
                    (cache/f'{slug}_{stage}_resume.pt').unlink(missing_ok=True)
                hist+=h; cleanup_memory()
                if s>best: best=s; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else: model.load_state_dict(best_state)
            model.load_state_dict(best_state); save_model(model,arch,path); plot_history(hist,out/f'{slug}_history.png')
            item={'model':label,'validation_macro_f1':best,'checkpoint':path.name}; tmp=cache/(path.name+'.tmp'); shutil.copy2(path,tmp); os.replace(tmp,cache/path.name); pd.DataFrame(hist).to_csv(histfile,index=False); tmp_done=done.with_suffix('.tmp'); tmp_done.write_text(json.dumps(item)); os.replace(tmp_done,done); del dl,best_state,weight
            for pattern in (f'{slug}_*_resume.pt',f'{slug}_*_stage.pt'):
                for f in cache.glob(pattern): f.unlink()
        if not finalize:
            del model; cleanup_memory(); return None,pd.DataFrame([item])
        p,q=collect_probs(model,val,device,min(batch,4)); predictions[label]=(p,q); item['validation_macro_f1_tta']=float(f1_score(y,q.argmax(1),labels=range(4),average='macro',zero_division=0)); selection.append(item); del model; cleanup_memory()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    pd.DataFrame(selection).to_csv(out/'validation_selection.csv',index=False)
    if budget_reached(): raise KaggleBudgetReached('Đã lưu các mô hình; đánh giá tổng hợp ở phiên tiếp theo.')
    parts,t,cal,grid=choose_ensemble(predictions,y); grid.to_csv(out/'ensemble_validation_search.csv',index=False); (out/'calibration_validation.json').write_text(json.dumps(cal,indent=2))
    ckpts={x['model']:x['checkpoint'] for x in selection}; spec={'classes':CLASSES,'image_size':SIZE,'temperature':t,'parts':[{'name':n,'tta':tta,'weight':w,'checkpoint':ckpts[n]} for n,tta,w in parts]}; (out/'ensemble.json').write_text(json.dumps(spec,indent=2)); best={'model':'V3 Selected','checkpoint':'ensemble.json','validation_macro_f1':cal['validation_macro_f1'],'parts':spec['parts'],'temperature':t}; (out/'selected_model.json').write_text(json.dumps(best,indent=2)); print('Frozen selection:',best,flush=True)
    # Test only after all candidates, blending weights and temperature are fixed.
    test=df[df.split=='test'].reset_index(drop=True); results=[]
    for item in selection+[best]:
        memory_guard('test '+item['model'],True)
        if budget_reached(): raise KaggleBudgetReached('Hết thời gian trước đánh giá Test tiếp theo')
        path=out/item['checkpoint']; model=load_model(path,device); row=evaluate(model,test,device,item['model'],out,path)
        if isinstance(model,CalibratedEnsemble): row['size_mb']=sum((out/p['checkpoint']).stat().st_size for p in spec['parts'])/1e6
        pred=pd.read_csv(out/f"{item['model'].replace(' ','_')}_predictions.csv"); pp=pred[[f'p_{i}' for i in range(4)]].to_numpy(); yy=pred.label.to_numpy(); row.update(nll=nll(pp,yy),ece=ece(pp,yy)); results.append(row)
        if item==best: error_gallery(model,test,device,out,item['model'])
        del model; cleanup_memory()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    compare=pd.DataFrame(results); compare.to_csv(out/'comparison.csv',index=False)
    if (out/'v23_reference.csv').exists(): pd.concat([pd.read_csv(out/'v23_reference.csv').assign(version='V2.3'),compare.assign(version='V3.1.3')],ignore_index=True).to_csv(out/'version_comparison.csv',index=False)
    return best,compare
