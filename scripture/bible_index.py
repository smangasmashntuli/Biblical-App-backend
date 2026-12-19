import hashlib, zipfile, os
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
archive=root/'web.zip'
encoder='sentence-transformers/all-MiniLM-L6-v2'
def corpus():
    with zipfile.ZipFile(archive) as z:
        data=z.read('eng-web_vpl.txt')
    rows=[line.split(' ',2) for line in data.decode('utf-8-sig').splitlines()]
    return rows,root/('MiniLM-'+hashlib.sha256(data).hexdigest()+'.npy')
def load_model():
    import torch
    torch.set_num_threads(3)
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(encoder,local_files_only=True,device='cpu')
if __name__=='__main__':
    rows,path=corpus()
    model=load_model()
    order=sorted(range(len(rows)),key=lambda i:len(rows[i][2]))
    out=np.empty((len(rows),384),dtype='float32')
    for n in range(0,len(order),1024):
        batch=order[n:n+1024]
        out[batch]=model.encode([rows[i][2] for i in batch],batch_size=64,normalize_embeddings=True,show_progress_bar=False)
        print(n+len(batch),flush=True)
    assert np.allclose(np.linalg.norm(out,axis=1),1,atol=.001)
    np.save(path.with_suffix('.tmp.npy'),out)
    os.replace(path.with_suffix('.tmp.npy'),path)
