"""Verify the installed index against the archive, without pinning concerns to answers."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/"scripture"))
from bible_index import corpus, load_model
from search import Bible
import numpy as np

rows,_=corpus()
bible=Bible()
assert bible.rows==[r for r in rows if r[2].strip()]
assert len(bible.vectors)==len(bible.rows)
assert np.allclose(np.linalg.norm(bible.vectors,axis=1),1,atol=.001)
# One independently encoded sample per book, plus the last verse.
samples=list({b:i for i,(b,_,_) in enumerate(bible.rows)}.values())
samples.insert(0,0)
model=load_model()
encoded=model.encode([bible.rows[i][2] for i in samples],normalize_embeddings=True)
similarities=encoded @ bible.vectors.T
for line,i in enumerate(samples):
    assert similarities[line,i]>.999
    assert similarities[line,i] >= similarities[line].max()-.001
    verse=bible.passage(i)
    assert verse["text"]==bible.rows[i][2]
    assert [bible.rows[i][1].split(":")[1],verse["text"]] in bible.chapters[bible.rows[i][0], bible.rows[i][1].split(":")[0]]
print(len(bible.rows),"searchable verses across",len(bible.books),"books.",len(samples),"independent embeddings matched.")
print(bible.passage(0)["reference"],bible.passage(-1)["reference"])

