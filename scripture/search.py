"""Rank every nonempty verse in the installed edition by semantic similarity."""
import json
import os
import sys
from collections import defaultdict
from functools import lru_cache
import numpy as np
from bible_index import corpus, load_model, root
from local_generation import interpret, explain

class Bible:
    def __init__(self):
        rows, path = corpus()
        self.books = json.loads((root/"books.json").read_text())
        index = np.load(path, mmap_mode="r", allow_pickle=False)
        if len(rows) != len(index):
            raise ValueError("Incomplete scripture index")
        valid = [i for i, (_,_,text) in enumerate(rows) if text.strip()]
        self.rows = [rows[i] for i in valid]
        self.vectors = index[valid]
        self.chapters = defaultdict(list)
        for book, ref, text in self.rows:
            chapter, number = ref.split(":")
            self.chapters[book,chapter].append([number,text])
        if set(self.books) != {b for b,_,_ in self.rows}:
            raise ValueError("Book metadata differs from source")

    def passage(self, i):
        code, ref, text = self.rows[i]
        return dict(kind="verse",reference=f"{self.books[code]} {ref}",text=text,
                    chapter=self.chapters[code,ref.split(":")[0]],
                    translation="World English Bible (WEB)")

    def rank(self, model, message, groups):
        # A single matrix multiplication compares every query vector to every verse.
        terms = [term for group in groups for term in group]
        encoded = model.encode([message, *terms], normalize_embeddings=True)
        scores = self.vectors @ encoded.T
        direct = scores[:,0]
        if not all(groups) or not groups or direct.max() > .95:
            return direct, direct
        split = 1 + len(groups[0])
        concern = scores[:,1:split].mean(axis=1)
        guidance = scores[:,split:].mean(axis=1)
        # Average within each group so a longer list cannot dominate the ranking.
        combined = np.average([direct,concern,guidance],axis=0,weights=[1,2,2])
        # Speech introductions often match a name but contain no guidance.
        combined[[text.endswith(":") for _,_,text in self.rows]] *= .7
        combined[guidance < float(os.getenv("MIN_GUIDANCE_SCORE",".15"))] = 0
        return combined, direct

@lru_cache(maxsize=1)
def open_bible(stamp):
    return Bible()

def search(message, model):
    from bible_index import archive
    bible = open_bible(archive.stat().st_mtime_ns)
    try:
        groups = interpret(message)
    except Exception:
        groups = []
    scores, direct = bible.rank(model,message,groups)
    best = int(scores.argmax())
    if direct[best] < .95:
        if groups and len(groups[0])<2:
            return {"kind":"clarify" if len(message.split())<5 else "none"}
        if scores[best] < float(os.getenv("MIN_VERSE_SCORE",".22")) or direct[best]<.15:
            return {"kind":"none"}
    return explain(bible.passage(best),message)

if __name__=="__main__":
    model = load_model()
    for line in sys.stdin:
        try:
            result=search(json.loads(line),model)
        except Exception:
            result={"kind":"error"}
        print(json.dumps(result),flush=True)
        del line,result

