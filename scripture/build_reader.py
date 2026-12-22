"""Build reader assets from the same edition and labels as semantic search."""
import json
from bible_index import corpus,root
from pathlib import Path
from collections import defaultdict
frontend = root.parents[1]/"frontend"
output = frontend/"public"/"bible"
output.mkdir(parents=True,exist_ok=True)
books=json.loads((root/"books.json").read_text())
rows,_=corpus()
data=defaultdict(dict)
for code,ref,text in rows:
    chapter,n=map(int,ref.split(":"))
    if text.strip():
        data[code].setdefault(chapter,[]).append([n,text])
catalog=[]
for code,chapters in data.items():
    file=output/(code+".json")
    file.write_text(json.dumps(chapters,ensure_ascii=False),encoding="utf8")
    catalog.append(dict(code=code,name=books[code],chapters=list(chapters)))
    assert json.loads(file.read_text(encoding="utf8"))=={str(c):v for c,v in chapters.items()}
assert set(data)==set(books)
(frontend/"src/app/catalog.json").write_text(json.dumps(catalog),encoding="utf8")
print(len(data),sum(map(len,data.values())),sum(len(v) for ch in data.values() for v in ch.values()))
