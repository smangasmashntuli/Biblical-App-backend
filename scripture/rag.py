"""Local hybrid retrieval. Only Scripture vectors and model weights persist."""
import re
from functools import lru_cache
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from local_generation import MODELS, MAX_PASSAGES, fields, STRING
from quality import review, review_meaning

@lru_cache(maxsize=1)
def ranker():
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    net=ort.InferenceSession(str(MODELS/"rank.onnx"),options,providers=["CPUExecutionProvider"])
    tok=Tokenizer.from_file(str(MODELS/"rank.json"))
    tok.enable_padding()
    tok.enable_truncation(max_length=256)
    return net,tok

def score_pairs(pairs):
    net,tok=ranker()
    values=[]
    for start in range(0,len(pairs),8):
        batch=tok.encode_batch(pairs[start:start+8])
        data={k:np.array([getattr(x,a) for x in batch],dtype=np.int64)
              for k,a in (("input_ids","ids"),("attention_mask","attention_mask"),("token_type_ids","type_ids"))}
        values.extend(net.run(None,data)[0].ravel())
    return np.asarray(values)

def retrieve(bible,model,message,extra=(),seeds=()):
    clauses=[s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',message) if len(s.split())>=4]
    queries=list(dict.fromkeys([message,*clauses[:2],*clauses[-1:],*extra]))
    vectors=model.encode(queries)
    sims=bible.vectors @ vectors.T
    hybrid=sims.copy()
    for col,q in enumerate(queries):
        for term in set(re.findall(r"[a-z]{4,}",q.lower())):
            for form in {term,term.rstrip("s"),term+"s"}:
                ids=bible.postings.get(form,[])
                if ids:
                    hybrid[ids,col]+=min(.12,.019*np.log(len(sims)/len(ids)))
    pool=list(dict.fromkeys(seeds))[:8]
    orders=np.argsort(hybrid,axis=0)[::-1]
    for raw in orders[:25].ravel():
        i=int(raw)
        if i not in pool and len(bible.rows[i][2].split())>=5:
            pool.append(i)
        if len(pool)==20:
            break
    if not pool:
        return []
    contexts=[bible.context(i) for i in pool]
    texts=[v["target"] for v in contexts]
    windows=[" ".join([*v["before"][-1:],v["target"],*v["after"][:1]]) for v in contexts]
    query=next((q for q in clauses if q.endswith("?")),message)
    raw,ctx=score_pairs([(query,t) for t in texts+windows]).reshape(2,-1)
    scores=.65*raw+.35*ctx+5*hybrid[pool].max(axis=1)
    if re.match(r"how (?:can|do|should|could) (?:i|we)\b",query,re.I):
        # Prefer practical instructions over accounts in the first person.
        scores+=np.array([1.8 if re.search(r"\byou(?:r)?\b",t,re.I) else 0 for t in texts])
    return [(pool[j],round(float(scores[j]),2),round(float(raw[j]),2),round(float(ctx[j]),2),round(float(max(sims[pool[j]])),2)) for j in np.argsort(scores)[::-1]]

def select(bible,model,message,ask):
    from perspectives import personal_conflict,perspectives
    from search import main_question,question_pool
    question=main_question(message)
    conflict=personal_conflict(message,model)
    seeds=[]
    profile={}
    expansions=[]
    if conflict:
        seeds=perspectives(bible,model,message,ask,expansions)
    elif question:
        seeds=question_pool(bible,model,question,ask,expansions)[:5]
    elif not message.strip().endswith("?"):
        profile=ask("Identify the primary emotion, the immediate problem and the positive spiritual virtues that could help. Single words only.",message,
                    fields(emotion=STRING,problem=STRING,virtues=STRING),75)
    ranked=retrieve(bible,model,message,seeds=seeds,extra=expansions or ([profile["problem"]] if profile.get("problem") else []))
    if not ranked or ranked[0][1]<-1 or ranked[0][-1]<.28:
        return []
    if seeds:
        # Require independent evidence for expansion hits. Keep the original
        # perspective order when both directional and contextual checks pass.
        positions={i:(score,raw,ctx,sim) for i,score,raw,ctx,sim in ranked}
        viable=[]
        for i in seeds:
            score,raw,ctx,similarity=positions[i]
            # A paraphrase can surface a different sense of an ambiguous word.
            # Do not fall through to a lower-ranked literal match on disagreement.
            if similarity>=.35 and (score>=-4 or similarity>=.53):
                viable.append(i)
        if conflict:
            return viable[:MAX_PASSAGES]
        return seeds[:1] if seeds[0] in viable else []
    if ranked[0][1]<0:
        return []
    primary=ranked[0][0]
    selected=[primary]
    emotion=profile.get("emotion","").strip()
    if emotion and len(emotion.split())<=3:
        need=f"When I feel {emotion} I trust in God"
        others=retrieve(bible,model,need)
        if others:
            i,score,raw,ctx,sim=others[0]
            # An expansion cannot establish relevance on its own.
            link=float(bible.vectors[i] @ model.encode(message+" "+emotion))
            if score>2 and link>.22 and bible.vectors[i]@bible.vectors[primary]<.78:
                selected.append(i)
    return selected

def unsupported(application):
    # Never turn the reader's fears or the speaker's experience into a forecast.
    return bool(re.search(
        r"\b(?:me|my|interpret your|will soon|foretell\w*|predicts?|divine warning|destined to|"
        r"symbolic meanings?|hidden messages?|omens?|premonitions?|will come to pass|"
        r"(?:follow|act on|interpret|decode|understand|discern|analyze|guided by|based on)"
        r"[^.!?]{0,45}\b(?:dreams?|visions?|signs?)|"
        r"(?:dreams?|visions?)\b[^.!?]{0,65}\b(?:guide|warning|message|reveal\w*|mean\w*|signs?))\b",
        application,re.I))

def grounded(model,source,meaning):
    texts=[meaning,source["target"]," ".join([*source["before"][-1:],source["target"],*source["after"][:1]])]
    vectors=model.encode(texts)
    return vectors[0]@vectors[1]>.24 and vectors[0]@vectors[2]>.16

def first_sentence(text):
    return re.split(r"(?<=[.!?])\s+",text.strip(),maxsplit=1)[0]

def explain(bible,model,message,indices,ask):
    from perspectives import personal_conflict
    conflict=personal_conflict(message,model)
    results=[]
    for position,i in enumerate(indices[:MAX_PASSAGES]):
        source=bible.context(i)
        try:
            # This call has no access to the reader's words or search expansions.
            context=source["before"][-1:]+source["after"][:1]
            meaning=ask("Explain the highlighted verse in fresh words. Give one sentence under 22 words. Describe the lesson or experience in third person. Never quote the verse.",
                        dict(verse=source["target"],context=context),None,60).strip()
            profile=dict(others="",longing="")
            meaning=first_sentence(meaning)
            if review_meaning(meaning,source,profile,message) or not grounded(model,source,meaning):
                meaning=ask("What principle does this verse teach? Explain it in one sentence in your own words, without quoting.",source["target"],None,45).strip()
                meaning=first_sentence(meaning)
                if review_meaning(meaning,source,profile,message) or not grounded(model,source,meaning):
                    continue
            prompt="Write one compassionate, practical suggestion in second person starting with You can. Support the person's boundaries. Do not interpret signs, claim divine intent or predict events. Under 30 words."
            if not conflict:
                prompt="Write a kind, practical suggestion in second person starting with You can. Connect the teaching to the person's concern. Do not predict outcomes or interpret signs. No promises. Under 30 words."
            followup="How can I process this hurt while keeping healthy boundaries?" if conflict else "How does this teaching answer my question?" if "?" in message else "How can I apply this teaching in a practical way?"
            if position:
                followup="What practical choice reflects this lesson while respecting my boundaries?" if conflict else "How can I respond to my feelings in light of this verse?"
            application=ask(prompt,
                dict(situation=message,teaching=meaning,question=followup),None,60).strip()
            sentences=re.split(r"(?<=[.!?])\s+",application)
            application=" ".join(s for s in sentences[:2] if s.endswith((".","!","?")))
            if unsupported(application) or re.search(r"\b(?:will|shall) (?:align|succeed|come to pass|reward|protect)\b",application,re.I):
                continue
            if conflict and re.search(r"\b(reconnect|contact|communicate with|reach out to|reconcile with|talk to|speak to) (?:your|him|her|them)\b",application,re.I):
                continue
            note=dict(meaning=meaning,application=application)
            if not all(v.endswith((".","!","?")) for v in note.values()):
                continue
            if review(note,source,dict(others="",longing=""),message,results):
                continue
            if re.search(r"\b(?:will happen|will come true|prophetic|a prophecy|a sign from God|God is warning|God is telling|God planned|God wants you|you deserve|sit with me|as an AI)\b",meaning+" "+application,re.I):
                continue
            verse=bible.passage(i)
            verse["commentary"]=note
            results.append(verse)
        except (TimeoutError,OSError,RuntimeError):
            break
        except (KeyError,ValueError,TypeError):
            continue
    return dict(kind="verse",passages=results) if results else dict(kind="clarify")

