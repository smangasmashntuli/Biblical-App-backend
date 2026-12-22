"""Mean pooling for the existing MiniLM index without loading the training libraries."""
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from local_generation import MODELS

class Encoder:
    def __init__(self):
        options=ort.SessionOptions()
        options.intra_op_num_threads=2
        self.runtime=ort.InferenceSession(str(MODELS/"mini.onnx"),options,providers=["CPUExecutionProvider"])
        self.tokenizer=Tokenizer.from_file(str(MODELS/"tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()

    def encode(self,texts,normalize_embeddings=True,batch_size=32,**kwargs):
        single=isinstance(texts,str)
        if single:
            texts=[texts]
        chunks=[]
        for i in range(0,len(texts),batch_size):
            batch=self.tokenizer.encode_batch(list(texts[i:i+batch_size]))
            inputs={name:np.asarray([getattr(t,field) for t in batch],dtype=np.int64)
                for name,field in [("input_ids","ids"),("attention_mask","attention_mask"),("token_type_ids","type_ids")]}
            tokens=self.runtime.run(None,inputs)[0]
            mask=inputs["attention_mask"][:,:,None].astype(np.float32)
            vectors=(tokens*mask).sum(axis=1)/mask.sum(axis=1)
            if normalize_embeddings:
                vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-9)
            chunks.append(vectors)
        result=np.concatenate(chunks)
        return result[0] if single else result
