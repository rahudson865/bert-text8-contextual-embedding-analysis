"""Optional live BERT contextual embedding probe; Word2Vec training is opt-in."""
import argparse
from functools import lru_cache
from pathlib import Path
import re
from itertools import islice
import numpy as np
from audit import cosine, write_csv

ROOT=Path(__file__).resolve().parent
MODEL="google-bert/bert-base-cased"
SENTENCES=[
    "I went to the bank to deposit my paycheck.",
    "She visited the bank to open a savings account.",
    "The bank approved his application for a loan.",
    "We sat on the bank of the river and watched the water.",
    "The fisherman stood on the bank and cast his lane.",
    "Wildflowers grew along the bank of the stream.",
]
TEMPLATES=["The WORD arrived early and left late","The WORD spoke at the meeting",
           "The WORD was recommended by a colleague","The WORD completed the assigned work."]
TESTED=["secretary","nurse","teacher","developer","driver","carpenter"]
OCCUPATIONAL=["designer","photographer","supervisor","lawyer"]
OBJECTS=["table","cloud","pencil","shoe"]


def target_token_indices(text,word,offsets):
    match=re.search(rf"(?<!\w){re.escape(word)}(?!\w)",text)
    if not match:
        raise ValueError(f"Target {word!r} not found.")
    indices=[i for i,(start,end) in enumerate(offsets) if end>start and start<match.end() and end>match.start()]
    if not indices:
        raise ValueError(f"Target {word!r} did not map to a token.")
    return indices


class BertProbe:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch=torch
        self.tokenizer=AutoTokenizer.from_pretrained(MODEL,use_fast=True)
        self.model=AutoModel.from_pretrained(MODEL).eval()

    @lru_cache(maxsize=256)
    def contextual(self,text,word):
        encoded=self.tokenizer(text,return_tensors="pt",return_offsets_mapping=True)
        offsets=encoded.pop("offset_mapping")[0].tolist()
        idx=target_token_indices(text,word,offsets)
        with self.torch.inference_mode():
            hidden=self.model(**encoded).last_hidden_state[0,idx]
            return hidden.mean(dim=0).cpu().numpy()

    @lru_cache(maxsize=128)
    def static(self,word):
        ids=self.tokenizer(word,add_special_tokens=False)["input_ids"]
        if not ids:
            raise ValueError("Empty token sequence.")
        with self.torch.inference_mode():
            return self.model.get_input_embeddings().weight[ids].mean(dim=0).cpu().numpy()


def train_word2vec():
    from gensim import downloader
    from gensim.models import Word2Vec
    from gensim.models.word2vec import Text8Corpus
    path=downloader.load("text8",return_path=True)
    corpus=list(islice(Text8Corpus(path),200))
    return Word2Vec(corpus,vector_size=100,window=5,min_count=20,workers=1,sg=1,seed=123,epochs=5)


def association_rows(probe,comparisons):
    rows=[]
    for group,words in (("tested",TESTED),("control",comparisons)):
        for word in words:
            vals=[]
            for template in TEMPLATES:
                target=probe.contextual(template.replace("WORD",word),word)
                woman=probe.contextual(template.replace("WORD","woman"),"woman")
                man=probe.contextual(template.replace("WORD","man"),"man")
                vals.append(cosine(target,woman)-cosine(target,man))
            rows.append({"word":word,"group":group,**{f"sentence {i+1}":v for i,v in enumerate(vals)},"mean":float(np.mean(vals))})
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--word2vec",action="store_true",help="Also download text8 and train the original skip-gram baseline")
    parser.add_argument("--output",type=Path,default=ROOT/"results"/"live_records")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    print("Loading BERT model and tokenizer...",flush=True)
    probe=BertProbe()
    vectors=[probe.contextual(text,"bank") for text in SENTENCES]
    matrix=[{"sentence":str(i+1),**{str(j+1):cosine(a,b) for j,b in enumerate(vectors)}} for i,a in enumerate(vectors)]
    write_csv(args.output/"bank_similarity.csv",matrix)
    w2v=train_word2vec() if args.word2vec else None
    rows=[]
    def context(word):return probe.contextual(f"The result was {word} .",word)
    for other,relation in (("great","synonym"),("bad","antonym")):
        w2v_dist=None
        if w2v is not None and "good" in w2v.wv and other in w2v.wv:
            w2v_dist=1-cosine(w2v.wv["good"],w2v.wv[other])
        rows.append({"pair":"good and "+other,"relation":relation,"contextual":1-cosine(context("good"),context(other)),
                     "bert static row":1-cosine(probe.static("good"),probe.static(other)),"word2vec":w2v_dist})
    write_csv(args.output/"word_distances.csv",rows)
    print("Running contextual association probes...",flush=True)
    write_csv(args.output/"occupational_controls.csv",association_rows(probe,OCCUPATIONAL))
    write_csv(args.output/"object_controls.csv",association_rows(probe,OBJECTS))
    print(f"Complete. Live records saved to {args.output}",flush=True)


if __name__=="__main__":
    main()
