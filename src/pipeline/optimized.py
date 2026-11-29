import re, time, threading, os
from collections import defaultdict
from contextlib import nullcontext
import numpy as np
import torch
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, BitsAndBytesConfig
from .rag_chain import RAGPipeline as LegacyPipeline
ABSTAIN = "I could not find a sufficiently relevant answer in the provided documents."
ABSTENTION_PATTERN = re.compile(r"could not find|cannot find|not enough information|insufficient information|does not (state|mention|specify|provide|contain|indicate)|not (mentioned|specified|provided|stated)|cannot be determined|unable to determine|no information|not explicitly (stated|mentioned)|cannot answer|unanswerable", re.I)
def document_key(doc):
    m=doc.metadata
    return (m.get('source'),m.get('section_id'),m.get('paragraph_id'),m.get('page'),m.get('chunk_index'),doc.page_content)
def build_evidence_windows(passages):
    windows=[dict(text=p['text'],metadata=[p['metadata']]) for p in passages]
    for a in passages:
        for b in passages:
            x,y=a['metadata'],b['metadata']
            if all(x.get(k)==y.get(k) for k in ('source','section_id','paragraph_id','page')) and isinstance(x.get('chunk_index'),int) and y.get('chunk_index')==x['chunk_index']+1:
                windows.append(dict(text=a['text']+'\n'+b['text'],metadata=[x,y]))
    return windows[:20]
def lexical_tokens(text):
    return re.findall('\\w+', text.lower())

def assess_evidence(record, verification):
    if record['predicted_abstention']:
        return 'abstained'
    if not verification or not verification['claims']:
        return 'unverified'
    claims = verification['claims']
    if all((claim['entailment'] >= 0.8 for claim in claims)):
        return 'supported'
    if any((claim['contradiction'] >= 0.8 for claim in claims)):
        return 'potential_contradiction'
    return 'uncertain'

def is_abstention(text):
    return bool(ABSTENTION_PATTERN.search(text))

def extract_claims(answer):
    answer = re.sub('\\[(?:Source|Document|Page)[^\\]]*\\]', '', answer, flags=re.IGNORECASE)
    claims = re.split('(?<=[.!?])\\s+|\\n+', answer)
    claims = [re.sub('^\\s*(?:[-*]|\\d+[.)])\\s*', '', claim).strip() for claim in claims]
    return [claim for claim in claims if claim]

class OptimizedRAGPipeline(LegacyPipeline):
    def __init__(self, **kwargs):
        kwargs.setdefault('llm_model_name','google/gemma-2-2b-it')
        kwargs.setdefault('top_k',10)
        super().__init__(**kwargs)
        self.lock=threading.RLock()
        self.aux_device='cuda:1' if torch.cuda.device_count()>1 else 'cpu'
        self.reranker=None
        self.model=None
    @property
    def is_ready(self):
        return self.is_index_ready and self.model is not None and self.reranker is not None and getattr(self,'nli_model',None) is not None
    def _rebuild_retrievers(self):
        super()._rebuild_retrievers()
        self.indexes={'corpus':{'documents':self._chunks,'faiss':self._faiss_store._index,'bm25':BM25Okapi([lexical_tokens(d.page_content) for d in self._chunks])}}
    def load_llm(self):
        with self.lock:
            if self.is_ready: return
            if not torch.cuda.is_available(): raise RuntimeError('CUDA required for this 4-bit configuration')
            if self.model is None:
                self.tokenizer=AutoTokenizer.from_pretrained(self.llm_model_name)
                self.model=AutoModelForCausalLM.from_pretrained(self.llm_model_name,quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16),dtype=torch.float16,device_map={'':0},attn_implementation='eager')
                if self.adapter_path:
                    from peft import PeftModel
                    self.model=PeftModel.from_pretrained(self.model,self.adapter_path,is_trainable=False)
                self.model.eval()
            self.reranker=CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2',device=self.aux_device,max_length=512)
            self.NLI_DEVICE=self.aux_device
            name='cross-encoder/nli-MiniLM2-L6-H768'
            self.nli_tokenizer=AutoTokenizer.from_pretrained(name)
            self.nli_model=AutoModelForSequenceClassification.from_pretrained(name).to(self.NLI_DEVICE).eval()
            labels={v.lower():int(k) for k,v in self.nli_model.config.id2label.items()}
            self.ENTAILMENT_ID=labels['entailment']; self.CONTRADICTION_ID=labels['contradiction']; self.NEUTRAL_ID=labels['neutral']
            self._llm_pipeline=self.model
            self._tokenizer=self.tokenizer
    def get_context(self,question,top_k=None):
        return self.retrieve_optimized(question,'corpus',self.indexes,top_k or self.top_k)
    def query(self,question,top_k=None,mode='base'):
        if mode not in ('base','finetuned'): raise ValueError('Invalid mode')
        if mode=='finetuned' and not self.adapter_path: raise ValueError('Adapter not configured')
        with self.lock:
            if not self.is_ready: raise RuntimeError('Pipeline not ready')
            start=time.perf_counter()
            docs=self.get_context(question,top_k)
            context,selected=self.prepare_shared_context(question,docs)
            prompt=self.build_extraction_prompt(question,context)
            if not selected or self.count_tokens(prompt)>896:
                return dict(result=ABSTAIN,source_documents=[],verification_status='abstained',mode=mode,verification=None)
            manager=self.model.disable_adapter() if mode=='base' and self.adapter_path else nullcontext()
            with manager: result=self.generate_raw_v2(prompt)
            answer=result['prediction']
            record={'predicted_abstention':is_abstention(answer)}
            verification=None if record['predicted_abstention'] else self.verify_hypotheses(extract_claims(answer),build_evidence_windows([dict(text=d.page_content,metadata=d.metadata) for d in selected]))
            return dict(result=answer,source_documents=selected,verification_status=assess_evidence(record,verification),verification=verification,mode=mode,generation=result,total_seconds=time.perf_counter()-start)

    def build_training_prompt(self, question, context):
        prompt = f'Answer the question using only the provided context. Be concise and include all relevant facts. If the context does not contain enough information, say:\n{ABSTAIN}\n\nContext:\n{context}\n\nQuestion: {question}'
        return self.tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)

    def build_extraction_prompt(self, question, context):
        prompt = f'Answer the question using only the provided context.\nFollow these rules:\n1. Find the passage that directly answers the question.\n2. Give a short and precise answer.\n3. Preserve exact names, numbers and technical terms.\n4. For yes/no questions, begin with Yes or No.\n5. For list questions, include all supported items.\n6. Ignore unrelated passages.\n7. Do not invent information.\n8. Abstain only when the context does not support an answer.\n\nIf no answer is supported, say:\n{ABSTAIN}\n\nContext:\n{context}\n\nQuestion: {question}'
        return self.tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)

    def count_tokens(self, text):
        return len(self.tokenizer(text, add_special_tokens=False)['input_ids'])

    def prepare_shared_context(self, question, documents, token_budget=896):
        passages = []
        selected_documents = []
        for doc in documents:
            candidate = '\n\n'.join(passages + [doc.page_content])
            training_tokens = self.count_tokens(self.build_training_prompt(question, candidate))
            extraction_tokens = self.count_tokens(self.build_extraction_prompt(question, candidate))
            if max(training_tokens, extraction_tokens) <= token_budget:
                passages.append(doc.page_content)
                selected_documents.append(doc)
        context = '\n\n'.join(passages)
        return (context, selected_documents)

    def generate_raw_v2(self, prompt, max_new_tokens=128):
        inputs = self.tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to('cuda:0')
        input_tokens = inputs['input_ids'].shape[1]
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
        start = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0, pad_token_id=self.tokenizer.pad_token_id, use_cache=True)
        prediction = self.tokenizer.decode(outputs[0][input_tokens:], skip_special_tokens=True).strip()
        torch.cuda.synchronize(0)
        return {'prediction': prediction, 'input_tokens': input_tokens, 'output_tokens': outputs.shape[1] - input_tokens, 'latency_seconds': round(time.perf_counter() - start, 3), 'peak_vram_mib': round(torch.cuda.max_memory_allocated(0) / 1024 ** 2, 2)}

    def retrieve_optimized(self, question, paper_id, indexes, top_k=10, candidate_k=30):
        index = indexes[paper_id]
        documents = index['documents']
        candidate_k = min(candidate_k, len(documents))
        dense_results = index['faiss'].similarity_search(question, k=candidate_k)
        bm25_scores = index['bm25'].get_scores(lexical_tokens(question))
        bm25_order = np.argsort(-bm25_scores, kind='stable')[:candidate_k]
        sparse_results = [documents[int(i)] for i in bm25_order]
        fused_scores = defaultdict(float)
        document_lookup = {}
        for results in [dense_results, sparse_results]:
            for rank, doc in enumerate(results, start=1):
                key = document_key(doc)
                fused_scores[key] += 1.0 / (60 + rank)
                document_lookup[key] = doc
        ranked_keys = sorted(fused_scores, key=fused_scores.get, reverse=True)[:candidate_k]
        candidates = [document_lookup[key] for key in ranked_keys]
        pairs = [(question, doc.page_content) for doc in candidates]
        rerank_scores = np.asarray(self.reranker.predict(pairs, batch_size=16, show_progress_bar=False)).reshape(-1)
        reranked_order = np.argsort(-rerank_scores, kind='stable')[:top_k]
        results = []
        for i in reranked_order:
            doc = candidates[int(i)]
            results.append(Document(page_content=doc.page_content, metadata={**doc.metadata, 'reranker_score': float(rerank_scores[int(i)]), 'rrf_score': float(fused_scores[document_key(doc)])}))
        return results

    def nli_score_pairs(self, pairs, batch_size=16):
        results = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            premises = [p[0] for p in batch]
            hypotheses = [p[1] for p in batch]
            inputs = self.nli_tokenizer(premises, hypotheses, padding=True, truncation='only_first', max_length=512, return_tensors='pt').to(self.NLI_DEVICE)
            with torch.inference_mode():
                logits = self.nli_model(**inputs).logits
                probabilities = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            for scores in probabilities:
                results.append({'entailment': float(scores[self.ENTAILMENT_ID]), 'contradiction': float(scores[self.CONTRADICTION_ID]), 'neutral': float(scores[self.NEUTRAL_ID])})
        return results

    def verify_hypotheses(self, hypotheses, windows):
        if not hypotheses or not windows:
            return {'score': 0.0, 'claims': []}
        pairs = [(window['text'], hypothesis) for hypothesis in hypotheses for window in windows]
        scores = self.nli_score_pairs(pairs)
        claim_results = []
        for i, hypothesis in enumerate(hypotheses):
            start = i * len(windows)
            end = start + len(windows)
            claim_scores = scores[start:end]
            best_index = max(range(len(claim_scores)), key=lambda j: claim_scores[j]['entailment'])
            best = claim_scores[best_index]
            claim_results.append({'hypothesis': hypothesis, **best, 'evidence': windows[best_index]})
        return {'score': min((item['entailment'] for item in claim_results)), 'claims': claim_results}
