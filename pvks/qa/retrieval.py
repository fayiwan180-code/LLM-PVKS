"""
RAG 混合检索引擎
================
基于 chunks.json 构建 FAISS 稠密索引 + BM25 稀疏索引，
提供混合检索 + 交叉编码器重排序能力。
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 默认配置
DEFAULT_CHUNKS_PATH = "data/papers_chunks/chunks.json"
DEFAULT_INDEX_DIR = "rag_index"
DEFAULT_EMBEDDING_MODEL = "models/bge-m3"
DEFAULT_RERANKER_MODEL = "models/bge-reranker-v2-m3"
TOP_K_RETRIEVAL = 20
TOP_N_RERANK = 8
HYBRID_ALPHA = 0.6  # dense 权重; 1-alpha 为 BM25 权重


class ChunkStore:
    """管理原始 chunk 数据的加载与访问。"""

    def __init__(self, chunks_path: str = DEFAULT_CHUNKS_PATH):
        fp = (PROJECT_ROOT / chunks_path).resolve()
        logger.info("加载 chunks: %s", fp)
        with open(fp, encoding="utf-8") as f:
            self.chunks: List[Dict[str, Any]] = json.load(f)
        logger.info("共加载 %d 个 chunks", len(self.chunks))

    def get_texts(self) -> List[str]:
        return [c["text"] for c in self.chunks]

    def get_metadata(self, idx: int) -> Dict[str, Any]:
        return self.chunks[idx].get("metadata", {})

    def get_chunk(self, idx: int) -> Dict[str, Any]:
        return self.chunks[idx]

    def __len__(self) -> int:
        return len(self.chunks)


class BM25Index:
    """BM25 稀疏检索索引。"""

    def __init__(self, tokenized_corpus: Optional[List[List[str]]] = None):
        self.bm25 = None
        if tokenized_corpus is not None:
            self.build(tokenized_corpus)

    def build(self, tokenized_corpus: List[List[str]]):
        from rank_bm25 import BM25Okapi
        logger.info("构建 BM25 索引, %d 文档", len(tokenized_corpus))
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, tokenized_query: List[str], top_k: int = TOP_K_RETRIEVAL) -> List[Tuple[int, float]]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0]


def _tokenize_zh(text: str) -> List[str]:
    """中英文混合分词：jieba 分词 + 保留英文 token。"""
    import jieba
    return list(jieba.cut_for_search(text))


class DenseIndex:
    """FAISS 稠密向量检索索引。"""

    def __init__(self):
        self.index = None
        self.dimension = 0

    def build(self, embeddings: np.ndarray):
        import faiss
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        logger.info("构建 FAISS 索引, %d 向量, 维度 %d", embeddings.shape[0], self.dimension)

    def search(self, query_embedding: np.ndarray, top_k: int = TOP_K_RETRIEVAL) -> List[Tuple[int, float]]:
        if self.index is None:
            return []
        import faiss
        q = query_embedding.copy()
        faiss.normalize_L2(q)
        scores, indices = self.index.search(q, top_k)
        results = []
        for i, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx >= 0:
                results.append((int(idx), float(score)))
        return results

    def save(self, path: str):
        import faiss
        faiss.write_index(self.index, path)

    def load(self, path: str):
        import faiss
        self.index = faiss.read_index(path)
        self.dimension = self.index.d


class HybridRetriever:
    """
    混合检索器：BM25 + FAISS 稠密检索 + 交叉编码器重排序。

    使用流程:
        retriever = HybridRetriever(chunks_path="...")
        retriever.build_index(embedding_model_name="...")
        results = retriever.search("query text", top_k=20, top_n=5)
    """

    def __init__(
        self,
        chunks_path: str = DEFAULT_CHUNKS_PATH,
        index_dir: str = DEFAULT_INDEX_DIR,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
    ):
        self.chunks_path = chunks_path
        self.index_dir_path = (PROJECT_ROOT / index_dir).resolve()
        emb_path = (PROJECT_ROOT / embedding_model).resolve()
        self.embedding_model_name = str(emb_path) if emb_path.exists() else embedding_model
        reranker_path = (PROJECT_ROOT / reranker_model).resolve()
        self.reranker_model_name = str(reranker_path) if reranker_path.exists() else reranker_model

        self.chunk_store: Optional[ChunkStore] = None
        self.bm25_index: Optional[BM25Index] = None
        self.dense_index: Optional[DenseIndex] = None
        self._embed_model = None
        self._reranker = None

    def _get_embed_model(self):
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer
            logger.info("加载 embedding 模型 (CPU): %s", self.embedding_model_name)
            import torch
            _device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info("加载 embedding 模型 (%s): %s", _device, self.embedding_model_name)
            self._embed_model = SentenceTransformer(
                self.embedding_model_name, device=_device
            )
        return self._embed_model

    def _get_reranker(self):
        if self._reranker is None:
            import torch
            from sentence_transformers import CrossEncoder
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info("加载 reranker 模型 (%s): %s", device, self.reranker_model_name)
            self._reranker = CrossEncoder(self.reranker_model_name, device=device)
        return self._reranker

    def build_index(self, force_rebuild: bool = False):
        """构建或加载已有索引。"""
        self.chunk_store = ChunkStore(self.chunks_path)
        os.makedirs(self.index_dir_path, exist_ok=True)

        faiss_path = str(self.index_dir_path / "dense.faiss")
        bm25_path = str(self.index_dir_path / "bm25.pkl")
        corpus_tokens_path = str(self.index_dir_path / "corpus_tokens.pkl")

        if not force_rebuild and os.path.exists(faiss_path) and os.path.exists(bm25_path):
            logger.info("从磁盘加载已有索引")
            self.dense_index = DenseIndex()
            self.dense_index.load(faiss_path)
            with open(bm25_path, "rb") as f:
                self.bm25_index = pickle.load(f)
            logger.info("索引加载完成: FAISS %d 向量, BM25 就绪",
                        self.dense_index.index.ntotal)
            return

        texts = self.chunk_store.get_texts()

        # BM25
        logger.info("分词并构建 BM25 索引...")
        tokenized = [_tokenize_zh(t) for t in texts]
        self.bm25_index = BM25Index(tokenized)
        with open(bm25_path, "wb") as f:
            pickle.dump(self.bm25_index, f)
        with open(corpus_tokens_path, "wb") as f:
            pickle.dump(tokenized, f)

        # Dense
        logger.info("编码向量并构建 FAISS 索引...")
        model = self._get_embed_model()
        embeddings = model.encode(
            texts,
            show_progress_bar=True,
            batch_size=64,
            normalize_embeddings=False,
        )
        embeddings = np.array(embeddings, dtype=np.float32)
        self.dense_index = DenseIndex()
        self.dense_index.build(embeddings)
        self.dense_index.save(faiss_path)

        logger.info("索引构建完成并已持久化至 %s", self.index_dir_path)

    def search(
        self,
        query: str,
        top_k: int = TOP_K_RETRIEVAL,
        top_n: int = TOP_N_RERANK,
        alpha: float = HYBRID_ALPHA,
        use_reranker: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        混合检索 + 重排序。

        返回 top_n 个结果，每个包含:
            {"chunk_id", "text", "metadata", "score"}
        """
        if self.chunk_store is None:
            raise RuntimeError("请先调用 build_index()")

        # BM25 检索
        tokenized_query = _tokenize_zh(query)
        bm25_results = self.bm25_index.search(tokenized_query, top_k)

        # Dense 检索
        model = self._get_embed_model()
        q_emb = model.encode([query], normalize_embeddings=False)
        q_emb = np.array(q_emb, dtype=np.float32)
        dense_results = self.dense_index.search(q_emb, top_k)

        # 归一化分数并融合
        candidates = self._fuse_scores(bm25_results, dense_results, alpha)

        # 取 top-K 候选
        sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)[:top_k]

        if not sorted_candidates:
            return []

        # 重排序
        if use_reranker and len(sorted_candidates) > 1:
            reranked = self._rerank(query, sorted_candidates, top_n)
        else:
            reranked = sorted_candidates[:top_n]

        results = []
        for idx, score in reranked:
            chunk = self.chunk_store.get_chunk(idx)
            results.append({
                "chunk_id": chunk.get("chunk_id", idx),
                "text": chunk["text"],
                "metadata": chunk.get("metadata", {}),
                "score": score,
            })
        return results

    def _fuse_scores(
        self,
        bm25_results: List[Tuple[int, float]],
        dense_results: List[Tuple[int, float]],
        alpha: float,
    ) -> Dict[int, float]:
        """对 BM25 和 Dense 的分数进行 min-max 归一化后加权融合。"""

        def _normalize(results: List[Tuple[int, float]]) -> List[Tuple[int, float]]:
            if not results:
                return results
            scores = [s for _, s in results]
            lo, hi = min(scores), max(scores)
            rng = hi - lo if hi > lo else 1.0
            return [(idx, (s - lo) / rng) for idx, s in results]

        bm25_norm = _normalize(bm25_results)
        dense_norm = _normalize(dense_results)

        fused: Dict[int, float] = {}
        for idx, score in dense_norm:
            fused[idx] = fused.get(idx, 0.0) + alpha * score
        for idx, score in bm25_norm:
            fused[idx] = fused.get(idx, 0.0) + (1.0 - alpha) * score

        return fused

    def _rerank(
        self,
        query: str,
        candidates: List[Tuple[int, float]],
        top_n: int,
    ) -> List[Tuple[int, float]]:
        """使用交叉编码器对候选进行重排序。"""
        reranker = self._get_reranker()
        indices = [idx for idx, _ in candidates]
        pairs = [(query, self.chunk_store.get_chunk(idx)["text"]) for idx in indices]
        scores = reranker.predict(pairs)
        scored = list(zip(indices, scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(idx, float(s)) for idx, s in scored[:top_n]]
