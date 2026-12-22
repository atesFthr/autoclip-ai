"""Local vector engine for predicting interesting moments (0 API tokens).

Supports two backends automatically:
1. OpenCLIP (if torch + open_clip_torch are installed): full zero-shot semantic
   image-text embeddings (ViT-B-32 on CPU).
2. Fast Perceptual Vector Engine (zero extra downloads, pure OpenCV + NumPy):
   computes 128-D L2-normalized visual embeddings (multi-scale spatial color,
   edge orientation, contrast/saliency) for novelty detection, deduplication,
   and visual interest scoring.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import NEGATIVE_ANCHORS, POSITIVE_ANCHORS


class VectorEngine:
    """Computes frame embeddings, semantic interest, novelty, and cosine deduplication."""

    def __init__(self, use_openclip: bool = True) -> None:
        self.backend = "perceptual"
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._pos_text_emb: Optional[np.ndarray] = None
        self._neg_text_emb: Optional[np.ndarray] = None

        if use_openclip:
            self._try_init_openclip()

    def _try_init_openclip(self) -> None:
        try:
            import open_clip
            import torch
            from PIL import Image

            self._torch = torch
            self._pil_image = Image
            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="laion2b_s34b_b79k", device="cpu"
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer("ViT-B-32")

            with torch.no_grad():
                pos_tok = tokenizer(POSITIVE_ANCHORS)
                neg_tok = tokenizer(NEGATIVE_ANCHORS)
                pos_emb = model.encode_text(pos_tok)
                neg_emb = model.encode_text(neg_tok)
                pos_emb = pos_emb / pos_emb.norm(dim=-1, keepdim=True)
                neg_emb = neg_emb / neg_emb.norm(dim=-1, keepdim=True)

            self._model = model
            self._preprocess = preprocess
            self._tokenizer = tokenizer
            self._pos_text_emb = pos_emb.cpu().numpy().astype(np.float32)
            self._neg_text_emb = neg_emb.cpu().numpy().astype(np.float32)
            self.backend = "openclip"
        except Exception:
            self.backend = "perceptual"

    def encode_frames(self, frames_bgr: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (embeddings [N, D], semantic_interest [N] in 0..1)."""
        if not frames_bgr:
            return np.zeros((0, 128), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        if self.backend == "openclip" and self._model is not None:
            return self._encode_openclip(frames_bgr)
        return self._encode_perceptual(frames_bgr)

    def _encode_openclip(self, frames_bgr: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        torch = self._torch
        Image = self._pil_image

        embs = []
        batch_size = 16
        with torch.no_grad():
            for i in range(0, len(frames_bgr), batch_size):
                batch = frames_bgr[i : i + batch_size]
                tensors = [
                    self._preprocess(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
                    for f in batch
                ]
                inp = torch.stack(tensors)
                feat = self._model.encode_image(inp)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                embs.append(feat.cpu().numpy().astype(np.float32))

        emb_arr = np.concatenate(embs, axis=0)
        pos_sim = (emb_arr @ self._pos_text_emb.T).max(axis=1)
        neg_sim = (emb_arr @ self._neg_text_emb.T).max(axis=1)
        raw = pos_sim - neg_sim
        semantic = self._normalize_01(raw)
        return emb_arr, semantic

    def _encode_perceptual(self, frames_bgr: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Compute 128-D visual descriptor + visual interest proxy (0..1)."""
        embs = np.zeros((len(frames_bgr), 128), dtype=np.float32)
        interest_raw = np.zeros((len(frames_bgr),), dtype=np.float32)

        for idx, frame in enumerate(frames_bgr):
            small = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            # 1) Global HSV histograms (32 + 16 + 16 = 64 dims)
            h_hist = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
            s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
            v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()

            # 2) Spatial 2x2 grid color/edge stats (32 dims)
            h2, w2 = gray.shape[0] // 2, gray.shape[1] // 2
            grid_feats = []
            for gy in range(2):
                for gx in range(2):
                    cell_hsv = hsv[gy * h2 : (gy + 1) * h2, gx * w2 : (gx + 1) * w2]
                    cell_gray = gray[gy * h2 : (gy + 1) * h2, gx * w2 : (gx + 1) * w2]
                    edges = cv2.Canny(cell_gray, 50, 150)
                    grid_feats.extend(
                        [
                            float(cell_hsv[:, :, 0].mean()) / 180.0,
                            float(cell_hsv[:, :, 1].mean()) / 255.0,
                            float(cell_hsv[:, :, 2].mean()) / 255.0,
                            float(cell_hsv[:, :, 1].std()) / 128.0,
                            float(cell_gray.std()) / 128.0,
                            float(edges.mean()) / 255.0,
                            float(np.percentile(cell_gray, 90) - np.percentile(cell_gray, 10)) / 255.0,
                            float(cv2.Laplacian(cell_gray, cv2.CV_64F).var()) / 2000.0,
                        ]
                    )

            # 3) Gradient orientation histogram (32 dims)
            gx_sobel = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy_sobel = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag, ang = cv2.cartToPolar(gx_sobel, gy_sobel, angleInDegrees=True)
            ori_hist, _ = np.histogram(ang, bins=32, range=(0, 360), weights=mag)

            vec = np.concatenate(
                [
                    h_hist / (h_hist.sum() + 1e-6),
                    s_hist / (s_hist.sum() + 1e-6),
                    v_hist / (v_hist.sum() + 1e-6),
                    np.array(grid_feats, dtype=np.float32),
                    ori_hist.astype(np.float32) / (ori_hist.sum() + 1e-6),
                ]
            ).astype(np.float32)

            norm = np.linalg.norm(vec)
            if norm > 1e-6:
                vec /= norm
            embs[idx] = vec

            # Visual richness & clarity proxy (colorfulness + edge complexity + contrast)
            sat_score = float(hsv[:, :, 1].mean()) / 255.0
            contrast_score = float(gray.std()) / 90.0
            edge_score = float(mag.mean()) / 40.0
            center_crop = gray[18:54, 32:96]
            center_detail = float(cv2.Laplacian(center_crop, cv2.CV_64F).var())
            sharp_score = min(1.0, center_detail / 500.0)
            interest_raw[idx] = (
                0.25 * sat_score
                + 0.25 * min(1.0, contrast_score)
                + 0.30 * min(1.0, edge_score)
                + 0.20 * sharp_score
            )

        return embs, self._normalize_01(interest_raw)

    @staticmethod
    def compute_novelty(embeddings: np.ndarray, window: int = 12) -> np.ndarray:
        """Compute unsupervised novelty score (0..1) from global & local vector distance."""
        n = len(embeddings)
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        if n == 1:
            return np.ones((1,), dtype=np.float32) * 0.5

        centroid = embeddings.mean(axis=0)
        c_norm = np.linalg.norm(centroid)
        if c_norm > 1e-6:
            centroid = centroid / c_norm

        global_dist = 1.0 - np.clip(embeddings @ centroid, -1.0, 1.0)

        local_dist = np.zeros((n,), dtype=np.float32)
        for i in range(n):
            lo = max(0, i - window)
            hi = min(n, i + window + 1)
            neighbors = np.delete(embeddings[lo:hi], i - lo, axis=0)
            if len(neighbors) == 0:
                continue
            local_mean = neighbors.mean(axis=0)
            ln = np.linalg.norm(local_mean)
            if ln > 1e-6:
                local_mean /= ln
            local_dist[i] = 1.0 - float(np.clip(embeddings[i] @ local_mean, -1.0, 1.0))

        combined = 0.55 * global_dist + 0.45 * local_dist
        return VectorEngine._normalize_01(combined)

    @staticmethod
    def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        na = float(np.linalg.norm(vec_a))
        nb = float(np.linalg.norm(vec_b))
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        return float(np.clip(np.dot(vec_a, vec_b) / (na * nb), -1.0, 1.0))

    @staticmethod
    def _normalize_01(arr: np.ndarray) -> np.ndarray:
        if len(arr) == 0:
            return arr.astype(np.float32)
        lo = float(np.percentile(arr, 5))
        hi = float(np.percentile(arr, 95))
        if hi - lo < 1e-6:
            return np.full_like(arr, 0.5, dtype=np.float32)
        return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
