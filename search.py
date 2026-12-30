"""Два метода поиска: плоский (baseline) и структурный (structure-aware)."""
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CHUNK, OVERLAP = 500, 64

CANDIDATES = 30
WEIGHTS = [1, 0.5, 0.25, 0.125]
TOP_SECTIONS = 15
PARENT_BONUS = 0.3


class Searcher:
    def __init__(self, sections):
        self.sections = sections
        self.model = SentenceTransformer(MODEL, revision=REVISION, device="cpu")
        self.flat = self._index(self._flat_chunks())
        self.tree = self._index(self._section_chunks())

    def _windows(self, text):
        """Границы окон по чанкам токенов с перекрытием"""
        offsets = self.model.tokenizer(text, add_special_tokens=False, verbose=False,
                                       return_offsets_mapping=True)["offset_mapping"]
        for i in range(0, len(offsets), CHUNK - OVERLAP):
            window = offsets[i:i + CHUNK]
            yield window[0][0], window[-1][1]
            if i + CHUNK >= len(offsets):
                break

    def _flat_chunks(self):
        """Весь корпус одной строкой"""
        text, spans = "", []
        for s in self.sections.values():
            spans.append((len(text), len(text) + len(s.text), s.id))
            text += s.text
        chunks = []
        for start, end in self._windows(text):
            overlap = {sid: min(end, b) - max(start, a) for a, b, sid in spans
                       if min(end, b) > max(start, a)}
            chunks.append((text[start:end], sorted(overlap, key=overlap.get, reverse=True)))
        return chunks

    def _section_chunks(self):
        """Каждый раздел режется отдельно"""
        return [(s.text[a:b], [s.id]) for s in self.sections.values()
                for a, b in self._windows(s.text)]

    def _index(self, chunks):
        vectors = self.model.encode(["passage: " + text for text, _ in chunks],
                                    normalize_embeddings=True)
        return vectors, [ids for _, ids in chunks]

    def _ranked_chunks(self, index, question):
        """Все чанки по убыванию косинусной близости"""
        vectors, ids = index
        q = self.model.encode("query: " + question, normalize_embeddings=True)
        scores = vectors @ q
        return [(float(scores[i]), ids[i]) for i in np.argsort(-scores, kind="stable")]

    def baseline(self, question, k=10):
        ranked = self._ranked_chunks(self.flat, question)
        return list(dict.fromkeys(sid for _, ids in ranked for sid in ids))[:k]

    def section_chunks_only(self, question, k=10):
        """чанки по разделам, но без сложения кусков одного раздела и поднятия родителя"""
        ranked = self._ranked_chunks(self.tree, question)
        return list(dict.fromkeys(sid for _, ids in ranked for sid in ids))[:k]

    def structure_aware(self, question, k=10, lift=True):
        ranked = self._ranked_chunks(self.tree, question)[:CANDIDATES]
        # косинусы лежат в узком диапазоне (~0.75-0.9), поэтому растягиваем оценки кандидатов до 0..1
        high, low = ranked[0][0], ranked[-1][0]
        by_section = defaultdict(list)
        for score, (sid,) in ranked:
            by_section[sid].append((score - low) / (high - low))

        # оценка раздела: лучший чанк + затухающая сумма следующих трёх
        scores = {sid: sum(w * s for w, s in zip(WEIGHTS, chunk_scores))
                  for sid, chunk_scores in by_section.items()}

        if not lift:
            return sorted(scores, key=scores.get, reverse=True)[:k]

        # подъём к родителю, от глубоких уровней к верхним
        top = set(sorted(scores, key=scores.get, reverse=True)[:TOP_SECTIONS])
        parents = [s for s in self.sections.values() if s.children and s.parent]
        for p in sorted(parents, key=lambda s: -s.id.count(".")):
            hits = sorted((scores[c] for c in p.children if c in top), reverse=True)
            if len(hits) >= 2 and len(hits) >= len(p.children) / 2:
                scores[p.id] = max(scores.get(p.id, 0), hits[0] + PARENT_BONUS * sum(hits[1:]))
                top.add(p.id)
        return sorted(scores, key=scores.get, reverse=True)[:k]
