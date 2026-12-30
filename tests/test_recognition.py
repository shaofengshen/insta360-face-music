from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from insta360_preview.recognition import (
    DEFAULT_REFERENCE_PATH,
    DEFAULT_TARGET_NAME,
    RecognitionConfig,
    RecognitionService,
    cosine_similarity,
)


class CosineSimilarityTests(unittest.TestCase):
    def test_similarity_is_scale_invariant(self) -> None:
        self.assertAlmostEqual(cosine_similarity(np.array([1.0, 0.0]), np.array([3.0, 0.0])), 1.0)

    def test_orthogonal_and_opposite_vectors(self) -> None:
        self.assertAlmostEqual(cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])), 0.0)
        self.assertAlmostEqual(cosine_similarity(np.array([1.0, 0.0]), np.array([-2.0, 0.0])), -1.0)

    def test_invalid_embeddings_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            cosine_similarity(np.array([0.0, 0.0]), np.array([1.0, 0.0]))
        with self.assertRaises(ValueError):
            cosine_similarity(np.array([1.0]), np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            cosine_similarity(np.array([float("nan")]), np.array([1.0]))


class RecognitionObservationsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = RecognitionService(
            capture=object(),  # type: ignore[arg-type]
            config=RecognitionConfig(
                reference_path=Path("unused.jpg"),
                similarity_threshold=0.45,
                min_face_pixels=40,
            ),
        )
        self.reference = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    def test_matches_target_and_rejects_another_face(self) -> None:
        faces = [
            SimpleNamespace(bbox=np.array([100, 100, 220, 260]), det_score=0.98, normed_embedding=np.array([1.0, 0.0, 0.0])),
            SimpleNamespace(bbox=np.array([400, 100, 520, 260]), det_score=0.96, normed_embedding=np.array([0.0, 1.0, 0.0])),
        ]
        observations = self.service._observations(faces, self.reference, width=1000, height=500)
        self.assertEqual(len(observations), 2)
        self.assertTrue(observations[0].matched)
        self.assertIsNotNone(observations[0].similarity)
        self.assertAlmostEqual(float(observations[0].similarity), 1.0)
        self.assertFalse(observations[1].matched)
        self.assertIsNotNone(observations[1].similarity)
        self.assertAlmostEqual(float(observations[1].similarity), 0.0)
        self.assertEqual(observations[0].box, (0.1, 0.2, 0.22, 0.52))

    def test_small_or_invalid_face_is_not_allowed_to_trigger(self) -> None:
        faces = [
            SimpleNamespace(bbox=np.array([10, 10, 35, 45]), det_score=0.99, normed_embedding=np.array([1.0, 0.0, 0.0])),
            SimpleNamespace(bbox=np.array([100, 100, 220, 260]), det_score=0.9, normed_embedding=np.array([1.0, 0.0])),
        ]
        observations = self.service._observations(faces, self.reference, width=1280, height=720)
        self.assertEqual(len(observations), 2)
        self.assertIsNone(observations[0].similarity)
        self.assertFalse(observations[0].matched)
        self.assertIsNone(observations[1].similarity)
        self.assertFalse(observations[1].matched)


class DefaultEnrollmentTests(unittest.TestCase):
    def test_default_reference_and_target_name(self) -> None:
        config = RecognitionConfig()
        self.assertEqual(config.target_name, "shaofeng")
        self.assertEqual(DEFAULT_TARGET_NAME, "shaofeng")
        self.assertEqual(config.reference_path, DEFAULT_REFERENCE_PATH)
        self.assertEqual(config.reference_path.name, "shaofeng.jpg")


if __name__ == "__main__":
    unittest.main()
