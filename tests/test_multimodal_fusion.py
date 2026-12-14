"""Offline checks: real tiny encoders, masking, gradients, cache, save/load and CLI integration.

Run: python -m unittest discover -s tests -v
No pretrained downloads or writes to existing models/results are required.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.cross_attention_fusion import CrossAttentionFusionHead, CrossAttentionFusionModel
from models.fusion_encoders import FeatureCache, FrozenEncoders, feature_batch, paired_inputs, saved_encoder_folder
from models.mlp_fusion import MLPFusionHead, MLPFusionModel
from models.tfidf_vit_fusion import TfidfViTFusionHead, TfidfViTFusionModel, TfidfViTMLPHead


def tiny_vision(*args, **kwargs):
    from torchvision.models.vision_transformer import VisionTransformer

    vit = VisionTransformer(image_size=384, patch_size=128, num_layers=1, num_heads=2,
                            hidden_dim=8, mlp_dim=16, num_classes=1)
    # Same module layout as models.vit.PartialViT; 9 patches + CLS for fast tests.
    vision = nn.Module()
    vision.conv_proj = vit.conv_proj
    vision.class_token = vit.class_token
    vision.pos_embedding = vit.encoder.pos_embedding
    vision.prefix = nn.Sequential()
    vision.tail = nn.Sequential(*list(vit.encoder.layers))
    vision.norm = vit.encoder.ln
    vision.head = nn.Linear(8, 1)
    return vision


def tiny_encoders(*args, **kwargs):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaModel

    backend = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "<s>": 2, "</s>": 3,
                                  "big": 4, "small": 5, "snake": 6, "news": 7}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 2), ("</s>", 3)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
                                       bos_token="<s>", eos_token="</s>")
    config = RobertaConfig(vocab_size=8, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=16, max_position_embeddings=32, pad_token_id=0,
                           bos_token_id=2, eos_token_id=3, hidden_dropout_prob=0.2)
    return FrozenEncoders(RobertaModel(config, add_pooling_layer=False), tiny_vision(), tokenizer, max_len=8)


class HeadTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        self.text = torch.randn(2, 6, 8)
        self.image = torch.randn(2, 10, 8)
        self.mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)

    def test_default_parameter_counts(self):
        with torch.device("meta"):
            light = MLPFusionHead()
            heavy = CrossAttentionFusionHead()
        self.assertEqual(sum(p.numel() for p in light.parameters()), 396801)
        self.assertGreater(sum(p.numel() for p in heavy.parameters()), 56_000_000)
        self.assertLess(sum(p.numel() for p in heavy.parameters()), 58_000_000)

    def test_cross_attention_padding_invariance(self):
        head = CrossAttentionFusionHead(dim=8, hidden_dim=4, layers=2, heads=2, ffn_dim=16).eval()
        expected = head(self.text, self.image, self.mask)
        changed = self.text.clone()
        changed[~self.mask] = 1e6
        torch.testing.assert_close(head(changed, self.image, self.mask), expected)
        # Adding entirely masked text positions must also leave the result unchanged.
        longer = torch.cat((self.text, torch.randn(2, 3, 8)), dim=1)
        mask = torch.cat((self.mask, torch.zeros(2, 3, dtype=torch.bool)), dim=1)
        torch.testing.assert_close(head(longer, self.image, mask), expected)

    def test_both_directions_and_modalities_receive_gradients(self):
        head = CrossAttentionFusionHead(dim=8, hidden_dim=4, layers=2, heads=2, ffn_dim=16)
        text, image = self.text.requires_grad_(), self.image.requires_grad_()
        loss = nn.functional.binary_cross_entropy_with_logits(head(text, image, self.mask), torch.tensor([0., 1.]))
        loss.backward()
        for block in head.blocks:
            self.assertGreater(block.text_to_image.in_proj_weight.grad.abs().sum().item(), 0)
            self.assertGreater(block.image_to_text.in_proj_weight.grad.abs().sum().item(), 0)
        self.assertGreater(text.grad.abs().sum().item(), 0)
        self.assertGreater(image.grad.abs().sum().item(), 0)
        self.assertEqual(text.grad[~self.mask].abs().sum().item(), 0)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(10)
        self.temp = tempfile.TemporaryDirectory(prefix="introai-fusion-test-")
        self.root = Path(self.temp.name)
        self.image = self.root / "image.png"
        Image.new("RGB", (80, 40), (70, 120, 10)).save(self.image)
        self.frame = pd.DataFrame({"video_id": [f"v{i}" for i in range(8)],
                                   "title_clean": ["big snake", "small news"] * 4,
                                   "thumbnail_path": [str(self.image)] * 8,
                                   "final_label": [1, 0] * 4})

    def tearDown(self):
        self.temp.cleanup()

    def test_encoder_is_frozen_and_deterministic_and_cache_matches(self):
        encoders = tiny_encoders()
        encoders.train()
        self.assertFalse(encoders.training)
        self.assertFalse(encoders.text.training)
        self.assertFalse(any(p.requires_grad for p in encoders.parameters()))
        rows = paired_inputs(self.frame.iloc[:2])
        a, b = encoders.encode(rows, "tokens"), encoders.encode(rows, "tokens")
        self.assertEqual(a["text"].shape, (2, 8, 8))
        self.assertEqual(a["image"].shape, (2, 10, 8))
        cache = FeatureCache(self.root / "cache", encoders, "tokens")
        paths = cache.prepare(rows, encoders, batch_size=2)
        cached = feature_batch(paths)
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            torch.testing.assert_close(a[key], cached[key], rtol=0, atol=0)
        for cls in (MLPFusionHead, CrossAttentionFusionHead):
            kw = {"layers": 1, "heads": 2, "ffn_dim": 16} if cls is CrossAttentionFusionHead else {}
            head = cls(dim=8, hidden_dim=4, **kw)
            head(a["text"].float(), a["image"].float(), a["mask"]).sum().backward()
        self.assertTrue(all(p.grad is None for p in encoders.parameters()))

    def test_cache_invalidates_on_image_title_or_encoder_change(self):
        encoders = tiny_encoders()
        cache = FeatureCache(self.root / "cache", encoders, "pooled")
        row = paired_inputs(self.frame.iloc[:1])[0]
        before = cache.path_for(row)
        self.assertNotEqual(before, cache.path_for(("other title", row[1])))
        Image.new("RGB", (80, 40), (255, 0, 0)).save(self.image)
        self.assertNotEqual(before, cache.path_for(row))
        different = tiny_encoders()
        self.assertNotEqual(encoders.fingerprint(), different.fingerprint())

    def test_fit_predict_and_self_contained_round_trip_for_both_models(self):
        for cls in (MLPFusionModel, CrossAttentionFusionModel):
            with self.subTest(model=cls.__name__):
                kwargs = {"layers": 1, "heads": 2, "ffn_dim": 16} if cls is CrossAttentionFusionModel else {}
                model = cls(max_len=8, hidden_dim=4, batch_size=2, encode_batch_size=2,
                            epochs=2, accumulation_steps=2, cache_dir=self.root / "cache", **kwargs)
                with patch.object(FrozenEncoders, "create", side_effect=tiny_encoders):
                    model.fit(self.frame.iloc[:6], self.frame.iloc[6:])
                pred = model.predict(self.frame)
                self.assertEqual(pred.shape, (8,))
                self.assertTrue(np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all())
                self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.encoders.parameters()))
                folder = self.root / cls.name
                model.save(folder)
                with patch("models.vit.PartialViT", side_effect=tiny_vision):
                    loaded = cls.load(folder, device="cpu")
                np.testing.assert_allclose(loaded.predict(self.frame), pred, rtol=1e-5, atol=1e-6)
                self.assertEqual(loaded.predict([]).shape, (0,))

    def test_epoch_resume_matches_uninterrupted_training(self):
        encoders = tiny_encoders()
        common = dict(max_len=8, hidden_dim=4, batch_size=2, epochs=3, dropout=0.2,
                      checkpoint_dir=self.root / "epochs", cache_dir=self.root / "cache")
        full = MLPFusionModel(**common)
        full.encoders = encoders
        full.fit(self.frame.iloc[:6], self.frame.iloc[6:])
        expected = full.predict(self.frame)
        # Repeat the same run, interrupt after epoch 1 was durably saved.
        interrupted = MLPFusionModel(**common)
        interrupted.encoders = encoders
        real_validation = interrupted._validation_loss
        calls = 0

        def stop_after_one(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("simulated interruption")
            return real_validation(*args)

        with patch.object(interrupted, "_validation_loss", side_effect=stop_after_one):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                interrupted.fit(self.frame.iloc[:6], self.frame.iloc[6:])
        resumed = MLPFusionModel(**common, resume=True)
        resumed.encoders = encoders
        resumed.fit(self.frame.iloc[:6], self.frame.iloc[6:])
        np.testing.assert_allclose(resumed.predict(self.frame), expected, rtol=0, atol=1e-7)

    def test_saved_encoders_reject_wrong_fold_and_dataset(self):
        run = self.root / "channel" / "roberta-base"
        run.mkdir(parents=True)
        info = {"scheme": "channel", "folds": [1], "best_fold": 1, "dataset_sha256": "current"}
        (run / "run.json").write_text(json.dumps(info), encoding="utf-8")
        with patch("models.fusion_encoders.WEIGHTS", self.root), patch("models.fusion_encoders.dataset_sha256", return_value="current"):
            self.assertEqual(saved_encoder_folder("roberta-base", "channel", 1), run / "fold1")
            with self.assertRaisesRegex(ValueError, "leak"):
                saved_encoder_folder("roberta-base", "channel", 0)
        with patch("models.fusion_encoders.WEIGHTS", self.root), patch("models.fusion_encoders.dataset_sha256", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "dataset"):
                saved_encoder_folder("roberta-base", "channel", 1)

    def test_paired_input_validation_and_cli_helper(self):
        from predict import predict_pairs, predict_titles

        with self.assertRaises(ValueError):
            paired_inputs(["title only"])
        with self.assertRaises(ValueError):
            paired_inputs(self.frame.drop(columns="thumbnail_path"))
        with self.assertRaises(FileNotFoundError):
            paired_inputs([("title", str(self.root / "missing.jpg"))])
        info = {"class": "models.mlp_fusion:MLPFusionModel", "folds": [0, 1]}

        class Predictor:
            def __init__(self, p):
                self.p = p

            def predict(self, rows):
                self_rows = list(rows)
                assert self_rows == [("big snake", str(self.image))]
                return np.array([self.p])

        Predictor.image = self.image
        with patch("predict.run_info", return_value=info), patch("predict.load_model", side_effect=[Predictor(0.2), Predictor(0.8)]):
            np.testing.assert_allclose(predict_pairs("mlp_fusion", ["big snake"], [str(self.image)]), [0.5])
        with patch("predict.run_info", return_value=info):
            with self.assertRaisesRegex(ValueError, "paired"):
                predict_titles("mlp_fusion", ["big snake"])

    def test_tfidf_train_only_vocabulary_and_round_trip(self):
        train, val = self.frame.iloc[:6].copy(), self.frame.iloc[6:].copy()
        val["title_clean"] = ["heldoutonly unseenword", "big snake"]
        model = TfidfViTFusionModel(min_df=1, hidden_dim=8, second_hidden_dim=4, head="deep",
                                    batch_size=2, epochs=2, cache_dir=self.root / "cache")
        with patch("models.vit.PartialViT", side_effect=tiny_vision):
            model.fit(train, val)
        vectorizer = model.encoders.vectorizer
        self.assertNotIn("heldoutonly", vectorizer.vocabulary_)
        self.assertNotIn("unseenword", vectorizer.vocabulary_)
        self.assertEqual(vectorizer.transform(["heldoutonly unseenword"]).nnz, 0)
        self.assertEqual(model.head.mlp[0].in_features, len(vectorizer.vocabulary_) + 8)
        self.assertEqual(model.head.mlp[-1].out_features, 2)
        self.assertFalse(any(p.requires_grad for p in model.encoders.parameters()))
        self.assertTrue(all(p.grad is None for p in model.encoders.parameters()))
        predicted = model.predict(val)
        self.assertTrue(np.isfinite(predicted).all())
        self.assertTrue(((0 <= predicted) & (predicted <= 1)).all())
        folder = self.root / "tfidf_saved"
        model.save(folder)
        with patch("models.vit.PartialViT", side_effect=tiny_vision):
            loaded = TfidfViTFusionModel.load(folder, device="cpu")
        np.testing.assert_allclose(loaded.predict(val), predicted, rtol=1e-5, atol=1e-6)
        self.assertEqual(loaded.encoders.vectorizer.vocabulary_, vectorizer.vocabulary_)
        self.assertEqual(loaded.encoders.fingerprint(), model.encoders.fingerprint())
        # A second fit must not reuse the first fold's vocabulary.
        train["title_clean"] = ["newfold vocabulary"] * len(train)
        with patch("models.vit.PartialViT", side_effect=tiny_vision):
            model.fit(train, val)
        self.assertNotIn("snake", model.encoders.vectorizer.vocabulary_)
        self.assertIn("newfold", model.encoders.vectorizer.vocabulary_)

    def test_tfidf_two_class_output_and_gradients(self):
        head = TfidfViTFusionHead(text_dim=5, image_dim=8, hidden_dim=4, second_hidden_dim=3, dropout=0)
        text, image = torch.rand(2, 1, 5, requires_grad=True), torch.randn(2, 1, 8, requires_grad=True)
        logits = head(text, image)
        self.assertEqual(logits.shape, (2, 2))
        nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
        self.assertGreater(text.grad.abs().sum().item(), 0)
        self.assertGreater(image.grad.abs().sum().item(), 0)
        model = TfidfViTFusionModel(head="deep")
        torch.testing.assert_close(model._probabilities(logits), logits.softmax(-1)[:, 1])
        torch.testing.assert_close(model._loss(logits, torch.tensor([0., 1.])),
                                   nn.functional.cross_entropy(logits, torch.tensor([0, 1]), reduction="sum"))


    def test_tfidf_mlp_head_matches_mlp_fusion(self):
        head = TfidfViTMLPHead(text_dim=5, image_dim=8, hidden_dim=4, dropout=0)
        text, image = torch.rand(2, 1, 5, requires_grad=True), torch.randn(2, 1, 8, requires_grad=True)
        logits = head(text, image)
        self.assertEqual(logits.shape, (2,))
        targets = torch.tensor([0., 1.])
        model = TfidfViTFusionModel()
        self.assertEqual((model.head_type, model.hidden_dim), ("mlp", 256))
        model._loss(logits, targets).backward()
        self.assertGreater(text.grad.abs().sum().item(), 0)
        self.assertGreater(image.grad.abs().sum().item(), 0)
        torch.testing.assert_close(model._probabilities(logits), logits.sigmoid())
        torch.testing.assert_close(model._loss(logits.detach(), targets),
                                   nn.functional.binary_cross_entropy_with_logits(logits.detach(), targets,
                                                                                  reduction="sum"))
        # Same layout as mlp_fusion: LayerNorm on the image only, one hidden layer, one output.
        self.assertIsInstance(head.image_norm, nn.LayerNorm)
        self.assertEqual([m.out_features for m in head.classifier if isinstance(m, nn.Linear)], [4, 1])
        self.assertEqual(TfidfViTFusionModel(head="deep").hidden_dim, 512)
        self.assertEqual(TfidfViTFusionModel(head="mlp", hidden_dim=8).hidden_dim, 8)

    def test_tfidf_mlp_head_round_trip_and_legacy_checkpoint(self):
        train, val = self.frame.iloc[:6].copy(), self.frame.iloc[6:].copy()
        model = TfidfViTFusionModel(min_df=1, hidden_dim=8, batch_size=2, epochs=2)
        with patch("models.vit.PartialViT", side_effect=tiny_vision):
            model.fit(train, val)
        self.assertIsInstance(model.head, TfidfViTMLPHead)
        self.assertEqual(model.head.classifier[0].in_features, len(model.encoders.vectorizer.vocabulary_) + 8)
        predicted = model.predict(val)
        self.assertTrue(((0 <= predicted) & (predicted <= 1)).all())
        folder = self.root / "tfidf_mlp_saved"
        model.save(folder)
        with patch("models.vit.PartialViT", side_effect=tiny_vision):
            loaded = TfidfViTFusionModel.load(folder, device="cpu")
        self.assertEqual(loaded.head_type, "mlp")
        np.testing.assert_allclose(loaded.predict(val), predicted, rtol=1e-5, atol=1e-6)

        # A checkpoint saved before the head option existed has no "head" key and must load as deep.
        deep = TfidfViTFusionModel(min_df=1, hidden_dim=8, second_hidden_dim=4, head="deep", batch_size=2, epochs=1)
        with patch("models.vit.PartialViT", side_effect=tiny_vision):
            deep.fit(train, val)
        legacy = self.root / "tfidf_legacy"
        deep.save(legacy)
        saved = torch.load(legacy / "fusion.pt", map_location="cpu", weights_only=True)
        del saved["config"]["head"]
        torch.save(saved, legacy / "fusion.pt")
        with patch("models.vit.PartialViT", side_effect=tiny_vision):
            old = TfidfViTFusionModel.load(legacy, device="cpu")
        self.assertEqual(old.head_type, "deep")
        self.assertIsInstance(old.head, TfidfViTFusionHead)
        np.testing.assert_allclose(old.predict(val), deep.predict(val), rtol=1e-5, atol=1e-6)

if __name__ == "__main__":
    unittest.main()
