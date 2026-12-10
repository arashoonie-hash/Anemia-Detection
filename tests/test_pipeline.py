import unittest
import numpy as np
import torch
import cv2

from src.preprocessing.color_extractor import (
    extract_color_features,
    normalize_color_gray_world,
    calculate_image_quality
)
from src.preprocessing.eye_segmenter import EyeConjunctivaSegmenter
from src.models.cnn_model import ConjunctivaAnemiaCNN
from src.models.unet import UNet, DiceBCELoss, calculate_dice_score
from src.models.gradcam import ConjunctivaGradCAM
from src.evaluation.clinical_metrics import ClinicalEvaluator
from src.reporting.clinical_report import generate_html_clinical_report

class TestAnemiaBiomedicalPipeline(unittest.TestCase):
    
    def setUp(self):
        # Buat citra uji sintetis (224x224x3) dengan warna menyerupai konjungtiva merah
        self.sample_bgr = np.zeros((224, 224, 3), dtype=np.uint8)
        self.sample_bgr[:] = (80, 70, 190)  # B=80, G=70, R=190 (kemerahan)

    def test_color_extractor_shape_and_values(self):
        features = extract_color_features(self.sample_bgr)
        self.assertEqual(features.shape, (6,))
        self.assertGreater(features[5], 0.0)

    def test_gray_world_normalization(self):
        norm_img = normalize_color_gray_world(self.sample_bgr)
        self.assertEqual(norm_img.shape, self.sample_bgr.shape)
        self.assertEqual(norm_img.dtype, np.uint8)

    def test_image_quality_sharpness(self):
        quality = calculate_image_quality(self.sample_bgr)
        self.assertIn("blur_score", quality)
        self.assertIn("is_usable", quality)

    def test_cnn_model_forward_pass(self):
        model = ConjunctivaAnemiaCNN(color_feature_dim=6, pretrained=False)
        model.eval()

        dummy_img = torch.randn(2, 3, 224, 224)
        dummy_color = torch.randn(2, 6)

        with torch.no_grad():
            pred_hb, pred_cls = model(dummy_img, dummy_color)

        self.assertEqual(pred_hb.shape, (2, 1))
        self.assertEqual(pred_cls.shape, (2, 1))
        self.assertTrue((pred_cls >= 0.0).all() and (pred_cls <= 1.0).all())

    def test_unet_semantic_segmentation_forward_pass(self):
        unet = UNet(in_channels=3, out_channels=1, features=[16, 32, 64])
        unet.eval()

        dummy_eye = torch.randn(2, 3, 256, 256)
        with torch.no_grad():
            mask_pred = unet(dummy_eye)

        self.assertEqual(mask_pred.shape, (2, 1, 256, 256))
        self.assertTrue((mask_pred >= 0.0).all() and (mask_pred <= 1.0).all())

    def test_dice_loss_and_score(self):
        pred = torch.ones((1, 1, 64, 64))
        target = torch.ones((1, 1, 64, 64))

        loss_fn = DiceBCELoss()
        loss = loss_fn(pred, target)
        dice_score = calculate_dice_score(pred, target)

        self.assertAlmostEqual(dice_score, 1.0, places=2)
        self.assertGreaterEqual(loss.item(), 0.0)

    def test_eye_segmenter_mask_creation(self):
        segmenter = EyeConjunctivaSegmenter()
        roi_bgr, mask, meta = segmenter.extract_conjunctiva_roi(self.sample_bgr)
        
        self.assertIsNotNone(roi_bgr)
        self.assertEqual(mask.shape, self.sample_bgr.shape[:2])
        self.assertIn("method", meta)

        overlay = segmenter.create_mask_overlay(self.sample_bgr, mask)
        self.assertEqual(overlay.shape, self.sample_bgr.shape)

    def test_gradcam_generation(self):
        model = ConjunctivaAnemiaCNN(color_feature_dim=6, pretrained=False)
        gradcam = ConjunctivaGradCAM(model)

        dummy_img = torch.randn(1, 3, 224, 224)
        dummy_color = torch.randn(1, 6)

        heatmap = gradcam.generate_heatmap(dummy_img, dummy_color, target_task="regression")
        self.assertIsNotNone(heatmap)
        self.assertTrue(np.max(heatmap) <= 1.0)
        self.assertTrue(np.min(heatmap) >= 0.0)

        overlay, b64_str = gradcam.overlay_heatmap(self.sample_bgr, heatmap)
        self.assertEqual(overlay.shape, self.sample_bgr.shape)
        self.assertTrue(b64_str.startswith("data:image/jpeg;base64,"))

    def test_clinical_evaluator_bland_altman(self):
        evaluator = ClinicalEvaluator(output_dir="reports/test_eval")
        y_true = np.array([12.5, 11.0, 9.5, 14.0, 10.2])
        y_pred = np.array([12.3, 11.2, 9.8, 13.9, 10.0])

        ba_results = evaluator.bland_altman_analysis(y_true, y_pred, save_filename="test_ba.png")
        self.assertIn("mean_bias_g_dl", ba_results)
        self.assertIn("loa_upper_95", ba_results)
        self.assertIn("pearson_r", ba_results)

    def test_clinical_report_generator_html(self):
        sample_data = {
            "measurements": {
                "estimated_hb_level": 11.4,
                "threshold_applied": 12.0,
                "severity_classification": "Mild",
                "anemia_detected": True,
                "confidence_probability": 0.88
            },
            "patient_info": {"gender": "female", "age": 28, "is_pregnant": False},
            "color_diagnostics": {"erythema_index": 0.245, "mean_cielab_a_redness": 145.2},
            "quality_audit": {"blur_score": 120.5, "is_sharp": True},
            "segmentation": {"method": "unet_deep_segmentation", "mask_overlay_base64": ""},
            "explainable_ai": {"gradcam_image_base64": ""}
        }
        html_report = generate_html_clinical_report(sample_data)
        self.assertIn("LEMBAR HASIL UJI LAB", html_report)
        self.assertIn("11.4", html_report)
        self.assertIn("DISCLAIMER MEDIS", html_report)

if __name__ == "__main__":
    unittest.main()
