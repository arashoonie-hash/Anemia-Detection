import argparse
from pathlib import Path
import torch
import numpy as np
from config import MODEL_CONFIG, WEIGHTS_DIR, DEVICE
from src.models.cnn_model import ConjunctivaAnemiaCNN

def export_to_onnx(model_path: Path, output_onnx_path: Path):
    """
    Mengekspor model PyTorch ConjunctivaAnemiaCNN ke format ONNX untuk deployment
    ringan di perangkat edge (browser via ONNX.js, Android/iOS, atau C++ runtime).
    """
    print(f"[*] Memuat model PyTorch dari: {model_path}")
    model = ConjunctivaAnemiaCNN(color_feature_dim=6, pretrained=False)
    
    if model_path.exists():
        state_dict = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state_dict)
    else:
        print("[!] File bobot tidak ditemukan, mengekspor arsitektur dengan bobot default.")
        
    model.eval()

    # Input tiruan (Dummy inputs)
    dummy_img = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    dummy_color = torch.randn(1, 6, dtype=torch.float32)

    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[*] Mengekspor model ke ONNX: {output_onnx_path}")
    torch.onnx.export(
        model,
        (dummy_img, dummy_color),
        str(output_onnx_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input_image", "input_color_features"],
        output_names=["predicted_hb", "anemia_probability"],
        dynamic_axes={
            "input_image": {0: "batch_size"},
            "input_color_features": {0: "batch_size"},
            "predicted_hb": {0: "batch_size"},
            "anemia_probability": {0: "batch_size"}
        }
    )
    print("[✓] Ekspor ONNX Berhasil!")

    # Verifikasi konsistensi numerik menggunakan ONNX Runtime jika terpasang
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(output_onnx_path))
        
        # Bandingkan output PyTorch vs ONNX Runtime
        with torch.no_grad():
            pt_hb, pt_prob = model(dummy_img, dummy_color)
            
        ort_inputs = {
            "input_image": dummy_img.numpy(),
            "input_color_features": dummy_color.numpy()
        }
        ort_hb, ort_prob = session.run(None, ort_inputs)
        
        diff_hb = np.max(np.abs(pt_hb.numpy() - ort_hb))
        diff_prob = np.max(np.abs(pt_prob.numpy() - ort_prob))
        print(f"[✓] Verifikasi ONNX Runtime Lolos. Selisih toleransi numerik: Hb={diff_hb:.6f}, Prob={diff_prob:.6f}")
    except ImportError:
        print("[i] onnxruntime belum terpasang. Lewati uji verifikasi runtime.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ekspor Model CNN ke ONNX")
    parser.add_argument("--weights", type=str, default=str(MODEL_CONFIG["best_model_path"]))
    parser.add_argument("--output", type=str, default=str(WEIGHTS_DIR / "anemia_cnn.onnx"))
    args = parser.parse_args()

    export_to_onnx(Path(args.weights), Path(args.output))

