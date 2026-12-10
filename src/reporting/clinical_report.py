from datetime import datetime
from pathlib import Path

def generate_html_clinical_report(data: dict) -> str:
    """
    Menghasilkan dokumen laporan skrining klinis resmi (HTML/Printable format)
    dengan hasil diagnosis jelas, tindakan pertama pra-rumah sakit (jika merah),
    saran pemulihan (jika kuning), serta kalimat apresiasi & gaya hidup sehat (jika hijau).
    """
    m = data.get("measurements", {})
    c = data.get("color_diagnostics", {})
    q = data.get("quality_audit", {})
    seg = data.get("segmentation", {})
    xai = data.get("explainable_ai", {})
    triage = data.get("doctor_triage", {})
    patient = data.get("patient_info", {
        "gender": "Tidak tercatat",
        "age": 25,
        "is_pregnant": False,
        "symptoms": []
    })

    hb_val = float(m.get("estimated_hb_level", 0.0))
    cutoff = float(m.get("threshold_applied", 12.0))
    severity = m.get("severity_classification", "Normal")
    is_anemic = m.get("anemia_detected", False)
    conf = float(m.get("confidence_probability", 0.0)) * 100

    current_time = datetime.now().strftime("%d %B %Y, %H:%M:%S WIB")
    
    symptoms_list = patient.get("symptoms", [])
    if symptoms_list and len(symptoms_list) > 0:
        symptoms_html = "".join([f"<li>{s}</li>" for s in symptoms_list])
    else:
        symptoms_html = "<li>Pasien tidak melaporkan gejala anemia yang signifikan (asimtomatik).</li>"

    # Penentuan Kategori Warna (Merah, Kuning, Hijau)
    if severity == "Severe" or hb_val < 8.0:
        category_color = "red"
        badge_color = "#dc2626"
        badge_bg = "rgba(220, 38, 38, 0.12)"
        diag_title = "ANEMIA BERAT (SEVERE ANEMIA) - RISIKO AKUT HIPOKSIA & SIRKULASI"
    elif is_anemic or hb_val < cutoff:
        category_color = "yellow"
        badge_color = "#ea580c" if severity == "Moderate" else "#f59e0b"
        badge_bg = "rgba(245, 158, 11, 0.12)"
        diag_title = f"ANEMIA {severity.upper()} - DEFISIENSI SEL DARAH MERAH / ZAT BESI"
    else:
        category_color = "green"
        badge_color = "#16a34a"
        badge_bg = "rgba(22, 163, 74, 0.12)"
        diag_title = "KONDISI NORMAL / NON-ANEMIK - KADAR HEMOGLOBIN OPTIMAL"

    # Blok Tindakan Berdasarkan Kategori
    if category_color == "red":
        action_plan_html = f"""
        <div class="action-card action-red">
          <div class="action-card-header" style="color: #dc2626;">
            🚨 TINDAKAN PERTAMA SEBELUM KE RUMAH SAKIT (PERTOLONGAN PERTAMA DARURAT):
          </div>
          <ol class="action-list">
            <li><strong>Baringkan Pasien & Tinggikan Kaki:</strong> Posisikan pasien berbaring telentang dan tinggikan kedua tungkai kaki 30–45 derajat (posisi elevasi tungkai) untuk memaksimalkan aliran balik darah ke organ vital (otak dan jantung).</li>
            <li><strong>Longgarkan Pakaian:</strong> Buka kancing kerah baju, ikat pinggang, atau pakaian ketat lainnya agar jalan napas lega dan tidak menghambat sirkulasi.</li>
            <li><strong>Sirkulasi Udara Maksimal:</strong> Buka jendela ruangan lebar-lebar atau nyalakan kipas/AC, serta jauhkan kerumunan agar pasien mendapatkan pasokan oksigen segar. Berikan oksigen nasal kanula jika tersedia.</li>
            <li><strong>DILARANG Berdiri Mendadak:</strong> Jangan biarkan pasien bangkit atau berdiri tiba-tiba karena dapat memicu hipotensi ortostatik dan pingsan mendadak (sinkop).</li>
            <li><strong>Jangan Beri Makan/Minum Jika Kesadaran Menurun:</strong> Jika pasien merasa sangat mengantuk, pusing berat, atau setengah sadar, jangan berikan makanan/minuman untuk mencegah tersedak (aspirasi ke paru-paru).</li>
            <li><strong>Dampingi Selalu:</strong> Pasien harus didampingi oleh keluarga/pendamping dan tidak boleh ditinggal sendirian.</li>
          </ol>

          <div class="action-card-header" style="color: #b91c1c; margin-top: 14px;">
            🏥 TINDAKAN LANJUTAN & RUJUKAN SEGERA KE RUMAH SAKIT / IGD:
          </div>
          <p style="font-size: 11px; color: #7f1d1d; margin: 4px 0 8px 0; line-height: 1.5;">
            Kadar hemoglobin <strong>{hb_val:.1f} g/dL</strong> berada pada zona bahaya (&lt; 8.0 g/dL). Jantung bekerja ekstra keras memompa volume darah encer dan berisiko mengalami gagal jantung kongestif (dekompensasi kordis). Pasien <strong>WAJIB SEGERA DIBAWA KE INSTALASI GAWAT DARURAT (IGD) RUMAH SAKIT TERDEKAT</strong> untuk:
          </p>
          <ul class="action-list">
            <li>Pemeriksaan darah lengkap cito dan analisa gas darah laboratorium.</li>
            <li>Uji kecocokan darah (crossmatch) untuk evaluasi transfusi darah Packed Red Cells (PRC).</li>
            <li>Pemberian terapi zat besi intravena (infus Iron Sucrose) di bawah pengawasan dokter spesialis penyakit dalam (Sp.PD).</li>
            <li>Pelacakan sumber pendarahan akut (endoskopi saluran cerna, USG ginekologi).</li>
          </ul>
        </div>
        """
    elif category_color == "yellow":
        action_plan_html = f"""
        <div class="action-card action-yellow">
          <div class="action-card-header" style="color: #b45309;">
            ⚠️ SARAN TINDAKAN TERPADU UNTUK KEMBALI PULIH (RECOVERY PLAN):
          </div>
          <p style="font-size: 11px; color: #78350f; margin: 4px 0 8px 0; line-height: 1.5;">
            Kadar hemoglobin Anda <strong>{hb_val:.1f} g/dL</strong> terindikasi berada di bawah batas normal acuan WHO ({cutoff} g/dL). Tubuh Anda mengalami defisiensi sel darah merah/zat besi. Lakukan langkah terstruktur berikut agar kembali pulih:
          </p>
          <ol class="action-list">
            <li><strong>Konsultasi ke Dokter Umum / Puskesmas (Dalam 1–3 Hari):</strong> Jadwalkan pemeriksaan konfirmasi darah lengkap (Complete Blood Count / CBC), feritin serum, dan evaluasi etiologi (penyebab) anemia.</li>
            <li><strong>Nutrisi Zat Besi Heme (Hewani - Penyerapan Super 25–35%):</strong> Konsumsi hati ayam/sapi (9–12 mg Fe per 100g), daging sapi tanpa lemak, telur, dan ikan tongkol/kembung 3–4 kali dalam seminggu.</li>
            <li><strong>Nutrisi Zat Besi Non-Heme (Nabati):</strong> Perbanyak konsumsi sayuran hijau gelap (daun kelor, bayam merah, brokoli), kacang hijau, tempe, dan tahu.</li>
            <li><strong>Kombinasi Wajib Vitamin C (Katalis Penyerapan):</strong> Setiap kali mengonsumsi makanan kaya zat besi, sertakan buah tinggi Vitamin C (jus jeruk murni, jambu biji merah, stroberi, tomat) untuk mereduksi ion feri (Fe3+) menjadi fero (Fe2+) yang diserap usus halus.</li>
            <li><strong>PANTANGAN WAKTU MAKAN:</strong> <u>DILARANG minum teh, kopi, atau susu</u> minimal 1–2 jam sebelum dan sesudah makan. Senyawa tanin dan kalsium menghambat penyerapan zat besi hingga 80%.</li>
            <li><strong>Konsumsi Tablet Tambah Darah (TTD):</strong> Konsumsi suplemen zat besi (Ferrous Fumarate/Sulfate 60 mg besi elemental + asam folat) malam hari sebelum tidur bersama air putih atau air jeruk agar tidak memicu mual.</li>
          </ol>
        </div>
        """
    else:
        action_plan_html = f"""
        <div class="action-card action-green">
          <div class="action-card-header" style="color: #15803d;">
            🎉 APRESIASI KESEHATAN & PENGINGAT GAYA HIDUP SEHAT BERKELANJUTAN:
          </div>
          <p style="font-size: 11px; color: #14532d; margin: 4px 0 8px 0; line-height: 1.55;">
            <strong>Selamat dan apresiasi setinggi-tingginya kepada Anda!</strong> Hasil pemindaian konjungtiva dan estimasi hemoglobin Anda menunjukkan angka <strong>{hb_val:.1f} g/dL</strong> (Optimal &ge; {cutoff} g/dL). Vaskularisasi kapiler Anda padat, merah segar, dan pasokan oksigen jaringan tubuh berada dalam performa prima.
          </p>
          <div style="font-size: 11px; font-weight: 700; color: #166534; margin-top: 8px;">PANDUAN MEMPERTAHANKAN STATUS KESEHATAN DARAH:</div>
          <ul class="action-list">
            <li><strong>Prinsip Nutrisi 'Isi Piringku':</strong> Pertahankan porsi makan seimbang setiap hari: 1/2 piring sayuran & buah-buahan, 1/4 protein (hewani/nabati), dan 1/4 karbohidrat kompleks.</li>
            <li><strong>Kecukupan Hidrasi Harian:</strong> Minum air putih minimal 2 liter (8–10 gelas) per hari untuk menjaga kestabilan volume plasma darah dan sirkulasi eritrosit.</li>
            <li><strong>Istirahat dan Tidur Berkualitas 7–8 Jam:</strong> Proses eritropoiesis (pembentukan sel darah merah baru di sumsum tulang belakang) bekerja secara optimal saat fase tidur lelap di malam hari.</li>
            <li><strong>Manajemen Stres & Olahraga Rutin:</strong> Lakukan aktivitas fisik aerobik ringan hingga sedang (jalan santai, bersepeda, berenang) 30 menit sehari untuk melatih kebugaran kardiovaskular.</li>
            <li><strong>Skrining Berkala:</strong> Lakukan evaluasi pemindaian optik konjungtiva ini setiap 6–12 bulan, khususnya bagi wanita usia subur atau mereka yang beraktivitas fisik padat.</li>
          </ul>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8">
  <title>Lembar Hasil Pemeriksaan Skrining Anemia - AUDIT-{int(datetime.now().timestamp())}</title>
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; padding: 25px; color: #1e293b; background: #fff; line-height: 1.45; }}
    .header-table {{ width: 100%; border-bottom: 3px solid #2563eb; padding-bottom: 10px; margin-bottom: 16px; }}
    .hospital-title {{ font-size: 18px; font-weight: bold; color: #1e40af; }}
    .hospital-sub {{ font-size: 11px; color: #64748b; }}
    .report-title {{ font-size: 15px; font-weight: bold; text-align: right; color: #0f172a; }}
    
    .section-title {{ font-size: 12px; font-weight: bold; color: #2563eb; text-transform: uppercase; margin-top: 14px; margin-bottom: 6px; border-bottom: 1px solid #e2e8f0; padding-bottom: 3px; }}
    table.data-table {{ width: 100%; border-collapse: collapse; margin-bottom: 10px; font-size: 11px; }}
    table.data-table td {{ padding: 5px 8px; border: 1px solid #cbd5e1; }}
    .label-cell {{ background: #f8fafc; font-weight: 600; width: 26%; }}

    .result-banner {{ display: flex; align-items: center; justify-content: space-between; background: {badge_bg}; border: 2px solid {badge_color}; border-radius: 8px; padding: 12px 18px; margin: 12px 0; }}
    .hb-main {{ font-size: 26px; font-weight: 800; color: {badge_color}; }}
    .hb-unit {{ font-size: 13px; font-weight: normal; color: #64748b; }}
    .diag-badge {{ font-size: 13px; font-weight: bold; color: {badge_color}; text-transform: uppercase; }}

    .diag-statement-box {{ background: #f8fafc; border: 1px solid #cbd5e1; border-left: 5px solid {badge_color}; border-radius: 6px; padding: 10px 14px; margin: 10px 0; }}
    .diag-statement-title {{ font-size: 12px; font-weight: 800; color: {badge_color}; margin-bottom: 4px; }}
    .diag-statement-desc {{ font-size: 11px; color: #334155; line-height: 1.45; }}

    .action-card {{ border-radius: 8px; padding: 12px 14px; margin: 10px 0; font-size: 11px; border: 1px solid; }}
    .action-red {{ background: #fef2f2; border-color: #fca5a5; }}
    .action-yellow {{ background: #fffbeb; border-color: #fde68a; }}
    .action-green {{ background: #f0fdf4; border-color: #bbf7d0; }}
    .action-card-header {{ font-size: 11.5px; font-weight: 800; margin-bottom: 6px; }}
    .action-list {{ margin: 4px 0 4px 18px; padding: 0; line-height: 1.5; }}
    .action-list li {{ margin-bottom: 4px; }}

    .images-grid {{ display: flex; gap: 14px; margin: 10px 0; }}
    .img-card {{ flex: 1; border: 1px solid #cbd5e1; border-radius: 6px; padding: 6px; text-align: center; background: #f8fafc; }}
    .img-card img {{ max-width: 100%; height: 135px; object-fit: contain; border-radius: 4px; border: 1px solid #e2e8f0; background: #000; }}
    .img-caption {{ font-size: 10px; font-weight: 600; color: #475569; margin-top: 4px; }}

    .disclaimer {{ margin-top: 14px; padding: 8px 12px; background: #fff1f2; border-left: 4px solid #e11d48; font-size: 10px; color: #9f1239; line-height: 1.4; border-radius: 4px; }}
    .footer-sign {{ display: flex; justify-content: space-between; margin-top: 30px; font-size: 11px; }}
    .signature-box {{ text-align: center; width: 180px; }}
    .signature-line {{ margin-top: 40px; border-top: 1px solid #475569; }}
    
    @media print {{
      body {{ padding: 10px; }}
      button.btn-print {{ display: none; }}
    }}
  </style>
</head>
<body>

  <table class="header-table">
    <tr>
      <td>
        <div class="hospital-title">LABORATORIUM BIOMEDIS & TELEMEDIK</div>
        <div class="hospital-sub">Sistem Skrining Anemia Non-Invasif Berbasis Citra Konjungtiva (U-Net + CNN + Survey Klinis)</div>
      </td>
      <td style="text-align: right;">
        <div class="report-title">LEMBAR HASIL UJI LAB INSTRUMENTASI MEDIK</div>
        <div class="hospital-sub">Waktu Periksa: {current_time}</div>
      </td>
    </tr>
  </table>

  <div class="section-title">1. Data Demografis & Kuesioner Gejala Pasien</div>
  <table class="data-table">
    <tr>
      <td class="label-cell">Jenis Kelamin Pasien</td>
      <td>{patient.get('gender', '-').upper()}</td>
      <td class="label-cell">Batas Acuan WHO</td>
      <td>{cutoff:.1f} g/dL</td>
    </tr>
    <tr>
      <td class="label-cell">Usia Pasien</td>
      <td>{patient.get('age', '-')} Tahun</td>
      <td class="label-cell">Status Kehamilan</td>
      <td>{'Sedang Hamil' if patient.get('is_pregnant') else 'Tidak Hamil'}</td>
    </tr>
    <tr>
      <td class="label-cell">Gejala yang Dilaporkan</td>
      <td colspan="3"><ul style="margin:2px 0 2px 16px; padding:0;">{symptoms_html}</ul></td>
    </tr>
  </table>

  <div class="section-title">2. Hasil Diagnosis Hemoglobin & Tingkat Keparahan WHO</div>
  <div class="result-banner">
    <div>
      <div style="font-size: 10px; color: #64748b; font-weight: 600;">ESTIMASI KADAR HEMOGLOBIN (Hb)</div>
      <div class="hb-main">{hb_val:.1f} <span class="hb-unit">g/dL</span></div>
    </div>
    <div style="text-align: right;">
      <div style="font-size: 10px; color: #64748b; font-weight: 600;">KLASIFIKASI WHO</div>
      <div class="diag-badge">{severity} ({'RISIKO ANEMIA' if is_anemic else 'NORMAL'})</div>
      <div style="font-size: 10px; color: #64748b;">Confidence: {conf:.1f}%</div>
    </div>
  </div>

  <div class="diag-statement-box">
    <div class="diag-statement-title">{diag_title}</div>
    <div class="diag-statement-desc">
      Berdasarkan analisis fotometri konjungtiva palpebra dan model deep learning, kadar hemoglobin pasien diestimasi sebesar <strong>{hb_val:.1f} g/dL</strong> dengan batas acuan WHO sebesar <strong>{cutoff:.1f} g/dL</strong>.
    </div>
  </div>

  <div class="section-title">3. Tindakan Lanjutan & Panduan Pemulihan (Hasil Uji Lab)</div>
  {action_plan_html}

  <div class="section-title">4. Verifikasi Citra Medis (U-Net Semantic Mask & Grad-CAM XAI)</div>
  <div class="images-grid">
    <div class="img-card">
      <img src="{seg.get('mask_overlay_base64', '')}" alt="Segmentasi U-Net">
      <div class="img-caption">Masker Segmentasi U-Net (Kontur Konjungtiva)</div>
    </div>
    <div class="img-card">
      <img src="{xai.get('gradcam_image_base64', '')}" alt="Grad-CAM Heatmap">
      <div class="img-caption">Heatmap Grad-CAM (Atensi Vaskular Kapiler)</div>
    </div>
  </div>

  <div class="section-title">5. Parameter Fotometri & Kualitas Citra</div>
  <table class="data-table">
    <tr>
      <td class="label-cell">Erythema Index (EI)</td>
      <td>{c.get('erythema_index', '-')}</td>
      <td class="label-cell">CIELAB a* (Redness Axis)</td>
      <td>{c.get('mean_cielab_a_redness', '-')}</td>
    </tr>
    <tr>
      <td class="label-cell">Metode Segmentasi</td>
      <td>{seg.get('method', '-')}</td>
      <td class="label-cell">Skor Ketajaman (Laplacian)</td>
      <td>{q.get('blur_score', '-')} ({'Valid / Cukup Tajam' if q.get('is_sharp') else 'Agak Buram'})</td>
    </tr>
  </table>

  <div class="disclaimer">
    <strong>DISCLAIMER MEDIS:</strong> Lembar hasil pemeriksaan ini diterbitkan sebagai instrumen skrining awal berbantuan kecerdasan buatan (*Computer-Aided Screening*) dan kuesioner mandiri. Bukan pengganti diagnosis definitif uji laboratorium darah vena (*Complete Blood Count* / CBC).
  </div>

  <div class="footer-sign">
    <div class="signature-box">
      <div>Petugas Pemeriksa / Faskes</div>
      <div class="signature-line">( Tanda Tangan & Cap )</div>
    </div>
    <div class="signature-box">
      <div>Dokter Penanggung Jawab</div>
      <div class="signature-line">( dr. Sp.PK / Sp.PD )</div>
    </div>
  </div>

  <div style="text-align: center; margin-top: 18px;">
    <button class="btn-print" onclick="window.print()" style="padding: 9px 22px; background: #2563eb; color: #fff; border: none; border-radius: 6px; cursor: pointer; font-weight: bold;">
      Cetak / Simpan PDF
    </button>
  </div>

</body>
</html>
"""
    return html
