import streamlit as st
import streamlit.components.v1 as components
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader
import io
import re
import base64
import textwrap
from datetime import datetime

DISPLAY_IDENTITY = "Ayaz Asif from West Champaran Bettiah (8271515083)"
WATERMARK_MAIN = "AYAZ ASIF"
WATERMARK_SUB = "WEB COPY | 8271515083"

st.set_page_config(page_title=f"CTET Score Checker - {DISPLAY_IDENTITY}", page_icon="📝", layout="centered")

# Top Branding Banner
st.markdown(
    f"""
    <div style="background: linear-gradient(90deg, #1e3a8a, #1d4ed8); padding: 16px 18px; border-radius: 12px; color: white; text-align: center; margin-bottom: 16px; box-shadow: 0 4px 10px rgba(0,0,0,0.12);">
        <h2 style="margin:0; font-size: 22px;">📝 CTET Official OMR & Answer Key Score Checker</h2>
        <p style="margin:6px 0 0 0; font-size: 14px; color: #e0f2fe;"><b>✨ {DISPLAY_IDENTITY} ✨</b></p>
    </div>
    """,
    unsafe_allow_html=True
)

MULTI_ANS_MAP = {
    "1": {1}, "2": {2}, "3": {3}, "4": {4},
    "A": {1, 2}, "B": {1, 3}, "C": {1, 4},
    "D": {2, 3}, "E": {2, 4}, "F": {3, 4},
    "Z": {1, 2, 3, 4}, "9": {1, 2, 3, 4}
}

def get_font(size, bold=True):
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in font_paths:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()

def extract_answers_from_pdf(pdf_bytes, set_code, paper_type, subject_name, lang1_code, lang1_name, lang2_code, lang2_name):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    ans_dict = {}
    fallback_main = {}
    is_p1 = "Paper-1" in paper_type
    target_set = set_code.strip().upper()

    for page in reader.pages:
        text = page.extract_text() or ""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        header = " ".join(lines[:8]).upper()

        has_p2 = bool(re.search(r'PAPER[\s\-]*II\b|PAPER[\s\-]*2\b', header))
        has_p1 = bool(re.search(r'PAPER[\s\-]*I\b|PAPER[\s\-]*1\b', header)) and not has_p2

        if is_p1 and has_p2:
            continue
        if (not is_p1) and has_p1:
            continue

        set_pattern = rf'\bSET[\s:\-]+{re.escape(target_set)}\b'
        has_set_word = bool(re.search(r'\bSET\b', header))
        if has_set_word and not re.search(set_pattern, header):
            continue

        pairs = re.findall(r'\|\s*(\d{1,3})\s+([1-4A-FZ9])\s*(?=\|)', text)
        if not pairs:
            pairs = re.findall(r'\b(\d{1,3})\s+([1-4A-FZ9])\b', text)
        if not pairs:
            continue

        q_nums = [int(p[0]) for p in pairs]
        min_q = min(q_nums)

        l1_pattern = rf'(?:^|[\s\-:]){re.escape(lang1_code)}(?:$|[\s\-:])|\b{re.escape(lang1_name.upper())}\b'
        l2_pattern = rf'(?:^|[\s\-:]){re.escape(lang2_code)}(?:$|[\s\-:])|\b{re.escape(lang2_name.upper())}\b'

        is_lang1 = bool(re.search(l1_pattern, header)) and (min_q >= 60 or "-" in header)
        is_lang2 = bool(re.search(l2_pattern, header)) and (min_q >= 60 or "-" in header)

        is_main = False
        if not is_lang1 and not is_lang2 and min_q <= 35:
            if is_p1:
                is_main = True
            else:
                if "Mathematics" in subject_name and any(k in header for k in ["MATH", "SCIENCE", "MAIN"]):
                    is_main = True
                elif "Social" in subject_name and any(k in header for k in ["SOCIAL", "SST", "MAIN"]):
                    is_main = True
                else:
                    for q_str, val in pairs:
                        q = int(q_str)
                        if 1 <= q <= 90:
                            fallback_main[q] = val

        for q_str, val in pairs:
            q = int(q_str)
            if is_main and 1 <= q <= 90:
                ans_dict[q] = val
            if is_lang1 and 91 <= q <= 120:
                ans_dict[q] = val
            if is_lang2 and 121 <= q <= 150:
                ans_dict[q] = val

    if not is_p1:
        for q, val in fallback_main.items():
            if q not in ans_dict:
                ans_dict[q] = val

    return ans_dict

def scan_cbse_official_omr(file_bytes):
    file_arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(file_arr, cv2.IMREAD_COLOR)
    if img is None:
        return {q: "0" for q in range(1, 151)}, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    _, bin_edges = cv2.threshold(gray, 165, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(bin_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    answer_box = None
    best_area = 0
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        if (0.58 * w <= bw <= 0.76 * w) and (0.48 * h <= bh <= 0.64 * h) and (0.18 * w <= x <= 0.30 * w) and (0.26 * h <= y <= 0.36 * h):
            if area > best_area:
                best_area = area
                answer_box = (x, y, bw, bh)

    if answer_box is not None:
        bx, by, bw, bh = answer_box
    else:
        bx, by, bw, bh = int(w * 0.238), int(h * 0.312), int(w * 0.678), int(h * 0.546)

    roi_gray = gray[by:by + bh, bx:bx + bw]
    rh, rw = roi_gray.shape

    bg = cv2.GaussianBlur(roi_gray, (41, 41), 0)
    norm = cv2.divide(roi_gray, bg, scale=255)
    _, ink = cv2.threshold(norm, 192, 255, cv2.THRESH_BINARY_INV)

    h_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, rw // 18), 1)))
    v_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, rh // 18))))
    clean_ink = cv2.subtract(ink, cv2.bitwise_or(h_lines, v_lines))

    edges = cv2.Canny(norm, 45, 140)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_d = max(10, int(rw * 0.015))
    max_d = max(24, int(rw * 0.032))
    detected_circles = []
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        if min_d <= cw <= max_d and min_d <= ch <= max_d and 0.78 <= (cw / float(ch)) <= 1.28:
            cy_pt = y + ch / 2.0
            if cy_pt > rh * 0.035:
                detected_circles.append((x + cw / 2.0, cy_pt))

    if len(detected_circles) >= 60:
        ys = sorted([p[1] for p in detected_circles])
        first_row_y = float(np.percentile(ys, 1.5))
        last_row_y = float(np.percentile(ys, 98.5))
        row_step = (last_row_y - first_row_y) / 29.0
    else:
        first_row_y = rh * 0.052
        last_row_y = rh * 0.975
        row_step = (last_row_y - first_row_y) / 29.0

    col_w = rw / 5.0
    preview_img = img.copy()
    cv2.rectangle(preview_img, (bx, by), (bx + bw, by + bh), (255, 0, 0), 3)

    raw_scores = {}
    bubble_coords = {}
    snap_radius_sq = (max(8, int(rw * 0.014))) ** 2
    sample_rad = max(5, int(min(col_w * 0.085, row_step * 0.34)))

    for col_idx in range(5):
        col_left = col_idx * col_w
        first_b_x = col_left + col_w * 0.382
        b_step_x = (col_w * 0.545) / 3.0

        for row_idx in range(30):
            q_num = col_idx * 30 + row_idx + 1
            est_y = first_row_y + row_idx * row_step

            row_vals = []
            row_pts = []
            for opt_idx in range(4):
                est_x = first_b_x + opt_idx * b_step_x
                cx, cy = est_x, est_y

                if detected_circles:
                    nearest = min(detected_circles, key=lambda p: (p[0] - est_x) ** 2 + (p[1] - est_y) ** 2)
                    if (nearest[0] - est_x) ** 2 + (nearest[1] - est_y) ** 2 <= snap_radius_sq:
                        cx, cy = nearest

                icx, icy = int(round(cx)), int(round(cy))
                y_a, y_b = max(0, icy - sample_rad), min(rh, icy + sample_rad + 1)
                x_a, x_b = max(0, icx - sample_rad), min(rw, icx + sample_rad + 1)
                patch = clean_ink[y_a:y_b, x_a:x_b]

                ratio = (np.count_nonzero(patch) / float(patch.size)) if patch.size > 0 else 0.0
                row_vals.append(ratio)
                row_pts.append((bx + icx, by + icy))

            raw_scores[q_num] = row_vals
            bubble_coords[q_num] = row_pts

    all_max = [max(v) for v in raw_scores.values()]
    all_min = [min(v) for v in raw_scores.values()]
    empty_base = float(np.median(all_min))
    filled_med = float(np.percentile(all_max, 55))

    # Calibrated threshold: counts lightly shaded bubbles like Q.136 while keeping Q.75 scratch alert accurate
    filled_thresh = max(empty_base + 0.095, (empty_base + filled_med) * 0.33)
    partial_thresh = empty_base + (filled_thresh - empty_base) * 0.65

    omr_results = {}
    draw_r = max(6, int(rw * 0.011))
    for q_num in range(1, 151):
        vals = raw_scores[q_num]
        pts = bubble_coords[q_num]
        s_vals = sorted(vals, reverse=True)
        top1, top2 = s_vals[0], s_vals[1]

        dark_opts = [i + 1 for i, v in enumerate(vals) if v >= filled_thresh]
        partial_opts = [i + 1 for i, v in enumerate(vals) if partial_thresh <= v < filled_thresh]

        is_scratched = False
        if len(dark_opts) == 1 and (top2 >= empty_base + 0.16):
            is_scratched = True
        elif len(dark_opts) == 2 and (top1 - top2) > 0.16:
            is_scratched = True

        if len(dark_opts) >= 2 and not is_scratched:
            omr_results[q_num] = "M"
            for opt in dark_opts:
                cv2.circle(preview_img, pts[opt - 1], draw_r, (0, 165, 255), 2)
        elif is_scratched:
            omr_results[q_num] = "S"
            for opt in dark_opts:
                cv2.circle(preview_img, pts[opt - 1], draw_r, (0, 0, 255), 2)
        elif len(dark_opts) == 1:
            best_opt = dark_opts[0]
            omr_results[q_num] = str(best_opt)
            cv2.circle(preview_img, pts[best_opt - 1], draw_r, (0, 200, 0), 2)
        elif len(partial_opts) >= 1:
            omr_results[q_num] = "D"
            cv2.circle(preview_img, pts[partial_opts[0] - 1], draw_r, (255, 0, 255), 2)
        else:
            omr_results[q_num] = "0"

    py1, py2 = max(0, by - 25), min(h, by + bh + 25)
    px1, px2 = max(0, bx - 25), min(w, bx + bw + 25)
    grid_preview = preview_img[py1:py2, px1:px2]
    _, p_buf = cv2.imencode(".jpg", grid_preview, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return omr_results, p_buf.tobytes()

def generate_watermarked_scorecard(paper_name, set_code, lang1, lang2, rows_data, total_att, total_corr, total_inc, notes_list):
    wrapped_notes = []
    for note in notes_list:
        wrapped_notes.extend(textwrap.wrap(note, width=88))

    width = 1000
    height = 730 + (len(wrapped_notes) * 32)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    font_title = get_font(24, bold=True)
    font_sub = get_font(15, bold=False)
    font_meta = get_font(17, bold=True)
    font_th = get_font(16, bold=True)
    font_td = get_font(16, bold=False)
    font_tot = get_font(17, bold=True)
    font_note_h = get_font(16, bold=True)
    font_note = get_font(15, bold=False)
    font_foot = get_font(14, bold=True)

    draw.rectangle([14, 14, width - 14, height - 14], outline="#1e3a8a", width=4)
    draw.rectangle([22, 22, width - 22, height - 22], outline="#93c5fd", width=2)

    draw.rectangle([24, 24, width - 24, 128], fill="#1e3a8a")
    draw.text((42, 38), "CTET OMR EVALUATION SCORECARD (WEB COPY)", fill="white", font=font_title)
    draw.text((42, 78), f"{DISPLAY_IDENTITY}   |   Date: {datetime.now().strftime('%d-%m-%Y %I:%M %p')}", fill="#dbeafe", font=font_sub)

    draw.text((42, 148), f"Exam: {paper_name}     |     Booklet Set: {set_code}", fill="#111827", font=font_meta)
    draw.text((42, 180), f"Language-1 (Q.91-120): {lang1}     |     Language-2 (Q.121-150): {lang2}", fill="#111827", font=font_meta)

    y = 228
    draw.rectangle([40, y, width - 40, y + 44], fill="#e0e7ff", outline="#1e3a8a", width=2)
    headers = ["Subject / Section", "Total Q", "Attempted", "Correct", "Incorrect", "Marks"]
    x_pos = [52, 435, 535, 655, 765, 880]
    for h_text, xp in zip(headers, x_pos):
        draw.text((xp, y + 12), h_text, fill="#1e3a8a", font=font_th)

    y += 44
    for sec_name, q_cnt, att, corr, inc in rows_data:
        draw.rectangle([40, y, width - 40, y + 46], outline="#cbd5e1", width=1)
        clean_sec = re.sub(r'[^\x00-\x7F]+', '', sec_name).strip() or sec_name
        vals = [clean_sec[:42], str(q_cnt), str(att), str(corr), str(inc), str(corr)]
        for val_text, xp in zip(vals, x_pos):
            draw.text((xp, y + 13), val_text, fill="#1f2937", font=font_td)
        y += 46

    draw.rectangle([40, y, width - 40, y + 50], fill="#dbeafe", outline="#1e3a8a", width=2)
    tot_vals = ["GRAND TOTAL (OUT OF 150)", "150", str(total_att), str(total_corr), str(total_inc), f"{total_corr} / 150"]
    for val_text, xp in zip(tot_vals, x_pos):
        draw.text((xp, y + 15), val_text, fill="#1e3a8a", font=font_tot)

    y += 72
    draw.text((42, y), "IMPORTANT EVALUATION NOTES (OMR AUDIT):", fill="#b91c1c", font=font_note_h)
    y += 30
    for w_line in wrapped_notes:
        draw.text((52, y), w_line, fill="#1f2937", font=font_note)
        y += 28

    draw.line([(40, height - 68), (width - 40, height - 68)], fill="#cbd5e1", width=1)
    draw.text((42, height - 54), f"Official Web Copy - {DISPLAY_IDENTITY}", fill="#374151", font=font_foot)

    wm_canvas = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    wm_draw = ImageDraw.Draw(wm_canvas)
    font_wm_big = get_font(96, bold=True)
    font_wm_sub = get_font(34, bold=True)

    bbox1 = wm_draw.textbbox((0, 0), WATERMARK_MAIN, font=font_wm_big)
    w1, h1 = bbox1[2] - bbox1[0], bbox1[3] - bbox1[1]
    bbox2 = wm_draw.textbbox((0, 0), WATERMARK_SUB, font=font_wm_sub)
    w2, h2 = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]

    cx, cy = width // 2, height // 2
    wm_draw.text((cx - w1 // 2, cy - h1 // 2 - 20), WATERMARK_MAIN, fill=(140, 145, 155, 58), font=font_wm_big)
    wm_draw.text((cx - w2 // 2, cy + h1 // 2 + 5), WATERMARK_SUB, fill=(140, 145, 155, 58), font=font_wm_sub)

    wm_rotated = wm_canvas.rotate(26, resample=Image.BICUBIC, expand=False)
    final_img = Image.alpha_composite(img.convert("RGBA"), wm_rotated).convert("RGB")

    buf = io.BytesIO()
    final_img.save(buf, format="PNG")
    return buf.getvalue()

if "paper" not in st.session_state:
    st.session_state.paper = None
if "scanned_omr" not in st.session_state:
    st.session_state.scanned_omr = None
if "official_ans" not in st.session_state:
    st.session_state.official_ans = None
if "preview_bytes" not in st.session_state:
    st.session_state.preview_bytes = None

col1, col2 = st.columns(2)
with col1:
    if st.button("📘 CTET Paper-1 (Class 1-5) के लिए क्लिक करें", use_container_width=True):
        st.session_state.paper = "Paper-1 (Class 1 to 5)"
        st.session_state.scanned_omr = None
with col2:
    if st.button("📗 CTET Paper-2 (Class 6-8) के लिए क्लिक करें", use_container_width=True):
        st.session_state.paper = "Paper-2 (Class 6 to 8)"
        st.session_state.scanned_omr = None

if st.session_state.paper:
    st.divider()
    st.subheader(f"🔹 {st.session_state.paper} स्कोर कैलकुलेटर")

    set_options = [chr(i) for i in range(65, 91)]
    set_code = st.selectbox("📑 Question Booklet का Set Code चुनें (OMR पर लिखा कोड):", set_options, index=0)

    paper2_subject = None
    if st.session_state.paper == "Paper-2 (Class 6 to 8)":
        paper2_subject = st.selectbox(
            "📚 मुख्य विषय (प्र. 31 से 90 — कुल 60 प्रश्न) चुनें:",
            [
                "Mathematics & Science (प्र. 31 से 90)",
                "Social Studies / Social Science (प्र. 31 से 90)"
            ]
        )

    lang_options = [
        "Hindi (02)", "English (01)", "Sanskrit (16)", "Urdu (20)", "Maithili (25)",
        "Assamese (03)", "Bengali (04)", "Bodo (21)", "Dogri (22)", "Garo (05)",
        "Gujarati (06)", "Kannada (07)", "Kashmiri (23)", "Khasi (08)", "Konkani (24)",
        "Malayalam (09)", "Manipuri (10)", "Marathi (11)", "Mizo (12)", "Nepali (13)",
        "Odia (14)", "Punjabi (15)", "Santhali (26)", "Sindhi (27)", "Tamil (17)",
        "Telugu (18)", "Tibetan (19)"
    ]
    l_col1, l_col2 = st.columns(2)
    with l_col1:
        lang1 = st.selectbox("🗣️ Language-1 (प्र. 91 से 120) चुनें:", lang_options, index=0)
    with l_col2:
        lang2 = st.selectbox("🗣️ Language-2 (प्र. 121 से 150) चुनें:", lang_options, index=1)

    ans_pdf = st.file_uploader("1️⃣ Official Answer Key PDF अटैच करें (सभी सेट और भाषाओं वाली)", type=["pdf"])
    omr_file = st.file_uploader("2️⃣ आयोग से डाउनलोड की गई OMR कॉपी अटैच करें (JPG/PNG)", type=["jpg", "jpeg", "png"])

    if st.button("⚡ 1 सेकंड में स्कैन करें (Instant Scan & Calculate)", type="primary"):
        if lang1 == lang2:
            st.warning("⚠️ Language-1 और Language-2 एक ही भाषा नहीं हो सकतीं। कृपया दो अलग-अलग भाषाएं चुनें।")
        elif not ans_pdf or not omr_file:
            st.warning("कृपया Answer Key PDF और OMR शीट दोनों फाइलें अपलोड करें।")
        else:
            ans_bytes = ans_pdf.read()
            omr_bytes = omr_file.read()

            clean_subject = paper2_subject.split(" (")[0] if paper2_subject else "Mathematics & EVS"
            clean_lang1 = lang1.split(" (")[0]
            lang1_code = lang1.split("(")[1].replace(")", "")
            clean_lang2 = lang2.split(" (")[0]
            lang2_code = lang2.split("(")[1].replace(")", "")

            official_answers = extract_answers_from_pdf(
                ans_bytes, set_code, st.session_state.paper, clean_subject, lang1_code, clean_lang1, lang2_code, clean_lang2
            )
            if len(official_answers) < 90:
                st.error(f"⚠️ इस Answer Key PDF में Set '{set_code}' या चुनी गई भाषा ({clean_lang1}/{clean_lang2}) का डेटा नहीं मिला। कृपया सही Set Code जांचें।")
            else:
                omr_answers, prev_img = scan_cbse_official_omr(omr_bytes)
                st.session_state.scanned_omr = omr_answers
                st.session_state.official_ans = official_answers
                st.session_state.preview_bytes = prev_img

    if st.session_state.scanned_omr and st.session_state.official_ans:
        clean_subject = paper2_subject.split(" (")[0] if paper2_subject else "Mathematics & EVS"
        clean_lang1 = lang1.split(" (")[0]
        clean_lang2 = lang2.split(" (")[0]

        if st.session_state.preview_bytes:
            with st.expander("🟢 OMR स्कैन विज़ुअल जांच (केवल 001 से 150 बॉक्स का लाइव स्कैन देखें)", expanded=False):
                st.image(st.session_state.preview_bytes, caption="नीला बॉक्स = 001-150 क्षेत्र | हरा = सामान्य गोला | नारंगी = 2+ गोले | लाल = खुरचा हुआ", use_container_width=True)

        with st.expander("✏️ 1-क्लिक सुधार बॉक्स (यदि किसी प्रश्न का गोला बदलना हो तो यहाँ क्लिक करें)", expanded=False):
            st.caption("संकेत: 1, 2, 3, 4 = विकल्प | 0 = खाली | M = 2+ गोले | S = खुरचा हुआ | D = अधूरा गोला")
            valid_choices = ["0", "1", "2", "3", "4", "M", "S", "D"]
            updated_omr = dict(st.session_state.scanned_omr)

            for block_start in range(1, 151, 30):
                st.markdown(f"**प्रश्न {block_start} से {block_start + 29}:**")
                cols = st.columns(6)
                for offset in range(30):
                    q = block_start + offset
                    curr_val = updated_omr.get(q, "0")
                    if curr_val not in valid_choices:
                        curr_val = "0"
                    with cols[offset % 6]:
                        updated_omr[q] = st.selectbox(
                            f"Q.{q}", valid_choices, index=valid_choices.index(curr_val), key=f"edit_q_{q}"
                        )
            st.session_state.scanned_omr = updated_omr

        omr_answers = st.session_state.scanned_omr
        official_answers = st.session_state.official_ans

        if st.session_state.paper == "Paper-1 (Class 1 to 5)":
            sections = [
                ("Child Development & Pedagogy (CDP, Q.1-30)", "बाल विकास एवं शिक्षणशास्त्र (CDP, Q. 1–30)", 1, 30),
                ("Mathematics (Q.31-60)", "गणित (Mathematics, Q. 31–60)", 31, 60),
                ("Environmental Studies (EVS, Q.61-90)", "पर्यावरण अध्ययन (EVS, Q. 61–90)", 61, 90),
                (f"Language-I: {clean_lang1} (Q.91-120)", f"भाषा-I: {clean_lang1} (Q. 91–120)", 91, 120),
                (f"Language-II: {clean_lang2} (Q.121-150)", f"भाषा-II: {clean_lang2} (Q. 121–150)", 121, 150),
            ]
        else:
            sections = [
                ("Child Development & Pedagogy (CDP, Q.1-30)", "बाल विकास एवं शिक्षणशास्त्र (CDP, Q. 1–30)", 1, 30),
                (f"{clean_subject} (Q.31-90)", f"{clean_subject} (Q. 31–90)", 31, 90),
                (f"Language-I: {clean_lang1} (Q.91-120)", f"भाषा-I: {clean_lang1} (Q. 91–120)", 91, 120),
                (f"Language-II: {clean_lang2} (Q.121-150)", f"भाषा-II: {clean_lang2} (Q. 121–150)", 121, 150),
            ]

        multiple_qs, scratched_qs, doubtful_qs = [], [], []
        for q in range(1, 151):
            val = omr_answers.get(q, "0")
            if val == "M":
                multiple_qs.append(str(q))
            elif val == "S":
                scratched_qs.append(str(q))
            elif val == "D":
                doubtful_qs.append(str(q))

        st.success(f"✅ मूल्यांकन तैयार है! (Set: {set_code} | Lang-1: {clean_lang1} | Lang-2: {clean_lang2})")

        total_att, total_corr, total_inc = 0, 0, 0
        table_md = "| विषय (Subject) | कुल प्रश्न | हल किए (Attempted) | सही (Correct) | गलत (Incorrect) | प्राप्त अंक |\n|---|---|---|---|---|---|\n"
        img_rows = []

        for eng_sec, hi_sec, start_q, end_q in sections:
            q_count = end_q - start_q + 1
            att, corr, inc = 0, 0, 0
            for q in range(start_q, end_q + 1):
                u_val = omr_answers.get(q, "0")
                c_code = str(official_answers.get(q, "")).strip()
                valid_set = MULTI_ANS_MAP.get(c_code, set())

                if u_val != "0":
                    att += 1
                    if u_val in {"1", "2", "3", "4"} and int(u_val) in valid_set:
                        corr += 1
                    else:
                        inc += 1

            total_att += att
            total_corr += corr
            total_inc += inc
            table_md += f"| {hi_sec} | {q_count} | {att} | {corr} | {inc} | **{corr}** |\n"
            img_rows.append((eng_sec, q_count, att, corr, inc))

        table_md += f"| **कुल योग (Total)** | **150** | **{total_att}** | **{total_corr}** | **{total_inc}** | **{total_corr} / 150** |"
        st.markdown(table_md)
        st.subheader(f"🏆 अंतिम स्कोर: {total_corr} / 150")

        st.markdown("### 📌 विशेष OMR ऑडिट नोट (Special Notes):")
        english_notes = []
        if multiple_qs:
            st.warning(f"⚠️ **एक से अधिक गोले (2 या 3 गोले):** प्रश्न संख्या **{', '.join(multiple_qs)}** पर एक से अधिक गोले रंगे गए हैं, इसलिए आयोग के नियमनुसार इन्हें काउंट नहीं किया गया है (0 अंक)।")
            english_notes.append(f"- Multiple bubbles filled on Q.No: {', '.join(multiple_qs)} (Not counted / 0 Marks)")
        if scratched_qs:
            st.error(f"🚫 **खुरचा / मिटाया हुआ गोला (Scratched/Erased):** प्रश्न संख्या **{', '.join(scratched_qs)}** पर ब्लेड/नाखून से गोला खुरचा या मिटाया गया है, इसलिए इसे अमान्य माना गया है (0 अंक)।")
            english_notes.append(f"- Scratched/Erased bubble detected on Q.No: {', '.join(scratched_qs)} (Invalid / 0 Marks)")
        if doubtful_qs:
            st.info(f"🔍 **अधूरा / हल्का गोला (1/3 से कम संदिग्ध):** प्रश्न संख्या **{', '.join(doubtful_qs)}** पर गोला अधूरा या बहुत हल्का रंगा गया है (संदिग्ध), इसलिए इसे काउंट नहीं किया गया है।")
            english_notes.append(f"- Partial/Doubtful shading (<1/3) on Q.No: {', '.join(doubtful_qs)} (Not counted)")
        if not (multiple_qs or scratched_qs or doubtful_qs):
            st.info("✅ आपकी OMR शीट में कोई भी दोहरा (Multiple), खुरचा हुआ (Scratched) या अधूरा गोला नहीं पाया गया।")
            english_notes.append("- Clean OMR: No multiple, scratched, or partial bubbles detected.")

        card_bytes = generate_watermarked_scorecard(
            st.session_state.paper, set_code, clean_lang1, clean_lang2,
            img_rows, total_att, total_corr, total_inc, english_notes
        )

        st.markdown("### 🪪 आधिकारिक Web Copy स्कोरकार्ड (Watermark सहित)")
        st.image(card_bytes, caption=f"Web Copy - {DISPLAY_IDENTITY}", use_container_width=True)

        b64_img = base64.b64encode(card_bytes).decode()
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            st.download_button(
                label="📥 स्कोरकार्ड डाउनलोड करें (Download)",
                data=card_bytes,
                file_name="CTET_Scorecard_Ayaz_Asif.png",
                mime="image/png",
                use_container_width=True
            )
        with btn_col2:
            components.html(
                f"""
                <button onclick="var w=window.open(''); w.document.write('<img src=\\'data:image/png;base64,{b64_img}\\' style=\\'width:100%;max-width:850px;\\' onload=\\'window.print();window.close()\\'/>'); w.document.close();"
                style="width:100%; padding:10px; background-color:#1e3a8a; color:white; border:none; border-radius:8px; font-size:15px; font-weight:bold; cursor:pointer;">
                🖨️ प्रिंट करें (Print Scorecard)
                </button>
                """,
                height=50
            )

        with st.expander("🔍 प्रश्न-वार मिलान देखें (Q1 से Q150 क्रॉस-चेक करें)"):
            detail_rows = []
            for q in range(1, 151):
                u_val = omr_answers.get(q, "0")
                c_code = str(official_answers.get(q, "-")).strip()
                valid_set = MULTI_ANS_MAP.get(c_code, set())
                if u_val == "0":
                    status = "⚪ छोड़ा"
                elif u_val == "M":
                    status = "⚠️ 2+ गोले"
                elif u_val == "S":
                    status = "🚫 खुरचा हुआ"
                elif u_val == "D":
                    status = "🔍 अधूरा गोला"
                elif int(u_val) in valid_set:
                    status = "✅ सही"
                else:
                    status = "❌ गलत"
                detail_rows.append(f"**Q{q}**: OMR=`{u_val}` | Key=`{c_code}` ({status})")
            st.markdown(" &nbsp;|&nbsp; ".join(detail_rows))

# Bottom Branding Footer
st.divider()
st.markdown(
    f"""
    <div style="text-align: center; color: #374151; font-size: 13px; padding: 10px;">
        © 2026 <b>{DISPLAY_IDENTITY}</b> | All Rights Reserved.<br>
        यह स्कोरकार्ड <b>{DISPLAY_IDENTITY}</b> द्वारा निर्मित टूल के माध्यम से त्वरित स्व-मूल्यांकन (Web Copy) के लिए बनाया गया है।
    </div>
    """,
    unsafe_allow_html=True
)
