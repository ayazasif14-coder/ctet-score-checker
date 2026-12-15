import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from PIL import Image, ImageEnhance, ImageDraw
from pypdf import PdfReader
import io
import json
import re
import time
import base64
from datetime import datetime

CREATOR_NAME = "Ayaz Asif"
CREATOR_WATERMARK = "AYAZ ASIF"
CREATOR_TAGLINE = "Created & Powered by Ayaz Asif | Official CTET OMR Analyzer"

st.set_page_config(page_title=f"CTET Score Checker - {CREATOR_NAME}", page_icon="📝", layout="centered")

# Top Branding Banner
st.markdown(
    f"""
    <div style="background: linear-gradient(90deg, #1e3a8a, #2563eb); padding: 14px 18px; border-radius: 10px; color: white; text-align: center; margin-bottom: 15px;">
        <h2 style="margin:0; font-size: 22px;">📝 CTET Official OMR & Answer Key Score Checker</h2>
        <p style="margin:5px 0 0 0; font-size: 14px; color: #dbeafe;"><b>✨ {CREATOR_TAGLINE} ✨</b></p>
    </div>
    """,
    unsafe_allow_html=True
)

API_KEY = st.secrets.get("GEMINI_API_KEY", "")

MULTI_ANS_MAP = {
    "1": {1}, "2": {2}, "3": {3}, "4": {4},
    "A": {1, 2}, "B": {1, 3}, "C": {1, 4},
    "D": {2, 3}, "E": {2, 4}, "F": {3, 4},
    "Z": {1, 2, 3, 4}, "9": {1, 2, 3, 4}
}

def call_gemini_smart(client, contents):
    active_models = [
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite"
    ]
    last_err = None
    for model_name in active_models:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0
                    )
                )
            except Exception as e:
                last_err = e
                time.sleep(2)
    raise last_err

def parse_omr_safely(raw_text):
    try:
        data = json.loads(raw_text)
        return {int(k): str(v).strip().upper() for k, v in data.items()}
    except Exception:
        pairs = re.findall(r'"(\d{1,3})"\s*:\s*"?([0-4MSD])"?', raw_text, re.IGNORECASE)
        return {int(k): str(v).strip().upper() for k, v in pairs}

def parse_key_safely(raw_text):
    try:
        data = json.loads(raw_text)
        return {int(k): str(v).strip().upper() for k, v in data.items()}
    except Exception:
        pairs = re.findall(r'"(\d{1,3})"\s*:\s*"?([1-4A-FZ9])"?', raw_text, re.IGNORECASE)
        return {int(k): str(v).strip().upper() for k, v in pairs}

def extract_answers_from_pdf(pdf_bytes, set_code, paper_type, subject_name, lang1_code, lang2_code):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    paper_tag = "PAPER-I-" if "Paper-1" in paper_type else "PAPER-II-"
    ans_dict = {}

    for page in reader.pages:
        text = page.extract_text() or ""
        header_lines = "\n".join(text.splitlines()[:4])
        if f"Set :- {set_code}" not in header_lines and f"Set:- {set_code}" not in header_lines:
            continue
        if paper_tag not in header_lines:
            continue

        pairs = re.findall(r'\|\s*(\d{1,3})\s+([1-4A-FZ9])\s*(?=\|)', text)
        if not pairs:
            pairs = re.findall(r'\b(\d{1,3})\s+([1-4A-FZ9])\b', text)

        is_main = "MAIN" in header_lines
        is_p2_sub = False
        if "Paper-2" in paper_type:
            if "Mathematics" in subject_name and ("MATH" in header_lines.upper() or "SCIENCE" in header_lines.upper()):
                is_p2_sub = True
            elif "Social" in subject_name and ("SOCIAL" in header_lines.upper()):
                is_p2_sub = True

        is_lang1 = f"-{lang1_code}-" in header_lines
        is_lang2 = f"-{lang2_code}-" in header_lines

        for q_str, val in pairs:
            q = int(q_str)
            if (is_main or is_p2_sub) and 1 <= q <= 90:
                ans_dict[q] = val
            if is_lang1 and 91 <= q <= 120:
                ans_dict[q] = val
            if is_lang2 and 121 <= q <= 150:
                ans_dict[q] = val

    return ans_dict

def generate_watermarked_scorecard(paper_name, set_code, lang1, lang2, rows_data, total_att, total_corr, total_inc, notes_list):
    width = 950
    note_lines = len(notes_list)
    height = 670 + (note_lines * 34)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    # Outer Border
    draw.rectangle([15, 15, width - 15, height - 15], outline="#1e3a8a", width=4)
    draw.rectangle([23, 23, width - 23, height - 23], outline="#93c5fd", width=2)

    # Header Box
    draw.rectangle([25, 25, width - 25, 120], fill="#1e3a8a")
    draw.text((45, 42), "CTET OMR EVALUATION SCORECARD (WEB COPY)", fill="white")
    draw.text((45, 75), f"Created & Verified By: {CREATOR_NAME}  |  Date: {datetime.now().strftime('%d-%m-%Y %I:%M %p')}", fill="#dbeafe")

    # Exam Metadata
    draw.text((45, 140), f"Exam: {paper_name}   |   Booklet Set: {set_code}", fill="#111827")
    draw.text((45, 170), f"Language-1 (Q91-120): {lang1}   |   Language-2 (Q121-150): {lang2}", fill="#111827")

    # Table Header
    y = 215
    draw.rectangle([40, y, width - 40, y + 40], fill="#e0e7ff", outline="#1e3a8a", width=1)
    headers = ["Subject / Section", "Total Q", "Attempted", "Correct", "Incorrect", "Marks"]
    x_pos = [50, 410, 505, 615, 715, 825]
    for h_text, xp in zip(headers, x_pos):
        draw.text((xp, y + 12), h_text, fill="#1e3a8a")

    # Table Rows
    y += 40
    for sec_name, q_cnt, att, corr, inc in rows_data:
        draw.rectangle([40, y, width - 40, y + 42], outline="#cbd5e1", width=1)
        clean_sec = re.sub(r'[^\x00-\x7F]+', '', sec_name).strip()
        if not clean_sec:
            clean_sec = sec_name
        vals = [clean_sec[:42], str(q_cnt), str(att), str(corr), str(inc), str(corr)]
        for val_text, xp in zip(vals, x_pos):
            draw.text((xp, y + 13), val_text, fill="#1f2937")
        y += 42

    # Total Row
    draw.rectangle([40, y, width - 40, y + 46], fill="#dbeafe", outline="#1e3a8a", width=2)
    tot_vals = ["GRAND TOTAL (OUT OF 150)", "150", str(total_att), str(total_corr), str(total_inc), f"{total_corr} / 150"]
    for val_text, xp in zip(tot_vals, x_pos):
        draw.text((xp, y + 15), val_text, fill="#1e3a8a")

    # Notes Section
    y += 65
    draw.text((45, y), "IMPORTANT EVALUATION NOTES (OMR AUDIT):", fill="#b91c1c")
    y += 28
    for note in notes_list:
        draw.text((55, y), f"* {note}", fill="#374151")
        y += 30

    # Footer
    draw.text((45, height - 55), f"Official Web Copy Watermark: {CREATOR_NAME} | Auto-Verified System", fill="#6b7280")

    # Diagonal Repeating Watermark Layer (Bihar Board Web Copy Style)
    wm_layer = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    wm_draw = ImageDraw.Draw(wm_layer)
    wm_text = f"WEB COPY - {CREATOR_WATERMARK}   " * 4
    for wy in range(-100, height + 200, 135):
        wm_draw.text((20, wy), wm_text, fill=(30, 58, 138, 45))
    wm_rotated = wm_layer.rotate(22, expand=False)

    final_img = Image.alpha_composite(img.convert("RGBA"), wm_rotated).convert("RGB")
    buf = io.BytesIO()
    final_img.save(buf, format="PNG")
    return buf.getvalue()

if "paper" not in st.session_state:
    st.session_state.paper = None

col1, col2 = st.columns(2)
with col1:
    if st.button("📘 CTET Paper-1 (Class 1-5) के लिए क्लिक करें", use_container_width=True):
        st.session_state.paper = "Paper-1 (Class 1 to 5)"
with col2:
    if st.button("📗 CTET Paper-2 (Class 6-8) के लिए क्लिक करें", use_container_width=True):
        st.session_state.paper = "Paper-2 (Class 6 to 8)"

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
    omr_file = st.file_uploader("2️⃣ छात्र की OMR कॉपी अटैच करें (PDF या साफ फोटो)", type=["pdf", "jpg", "jpeg", "png"])

    if st.button("🔍 सटीक स्कोर चेक करें (Analyze & Calculate)", type="primary"):
        if not API_KEY:
            st.error("कृपया Streamlit Settings में GEMINI_API_KEY सेट करें।")
        elif lang1 == lang2:
            st.warning("⚠️ Language-1 और Language-2 एक ही भाषा नहीं हो सकतीं। कृपया दो अलग-अलग भाषाएं चुनें।")
        elif not ans_pdf or not omr_file:
            st.warning("कृपया Answer Key PDF और OMR शीट दोनों फाइलें अपलोड करें।")
        else:
            with st.spinner("हाई-कंट्रास्ट स्कैन द्वारा सभी 150 गोलों, दोहरे उत्तरों, खुरचे व अधूरे गोलों की जांच हो रही है..."):
                try:
                    ans_bytes = ans_pdf.read()
                    omr_bytes = omr_file.read()

                    clean_subject = paper2_subject.split(" (")[0] if paper2_subject else "Mathematics & EVS"
                    clean_lang1 = lang1.split(" (")[0]
                    lang1_code = lang1.split("(")[1].replace(")", "")
                    clean_lang2 = lang2.split(" (")[0]
                    lang2_code = lang2.split("(")[1].replace(")", "")

                    official_answers = extract_answers_from_pdf(
                        ans_bytes, set_code, st.session_state.paper, clean_subject, lang1_code, lang2_code
                    )

                    client = genai.Client(api_key=API_KEY)
                    omr_mime = "application/pdf" if omr_file.name.lower().endswith(".pdf") else "image/jpeg"

                    if len(official_answers) < 140:
                        key_prompt = f"""
                        Extract exact official answers for Set '{set_code}' ({st.session_state.paper}) from this PDF:
                        - Q1-30: CDP, Q31-90: {clean_subject}, Q91-120: {clean_lang1}, Q121-150: {clean_lang2}.
                        Return a JSON object mapping "1".."150" to string value ("1","2","3","4","A","B","C","D","E","F","Z").
                        """
                        k_resp = call_gemini_smart(
                            client, [types.Part.from_bytes(data=ans_bytes, mime_type="application/pdf"), key_prompt]
                        )
                        official_answers = parse_key_safely(k_resp.text)

                    audit_instruction = """
                    Strictly follow CBSE CTET OMR evaluation rules for every single row:
                    - If exactly ONE bubble (1, 2, 3, or 4) is properly darkened (>1/3 filled) and no other bubble is marked/scratched, output "1", "2", "3", or "4".
                    - If NO bubble is darkened at all, output "0".
                    - If MORE THAN ONE bubble (2 or 3 bubbles) is darkened in the same row, output "M".
                    - If any bubble is SCRATCHED with blade/nail, erased, damaged, or whitener is used, output "S".
                    - If a bubble is only PARTIALLY/LIGHTLY shaded (less than 1/3 filled / doubtful), output "D".
                    Return ONE JSON object mapping question number string ("1" to "150") to one of: "0", "1", "2", "3", "4", "M", "S", "D".
                    """

                    omr_answers = {}
                    if omr_mime == "image/jpeg":
                        img = Image.open(io.BytesIO(omr_bytes)).convert("L")
                        img = ImageEnhance.Contrast(img).enhance(1.8).convert("RGB")
                        w, h = img.size
                        grid_img = img.crop((int(w * 0.16), int(h * 0.30), int(w * 0.99), int(h * 0.95)))
                        gw, gh = grid_img.size

                        col_ranges = [(1, 30), (31, 60), (61, 90), (91, 120), (121, 150)]
                        single_call_contents = [
                            f"You are reading 5 high-contrast zoomed columns of a CTET OMR sheet. Each image shows 1 column of 30 rows with question number on left and 4 bubbles (1), (2), (3), (4). {audit_instruction}"
                        ]
                        for idx, (q_start, q_end) in enumerate(col_ranges):
                            left = max(0, int(gw * (idx * 0.20 - 0.03)))
                            right = min(gw, int(gw * ((idx + 1) * 0.20 + 0.03)))
                            col_crop = grid_img.crop((left, 0, right, gh))
                            buf = io.BytesIO()
                            col_crop.save(buf, format="JPEG", quality=98)
                            single_call_contents.append(f"Image {idx+1} (Questions {q_start} to {q_end}):")
                            single_call_contents.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))

                        o_resp = call_gemini_smart(client, single_call_contents)
                        omr_answers = parse_omr_safely(o_resp.text)
                    else:
                        omr_prompt = f"Read all 150 questions (5 columns of 30 rows each: 1-30, 31-60, 61-90, 91-120, 121-150) on this CTET OMR sheet. {audit_instruction}"
                        o_resp = call_gemini_smart(
                            client, [types.Part.from_bytes(data=omr_bytes, mime_type=omr_mime), omr_prompt]
                        )
                        omr_answers = parse_omr_safely(o_resp.text)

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

                    st.success(f"✅ मूल्यांकन पूरा हो गया! (Set: {set_code} | Lang-1: {clean_lang1} | Lang-2: {clean_lang2})")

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
                        english_notes.append(f"Multiple bubbles filled on Q.No: {', '.join(multiple_qs)} (Not counted / 0 Marks)")
                    if scratched_qs:
                        st.error(f"🚫 **खुरचा / मिटाया हुआ गोला (Scratched/Erased):** प्रश्न संख्या **{', '.join(scratched_qs)}** पर ब्लेड/नाखून से गोला खुरचा या मिटाया गया है, इसलिए इसे अमान्य माना गया है (0 अंक)।")
                        english_notes.append(f"Scratched/Erased bubble detected on Q.No: {', '.join(scratched_qs)} (Invalid / 0 Marks)")
                    if doubtful_qs:
                        st.info(f"🔍 **अधूरा / हल्का गोला (1/3 से कम संदिग्ध):** प्रश्न संख्या **{', '.join(doubtful_qs)}** पर गोला अधूरा या बहुत हल्का रंगा गया है (संदिग्ध), इसलिए इसे काउंट नहीं किया गया है।")
                        english_notes.append(f"Partial/Doubtful shading (<1/3) on Q.No: {', '.join(doubtful_qs)} (Not counted)")
                    if not (multiple_qs or scratched_qs or doubtful_qs):
                        st.info("✅ आपकी OMR शीट में कोई भी दोहरा (Multiple), खुरचा हुआ (Scratched) या अधूरा गोला नहीं पाया गया।")
                        english_notes.append("Clean OMR: No multiple, scratched, or partial bubbles detected.")

                    card_bytes = generate_watermarked_scorecard(
                        st.session_state.paper, set_code, clean_lang1, clean_lang2,
                        img_rows, total_att, total_corr, total_inc, english_notes
                    )

                    st.markdown("### 🪪 आधिकारिक Web Copy स्कोरकार्ड (Watermark सहित)")
                    st.image(card_bytes, caption=f"Web Copy - Created & Powered by {CREATOR_NAME}", use_container_width=True)

                    b64_img = base64.b64encode(card_bytes).decode()
                    btn_col1, btn_col2 = st.columns(2)
                    with btn_col1:
                        st.download_button(
                            label="📥 स्कोरकार्ड डाउनलोड करें (Download)",
                            data=card_bytes,
                            file_name=f"CTET_Scorecard_Ayaz_Asif.png",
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

                except Exception as e:
                    st.error(f"त्रुटि आई है: {e}")

# Bottom Branding Footer
st.divider()
st.markdown(
    f"""
    <div style="text-align: center; color: #4b5563; font-size: 13px; padding: 8px;">
        © 2026 <b>{CREATOR_NAME}</b> | All Rights Reserved.<br>
        यह स्कोरकार्ड <b>{CREATOR_NAME}</b> द्वारा निर्मित टूल के माध्यम से त्वरित स्व-मूल्यांकन (Web Copy) के लिए बनाया गया है।
    </div>
    """,
    unsafe_allow_html=True
)
