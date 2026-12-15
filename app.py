import streamlit as st
from google import genai
from google.genai import types
from PIL import Image
from pypdf import PdfReader
import io
import json
import re
import time

st.set_page_config(page_title="CTET Score Checker", page_icon="📝", layout="centered")

st.title("📝 CTET Official OMR & Answer Key Score Checker")
st.write("अपना Set, भाषा, OMR शीट और ऑफिशियल Answer Key PDF चुनें — 100% सटीक स्कोर जानें।")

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

def parse_answers_safely(raw_text, is_int=True):
    try:
        data = json.loads(raw_text)
        return {int(k): (int(v) if is_int else str(v).strip()) for k, v in data.items()}
    except Exception:
        pairs = re.findall(r'"(\d{1,3})"\s*:\s*"?([0-9A-Za-z]+)"?', raw_text)
        return {int(k): (int(v) if is_int else str(v).strip()) for k, v in pairs}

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
            with st.spinner("Answer Key और OMR के 150 गोलों का सटीक मिलान हो रहा है..."):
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
                        official_answers = parse_answers_safely(k_resp.text, is_int=False)

                    omr_answers = {}
                    if omr_mime == "image/jpeg":
                        img = Image.open(io.BytesIO(omr_bytes)).convert("RGB")
                        w, h = img.size
                        grid_img = img.crop((int(w * 0.20), int(h * 0.34), int(w * 0.96), int(h * 0.91)))
                        gw, gh = grid_img.size

                        col_ranges = [(1, 30), (31, 60), (61, 90), (91, 120), (121, 150)]
                        single_call_contents = [
                            "You are reading 5 zoomed-in columns of a CTET OMR sheet. Each image is 1 column of 30 rows with 4 bubbles (1), (2), (3), (4). Read every row carefully and return ONE combined JSON object mapping \"1\" through \"150\" to integer (1, 2, 3, 4, or 0 if blank)."
                        ]
                        for idx, (q_start, q_end) in enumerate(col_ranges):
                            left = max(0, int(gw * (idx * 0.20 - 0.02)))
                            right = min(gw, int(gw * ((idx + 1) * 0.20 + 0.02)))
                            col_crop = grid_img.crop((left, 0, right, gh))
                            buf = io.BytesIO()
                            col_crop.save(buf, format="JPEG", quality=95)
                            single_call_contents.append(f"Image {idx+1} (Questions {q_start} to {q_end}):")
                            single_call_contents.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))

                        o_resp = call_gemini_smart(client, single_call_contents)
                        omr_answers = parse_answers_safely(o_resp.text, is_int=True)
                    else:
                        omr_prompt = """
                        Read all 150 questions (5 columns of 30 rows each: 1-30, 31-60, 61-90, 91-120, 121-150) on this CTET OMR sheet.
                        Return a JSON object mapping "1" to "150" to integer (1, 2, 3, 4, or 0 if blank).
                        """
                        o_resp = call_gemini_smart(
                            client, [types.Part.from_bytes(data=omr_bytes, mime_type=omr_mime), omr_prompt]
                        )
                        omr_answers = parse_answers_safely(o_resp.text, is_int=True)

                    if st.session_state.paper == "Paper-1 (Class 1 to 5)":
                        sections = [
                            ("बाल विकास एवं शिक्षणशास्त्र (CDP, Q. 1–30)", 1, 30),
                            ("गणित (Mathematics, Q. 31–60)", 31, 60),
                            ("पर्यावरण अध्ययन (EVS, Q. 61–90)", 61, 90),
                            (f"भाषा-I: {clean_lang1} (Q. 91–120)", 91, 120),
                            (f"भाषा-II: {clean_lang2} (Q. 121–150)", 121, 150),
                        ]
                    else:
                        sections = [
                            ("बाल विकास एवं शिक्षणशास्त्र (CDP, Q. 1–30)", 1, 30),
                            (f"{clean_subject} (Q. 31–90)", 31, 90),
                            (f"भाषा-I: {clean_lang1} (Q. 91–120)", 91, 120),
                            (f"भाषा-II: {clean_lang2} (Q. 121–150)", 121, 150),
                        ]

                    st.success(f"✅ मूल्यांकन पूरा हो गया! (Set: {set_code} | Lang-1: {clean_lang1} | Lang-2: {clean_lang2})")

                    total_att, total_corr, total_inc = 0, 0, 0
                    table_md = "| विषय (Subject) | कुल प्रश्न | हल किए (Attempted) | सही (Correct) | गलत (Incorrect) | प्राप्त अंक |\n|---|---|---|---|---|---|\n"

                    for sec_name, start_q, end_q in sections:
                        q_count = end_q - start_q + 1
                        att, corr, inc = 0, 0, 0
                        for q in range(start_q, end_q + 1):
                            u_ans = omr_answers.get(q, 0)
                            c_code = str(official_answers.get(q, "")).strip()
                            valid_set = MULTI_ANS_MAP.get(c_code, set())
                            if u_ans != 0:
                                att += 1
                                if u_ans in valid_set:
                                    corr += 1
                                else:
                                    inc += 1
                        total_att += att
                        total_corr += corr
                        total_inc += inc
                        table_md += f"| {sec_name} | {q_count} | {att} | {corr} | {inc} | **{corr}** |\n"

                    table_md += f"| **कुल योग (Total)** | **150** | **{total_att}** | **{total_corr}** | **{total_inc}** | **{total_corr} / 150** |"
                    st.markdown(table_md)
                    st.subheader(f"🏆 अंतिम स्कोर: {total_corr} / 150")

                    with st.expander("🔍 प्रश्न-वार मिलान देखें (Q1 से Q150 क्रॉस-चेक करें)"):
                        detail_rows = []
                        for q in range(1, 151):
                            u_ans = omr_answers.get(q, 0)
                            c_code = str(official_answers.get(q, "-")).strip()
                            valid_set = MULTI_ANS_MAP.get(c_code, set())
                            status = "⚪ छोड़ा" if u_ans == 0 else ("✅ सही" if u_ans in valid_set else "❌ गलत")
                            detail_rows.append(f"**Q{q}**: OMR=`{u_ans}` | Key=`{c_code}` ({status})")
                        st.markdown(" &nbsp;|&nbsp; ".join(detail_rows))

                except Exception as e:
                    st.error(f"त्रुटि आई है: {e}")
