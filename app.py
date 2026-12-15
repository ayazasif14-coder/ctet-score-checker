import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="CTET Score Checker", page_icon="📝", layout="centered")

st.title("📝 CTET Official OMR & Answer Key Score Checker")
st.write("अपनी OMR शीट, भाषा (Language-1 & 2) और ऑफिशियल Answer Key PDF चुनें और तुरंत अपना स्कोर जानें।")

API_KEY = st.secrets.get("GEMINI_API_KEY", "")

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

    if st.button("🔍 स्कोर चेक करें (Analyze & Calculate)", type="primary"):
        if not API_KEY:
            st.error("कृपया Streamlit Settings में GEMINI_API_KEY सेट करें।")
        elif lang1 == lang2:
            st.warning("⚠️ Language-1 और Language-2 एक ही भाषा नहीं हो सकतीं। कृपया दो अलग-अलग भाषाएं चुनें।")
        elif not ans_pdf or not omr_file:
            st.warning("कृपया Answer Key PDF और OMR शीट दोनों फाइलें अपलोड करें।")
        else:
            with st.spinner("OMR शीट और Answer Key का मिलान हो रहा है, कृपया प्रतीक्षा करें..."):
                try:
                    client = genai.Client(api_key=API_KEY)
                    
                    ans_bytes = ans_pdf.read()
                    omr_bytes = omr_file.read()
                    omr_mime = "application/pdf" if omr_file.name.lower().endswith(".pdf") else "image/jpeg"

                    clean_subject = paper2_subject.split(" (")[0] if paper2_subject else ""
                    clean_lang1 = lang1.split(" (")[0]
                    clean_lang2 = lang2.split(" (")[0]

                    subject_instruction = ""
                    if clean_subject:
                        subject_instruction = f"- Main Subject for Questions 31 to 90 (60 questions): {clean_subject} (Strictly match Q31 to Q90 ONLY with the '{clean_subject}' answer key for the identified Set)."

                    prompt = f"""
                    You are an expert CTET OMR evaluator for {st.session_state.paper}.
                    The student has selected:
                    {subject_instruction}
                    - Language-1 (Questions 91 to 120): {clean_lang1}
                    - Language-2 (Questions 121 to 150): {clean_lang2}

                    Follow these exact steps:
                    1. Examine the uploaded Student OMR Copy carefully. Identify the filled bubble for the Question Booklet Set Code (e.g., A, B, C, D, I, J, K, L).
                    2. Read all darkened bubbles on the OMR sheet from Question 1 to 150.
                    3. Look into the uploaded Official CTET Answer Key PDF:
                       - Locate the exact Set page for Questions 1 to 30 (Child Development & Pedagogy).
                       - Locate the exact Set page for Questions 31 to 90 ({clean_subject if clean_subject else 'Mathematics and Environmental Studies'}).
                       - Locate the exact Set page for {clean_lang1} and extract answers for Questions 91 to 120 ONLY.
                       - Locate the exact Set page for {clean_lang2} and extract answers for Questions 121 to 150 ONLY.
                    4. Compare the student's marked answers with the official answer key (1 mark for each correct answer, no negative marking).
                    5. Present the final result clearly in Hindi with:
                       - Identified Set Code{f', Subject ({clean_subject})' if clean_subject else ''}, Language-1 ({clean_lang1}), and Language-2 ({clean_lang2})
                       - Subject-wise score table (Subject Name, Total Questions, Attempted, Correct, Incorrect, Marks Obtained)
                       - Final Total Score out of 150.
                    """

                    response = client.models.generate_content(
                        model="gemini-3.8-flash",
                        contents=[
                            types.Part.from_bytes(data=ans_bytes, mime_type="application/pdf"),
                            types.Part.from_bytes(data=omr_bytes, mime_type=omr_mime),
                            prompt
                        ]
                    )
                    st.success("✅ मूल्यांकन पूरा हो गया!")
                    st.markdown(response.text)
                except Exception as e:
                    st.error(f"त्रुटि आई है: {e}")
