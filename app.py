def build_official_answer_key(pdf_bytes, set_code, paper_type, subject_name, lang1_code, lang1_name, lang2_code, lang2_name):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    official_key = {}
    fallback_main = {}
    is_p1 = "Paper-1" in paper_type
    target_set = set_code.strip().upper()

    for page in reader.pages:
        raw_text = page.extract_text() or ""
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        header = " ".join(lines[:10]).upper()

        # 1. Check Paper-1 vs Paper-2 safely (works for 'PAPER-I-MAIN', 'PAPER-I-20-URDU', 'PAPER-II-20-URDU')
        is_page_p2 = bool(re.search(r'PAPER[\s\-]*(?:II|2)(?![A-Z0-9])', header))
        is_page_p1 = bool(re.search(r'PAPER[\s\-]*(?:I|1)(?![IV0-9])', header)) and not is_page_p2

        if is_p1 and is_page_p2:
            continue
        if (not is_p1) and is_page_p1:
            continue

        # 2. Match Set Code flexibly ('Set :- S', 'Set:- S', 'Set : S', 'Set S', 'SET-S')
        set_pattern = rf'SET[\s:\-]+{re.escape(target_set)}(?![A-Z0-9])'
        if "SET" in header and not re.search(set_pattern, header):
            continue

        # Extract all QNO -> ANS pairs from the page
        pairs = re.findall(r'\|\s*(\d{1,3})\s+([1-4A-FZ9])\s*(?=\|)', raw_text)
        if not pairs:
            pairs = re.findall(r'\b(\d{1,3})\s+([1-4A-FZ9])\b', raw_text)
        if not pairs:
            continue

        q_nums = [int(p[0]) for p in pairs]
        min_q = min(q_nums)

        # 3. Match Language-1 (91-120) and Language-2 (121-150) by code ('20', '02') or name ('URDU', 'HINDI')
        l1_match = bool(re.search(rf'(?:^|[\-\s:]){re.escape(lang1_code)}(?:$|[\-\s:])|{re.escape(lang1_name.upper())}', header))
        l2_match = bool(re.search(rf'(?:^|[\-\s:]){re.escape(lang2_code)}(?:$|[\-\s:])|{re.escape(lang2_name.upper())}', header))

        is_lang1_page = l1_match and (min_q >= 60)
        is_lang2_page = l2_match and (min_q >= 60)

        # 4. Match Main / Subject (1-90)
        is_main_page = False
        if not is_lang1_page and not is_lang2_page and min_q <= 35:
            if is_p1:
                is_main_page = True
            else:
                if "Mathematics" in subject_name and any(k in header for k in ["MATH", "SCIENCE", "MAIN"]):
                    is_main_page = True
                elif "Social" in subject_name and any(k in header for k in ["SOCIAL", "SST", "MAIN"]):
                    is_main_page = True
                else:
                    for q_str, val in pairs:
                        q = int(q_str)
                        if 1 <= q <= 90:
                            fallback_main[q] = val

        for q_str, val in pairs:
            q = int(q_str)
            if is_main_page and 1 <= q <= 90:
                official_key[q] = val
            if is_lang1_page and 91 <= q <= 120:
                official_key[q] = val
            if is_lang2_page and 121 <= q <= 150:
                official_key[q] = val

    if not is_p1:
        for q, val in fallback_main.items():
            if q not in official_key:
                official_key[q] = val

    return official_key
