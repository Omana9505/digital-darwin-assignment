"""Generate the synthetic job-post dataset (labels first, text second).

Why labels first: we randomly pick the facts (role, mode, company, city, experience, salary),
then write a post that states exactly those facts. The label is therefore correct by
construction, and a fact we leave out of the text is labelled null.

Run:  python make_data.py            -> data/train.jsonl, data/val.jsonl, data/test.jsonl
"""
import argparse
import csv
import os
import random

from common import ROLE_CATEGORIES, WORK_MODES, write_jsonl

PREFIX = ["Zenith", "Kaveri", "Nimbus", "Aarav", "Orbit", "Pixel", "Vega", "Sarthi", "Lotus", "Quantum",
          "Bharat", "Indus", "Ganga", "Nova", "Trident", "Vayu", "Mitra", "Cobalt", "Tarang", "Ekta",
          "Arjun", "Prism", "Sahara", "Amber", "Falcon", "Dhruv", "Meghna", "Rudra", "Kiran", "Swift"]
SUFFIX = ["Labs", "Technologies", "Systems", "Solutions", "Analytics", "Digital", "Softworks", "Networks",
          "Ventures", "Logistics", "Finserv", "Health", "Commerce", "Cloud", "Mobility", "Retail"]
SECTORS = ["fintech", "edtech", "healthtech", "e-commerce", "logistics", "SaaS", "D2C", "gaming", "travel-tech"]
CITIES = ["Bengaluru", "Bangalore", "Hyderabad", "Pune", "Mumbai", "Delhi", "Gurugram", "Gurgaon", "Noida",
          "Chennai", "Kolkata", "Ahmedabad", "Vadodara", "Jaipur", "Kochi", "Indore", "Chandigarh", "Surat",
          "Coimbatore", "Nagpur", "Lucknow", "Bhubaneswar"]

ROLES = {
    "software_engineering": ["Backend Developer", "Full Stack Engineer", "Android Developer", "DevOps Engineer",
                             "QA Automation Engineer", "Frontend Developer", "Java Developer", "iOS Developer"],
    "data_ai": ["Data Analyst", "Machine Learning Engineer", "Data Scientist", "Data Engineer",
                "AI Engineer", "NLP Engineer", "BI Analyst"],
    "product": ["Product Manager", "Associate Product Manager", "Product Analyst", "Technical Product Manager"],
    "design": ["UI/UX Designer", "Graphic Designer", "Product Designer", "Visual Designer", "Motion Designer"],
    "sales": ["Sales Executive", "Business Development Manager", "Inside Sales Representative",
              "Account Executive", "Key Account Manager"],
    "marketing": ["Digital Marketing Executive", "SEO Specialist", "Content Marketer", "Brand Manager",
                  "Performance Marketing Manager", "Social Media Manager"],
    "operations": ["Operations Manager", "Supply Chain Analyst", "Logistics Coordinator",
                   "Customer Support Lead", "Process Associate", "Warehouse Supervisor"],
    "finance_hr": ["Accountant", "Financial Analyst", "HR Recruiter", "Payroll Executive",
                   "HR Business Partner", "Credit Analyst", "Talent Acquisition Specialist"],
}
SKILLS = {
    "software_engineering": ["Python", "Java", "Node.js", "React", "Docker", "AWS", "REST APIs", "SQL", "Kotlin", "Git"],
    "data_ai": ["Python", "SQL", "Pandas", "TensorFlow", "PyTorch", "Power BI", "Spark", "statistics", "Tableau"],
    "product": ["roadmapping", "user research", "SQL", "A/B testing", "Jira", "stakeholder management"],
    "design": ["Figma", "Adobe XD", "Photoshop", "prototyping", "design systems", "Illustrator"],
    "sales": ["CRM tools", "cold calling", "negotiation", "lead generation", "B2B sales", "presentation skills"],
    "marketing": ["Google Ads", "SEO", "Meta Ads", "copywriting", "Google Analytics", "email marketing"],
    "operations": ["Excel", "vendor management", "ERP", "inventory planning", "SOP creation", "MIS reporting"],
    "finance_hr": ["Tally", "GST", "Excel", "payroll software", "recruitment", "financial modelling", "compliance"],
}
DUTIES = {
    "software_engineering": ["build and maintain scalable services", "write clean, tested code",
                             "review pull requests", "deploy features with the team"],
    "data_ai": ["build dashboards and reports", "train and evaluate models", "clean and analyse large datasets",
                "share insights with business teams"],
    "product": ["own the product roadmap", "write clear specs", "work with engineering and design",
                "track product metrics"],
    "design": ["create wireframes and mockups", "run usability tests", "maintain the design system",
               "work closely with developers"],
    "sales": ["bring in new clients", "manage the sales pipeline", "hit monthly targets",
              "follow up with leads"],
    "marketing": ["plan and run campaigns", "grow organic traffic", "track campaign ROI", "create engaging content"],
    "operations": ["keep daily operations running smoothly", "improve delivery timelines",
                   "coordinate with vendors", "prepare weekly reports"],
    "finance_hr": ["close monthly books", "handle statutory filings", "manage the hiring process",
                   "prepare financial reports"],
}

MODE_EN = {
    "onsite": ["This is a work-from-office role.", "Onsite position, 5 days in office.",
               "Candidates must work from the office."],
    "hybrid": ["We follow a hybrid work model.", "Hybrid setup: 3 days in office, 2 days from home.",
               "This is a hybrid role."],
    "remote": ["This is a fully remote role.", "100% remote position, work from anywhere in India.",
               "Work from home is allowed for this role."],
}
MODE_HI = {
    "onsite": ["Office se kaam karna hoga, work from office role hai.", "Yeh onsite position hai.",
               "Roz office aana padega."],
    "hybrid": ["Hybrid model hai, hafte mein 2-3 din office aana hoga.", "Yeh ek hybrid role hai.",
               "Hybrid setup: kuch din ghar se, kuch din office se."],
    "remote": ["Fully remote role hai, ghar se kaam kar sakte hain.", "Yeh 100% remote position hai.",
               "Work from home allowed hai."],
}
CLOSERS_EN = ["Interested candidates can apply with an updated CV.", "Send your resume to apply.",
              "Apply now and our team will get back to you."]
CLOSERS_HI = ["Interested ho to apna CV bhejein.", "Immediate joiners ko preference milegi.",
              "Apply karein, hamari team aapse contact karegi."]


def fmt(x):
    """Number as it appears in text: 12 or 12.5"""
    return str(int(x)) if float(x).is_integer() else str(x)


def pick_company(rng):
    return f"{rng.choice(PREFIX)} {rng.choice(SUFFIX)}"


def pick_experience(rng):
    r = rng.random()
    if r < 0.12:
        return None
    return rng.choices([0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10],
                       [14, 3, 12, 3, 14, 2, 14, 10, 9, 5, 4, 3, 3])[0]


def pick_salary(rng, exp, cat):
    if rng.random() < 0.15:
        return None
    base = 3 + (exp or 1) * 2.2 + (3 if cat in ("software_engineering", "data_ai", "product") else 0)
    hi = max(2.0, min(60.0, base + rng.uniform(-2, 6)))
    return round(hi * 2) / 2 if rng.random() < 0.6 else float(round(hi))


def exp_sentence(rng, exp, hindi, skill):
    if exp == 0:
        return rng.choice(["Freshers can apply.", "Freshers are welcome.", "0-1 years of experience is fine."]
                          if not hindi else ["Freshers bhi apply kar sakte hain.", "Fresher welcome hain."])
    if exp == 0.5:
        e = "6 months"
    elif exp == 1.5:
        e = "1.5 years"
    else:
        e = f"{fmt(exp)} years" if exp != 1 else "1 year"
    hi_bound = fmt(exp + rng.randint(1, 3))
    if hindi:
        return rng.choice([f"Kam se kam {e} ka experience chahiye.",
                           f"{fmt(exp)} se {hi_bound} saal ka experience hona chahiye.",
                           f"{skill} mein {e} ka experience zaroori hai."]) if exp not in (0.5, 1.5) else \
            f"Kam se kam {e} ka experience chahiye."
    options = [f"Minimum {e} of experience required.", f"At least {e} of experience in {skill}.",
               f"Requires {e} of hands-on experience."]
    if exp not in (0.5, 1.5, 1):
        options += [f"{fmt(exp)}+ years of experience needed.", f"{fmt(exp)}-{hi_bound} years of experience."]
    return rng.choice(options)


def salary_sentence(rng, hi, hindi):
    lo = max(1.0, hi - rng.choice([2, 3, 4, 5]))
    lo_s, hi_s = fmt(lo), fmt(hi)
    en = [f"Salary: ₹{lo_s}-{hi_s} LPA.", f"CTC up to {hi_s} LPA.", f"We offer {hi_s} LPA for the right candidate.",
          f"Package: {lo_s} to {hi_s} lakh per annum.", f"Budget: Rs. {lo_s}-{hi_s} LPA depending on experience."]
    hi_t = [f"Salary {lo_s}-{hi_s} LPA tak milegi.", f"CTC {hi_s} LPA tak hai.",
            f"Package {lo_s} se {hi_s} lakh per annum (LPA) tak."]
    return rng.choice(hi_t if hindi else en)


def build_post(rng):
    cat = rng.choice(ROLE_CATEGORIES)
    title = rng.choice(ROLES[cat])
    exp = pick_experience(rng)
    if exp is not None and exp >= 5 and rng.random() < 0.4 and not title.startswith(("Senior", "Lead")):
        title = "Senior " + title
    mode = None if rng.random() < 0.12 else rng.choice(WORK_MODES)
    company = None if rng.random() < 0.08 else pick_company(rng)
    if mode == "remote":
        city = None if rng.random() < 0.5 else rng.choice(CITIES)
    else:
        city = None if rng.random() < 0.08 else rng.choice(CITIES)
    salary = pick_salary(rng, exp, cat)

    hindi = rng.random() < 0.4
    bullets = rng.random() < 0.2
    skill = rng.choice(SKILLS[cat])
    sector = rng.choice(SECTORS)

    # --- intro
    if bullets:
        intro = (f"Company: {company}\n" if company else "") + f"Role: {title}"
    elif company:
        intro = rng.choice([f"{company} mein {title} ki vacancy hai.", f"{company} ko ek {title} chahiye."]
                           if hindi else [f"{company} is hiring a {title}.", f"We at {company} are looking for a {title}."])
    else:
        intro = rng.choice([f"Ek growing {sector} startup ko {title} chahiye."]
                           if hindi else [f"A growing {sector} startup is hiring a {title}.", f"Hiring: {title}."])

    # --- required blocks (these carry the label facts)
    blocks = []
    loc_text = None
    if city:
        loc_text = (f"Location: {city}." if (bullets or rng.random() < 0.4)
                    else rng.choice([f"Job location {city} hai." if hindi else f"The office is in {city}."]))
        if mode == "remote":
            loc_text = (f"Team {city} mein based hai." if hindi else f"Our team is based in {city}.")
    elif mode in ("onsite", "hybrid"):
        loc_text = "Office location will be shared after shortlisting."
    if loc_text:
        blocks.append(loc_text)
    if mode:
        blocks.append(rng.choice((MODE_HI if hindi else MODE_EN)[mode]))
    if exp is not None:
        blocks.append(exp_sentence(rng, exp, hindi, skill))
    if salary is not None:
        blocks.append(salary_sentence(rng, salary, hindi))
    elif rng.random() < 0.6:
        blocks.append(rng.choice(["Salary discuss kiya jayega.", "Salary best in industry."] if hindi
                                 else ["Competitive salary as per industry standards.",
                                       "Salary will be discussed during the interview."]))

    # --- optional filler to reach 80-200 words
    pool = [f"Skills: {', '.join(rng.sample(SKILLS[cat], 3))}.",
            "You will {} and {}.".format(*rng.sample(DUTIES[cat], 2)),
            "Key kaam: {}, {}.".format(*rng.sample(DUTIES[cat], 2)) if hindi else
            f"Responsibilities include {rng.choice(DUTIES[cat])}.",
            f"Good to have: {', '.join(rng.sample(SKILLS[cat], 2))}.",
            "Why join us: fast growth, a friendly team and ownership of your work.",
            "About us: we build products used by lakhs of customers across India.",
            "Hindi aur English dono mein communication zaroori hai." if hindi else
            "Good communication skills in English and Hindi are a plus.",
            f"Referral bonus of ₹{rng.choice([5, 10, 20])},000 for every successful hire.",
            "Weekends off and 24 paid leaves per year.",
            f"Notice period: up to {rng.choice([15, 30, 45, 60])} days.",
            f"The interview has {rng.randint(2, 4)} rounds.",
            f"Team size: {rng.randint(5, 40)} people.",
            f"The company was founded in {rng.randint(2010, 2022)}.",
            f"We have {rng.randint(1, 9)} open positions.",
            "Perks: health insurance, learning budget and flexible timings.",
            "Working days: 5 days a week." if mode is None or mode == "onsite" else "Flexible timings, 5 days a week."]
    rng.shuffle(pool)
    target = rng.randint(85, 180)
    middle = blocks[:]
    closer = rng.choice(CLOSERS_HI if hindi else CLOSERS_EN)

    def words(parts):
        return len(" ".join(parts).split())

    for extra in pool:
        if words([intro] + middle + [closer]) >= target:
            break
        middle.append(extra)
    rng.shuffle(middle)
    sep = "\n" if bullets else " "
    text = sep.join([intro] + middle + [closer])

    output = {"role_category": cat, "work_mode": mode, "company": company, "location": city,
              "min_experience_years": (int(exp) if exp is not None and float(exp).is_integer() else exp),
              "salary_lpa_max": (int(salary) if salary is not None and float(salary).is_integer() else salary)}
    return {"input": text, "output": output}


def check(row):
    """Automatic sanity checks on a generated row. Returns an error string or None."""
    t, o = row["input"], row["output"]
    n = len(t.split())
    if not 80 <= n <= 200:
        return f"word count {n}"
    if o["role_category"] not in ROLE_CATEGORIES or (o["work_mode"] not in WORK_MODES + [None]):
        return "bad enum"
    if o["company"] and o["company"] not in t:
        return "company not in text"
    if o["location"] and o["location"] not in t:
        return "location not in text"
    if o["salary_lpa_max"] is not None and fmt(o["salary_lpa_max"]) not in t:
        return "salary not in text"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    total = a.n_train + a.n_val + a.n_test

    rows, seen = [], set()
    while len(rows) < total:
        r = build_post(rng)
        if r["input"] in seen or check(r):
            continue
        seen.add(r["input"])
        rows.append(r)

    splits = {"train": rows[:a.n_train], "val": rows[a.n_train:a.n_train + a.n_val],
              "test": rows[a.n_train + a.n_val:]}
    os.makedirs(a.out, exist_ok=True)
    review = []
    for name, rs in splits.items():
        for i, r in enumerate(rs, 1):
            r["id"] = f"{name}-{i:04d}"
        write_jsonl(f"{a.out}/{name}.jsonl", [{"id": r["id"], "input": r["input"], "output": r["output"]} for r in rs])
        print(f"{name}: {len(rs)} rows")
    # 100 random rows for the manual check required by the assignment
    import json
    sample = rng.sample([r for rs in splits.values() for r in rs], 100)
    with open(f"{a.out}/review_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "input", "output", "label_correct (yes/no)", "notes"])
        for r in sample:
            w.writerow([r["id"], r["input"], json.dumps(r["output"], ensure_ascii=False), "", ""])
    print(f"wrote {a.out}/review_sample.csv (100 rows to check by hand)")


if __name__ == "__main__":
    main()
