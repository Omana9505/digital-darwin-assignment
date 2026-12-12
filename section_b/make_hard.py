"""Hand-written 'hard' test posts (different wording from the generator templates).
Purpose: measure generalisation and find real mistakes. Run: python make_hard.py -> data/hard_test.jsonl"""
from common import write_jsonl

def row(i, text, cat, mode, company, loc, exp, sal):
    return {"id": f"hard-{i:02d}", "input": text.strip(),
            "output": {"role_category": cat, "work_mode": mode, "company": company, "location": loc,
                       "min_experience_years": exp, "salary_lpa_max": sal}}

ROWS = [
row(1, """Cartwheel Logistics is hiring a Sr. SDE (Backend) for its Mysuru office. This is a WFO role, no remote option. You should have 5+ yrs of experience in Java, Spring Boot and Kafka and be comfortable owning services end to end. CTC: up to 32LPA for the right profile. Our hiring process has 3 rounds and we close offers within 2 weeks. Team size is 18 engineers. Notice period of 30 days or less preferred. Send your CV to the careers page.""",
    "software_engineering", "onsite", "Cartwheel Logistics", "Mysuru", 5, 32),
row(2, """URGENT HIRING! Graphic Designer needed at PixelNest Studio, Thiruvananthapuram. This is a work from office role. Freshers with a good portfolio can apply (0-1 yr). Tools: Photoshop, Illustrator, Canva. Salary: 3 to 4.5 LPA. Timings 10am-7pm, Saturday half day. 2 openings. WhatsApp your portfolio to the HR number on our page.""",
    "design", "onsite", "PixelNest Studio", "Thiruvananthapuram", 0, 4.5),
row(3, """Remote-first fintech Paisabridge is looking for a Data Analyst. You can work from anywhere in India. Must know SQL, Python and Metabase. 2-4 years of experience. Compensation: ₹10-14 LPA based on experience. We also offer a ₹30,000 annual learning budget and 12 sick days. You will build weekly dashboards for the credit team and help define KPIs. Apply with your resume and a short note on a dashboard you built.""",
    "data_ai", "remote", "Paisabridge", None, 2, 14),
row(4, """Hiring: Product Manager (B2C) at Nimbus Rides, Gurugram. Hybrid – 3 days WFO (Tue, Wed, Thu), 2 days WFH. You have 6-9 years of experience shipping consumer products, strong with SQL and experimentation. Salary: ₹40–55 LPA + ESOPs. You will own the rider app roadmap and work with a team of 4 engineers and 2 designers. Share your CV at the link below. Interviews start next week.""",
    "product", "hybrid", "Nimbus Rides", "Gurugram", 6, 55),
row(5, """We are looking for an SEO Executive for a growing D2C skincare brand based in Ahmedabad. Office job, 6 days a week. Minimum 1 year of experience in on-page SEO, keyword research and link building. Salary will be as per your last drawn and experience. Candidates from nearby areas preferred. Immediate joiners get priority. Call the HR between 11am and 5pm.""",
    "marketing", "onsite", None, "Ahmedabad", 1, None),
row(6, """Hamari company Swadesh Foods ko ek Accountant chahiye, Indore location. Tally aur GST ka acha knowledge hona chahiye. 3 se 5 saal ka experience zaroori hai. Salary 4 se 6 LPA tak, experience ke hisaab se. Office mein aana hoga, 6 din kaam. Interested log apna resume WhatsApp karein. Fresher mat apply karein.""",
    "finance_hr", "onsite", "Swadesh Foods", "Indore", 3, 6),
row(7, """Campus-to-corporate drive at Quantel AI, Bengaluru: Machine Learning Engineer (Fresher). 2025 and 2026 graduates with strong Python and PyTorch basics can apply. Hybrid mode, 2 days in office. Package: 12 LPA fixed. You will work on NLP models for customer support automation. Three technical rounds followed by HR. Last date to apply is 20 December.""",
    "data_ai", "hybrid", "Quantel AI", "Bengaluru", 0, 12),
row(8, """Operations Executive at Zipmart Warehousing, Vijayawada. Minimum 18 months of experience in inventory or dispatch. Must be okay with rotational shifts. This is an onsite job at our fulfilment centre. Salary 2.4 to 3 LPA plus PF and ESI. Free lunch and transport provided. Interested candidates can walk in Monday to Friday between 10 and 4.""",
    "operations", "onsite", "Zipmart Warehousing", "Vijayawada", 1.5, 3),
row(9, """BDM – SaaS Sales | CloudKart Technologies | Remote (India) | 3-6 yrs. Own the full sales cycle for mid-market clients with a target of 1.5 Cr ARR per year. Fixed pay 15-20 LPA plus uncapped incentives. Strong communication skills and CRM experience needed. 4 rounds of interviews including a mock pitch.""",
    "sales", "remote", "CloudKart Technologies", None, 3, 20),
row(10, """Content Writer wanted at The Daily Chai, Jaipur. 2 years experience in blogs and social media copy. Salary ₹3.5 LPA. Must have a portfolio of published work. Please send three writing samples along with your CV.""",
    "marketing", None, "The Daily Chai", "Jaipur", 2, 3.5),
row(11, """Our client, a leading healthtech company in Hyderabad, requires a QA Automation Engineer with 4 to 7 years of experience in Selenium and Cypress. Package: 14 to 20 lakhs per annum. Hybrid working with 3 days in the office. Candidates serving notice period (up to 45 days) will be given preference. Please share your updated profile.""",
    "software_engineering", "hybrid", None, "Hyderabad", 4, 20),
row(12, """Talent Acquisition Specialist, Orbital Labs, Pune (onsite). 2-3 yrs experience in tech hiring, sourcing from LinkedIn and job portals. 5.5 LPA to 7 LPA. You will manage 15+ open positions at a time and coordinate with hiring managers. Experience in a startup is a plus. Only candidates currently in Pune will be considered. Joining within 30 days.""",
    "finance_hr", "onsite", "Orbital Labs", "Pune", 2, 7),
row(13, """We're Lumen Design, a small studio hiring a remote UI/UX Designer. 3+ years, Figma expert, experience with design systems. Salary up to 18 LPA. Work from home, our team is spread across India. Portfolio is mandatory. We value clean work and clear communication.""",
    "design", "remote", "Lumen Design", None, 3, 18),
row(14, """Customer Support Team Lead at HelpHive, Noida. 5+ years experience managing a team of 20+ agents in a BPO or e-commerce environment. Work from office, rotational shifts incl. night shift. Salary: ₹7 – ₹9 LPA. Good command of English and Hindi. Knowledge of Freshdesk is a plus.""",
    "operations", "onsite", "HelpHive", "Noida", 5, 9),
row(15, """Payroll Executive – Mangaluru. Company: Coastline Marine Services. Experience: 2-5 years in payroll processing, PF, ESI, TDS. Salary range 3.6-5 LPA. Mode: Onsite. Reporting to the HR Manager. Send your resume to the email in the comments.""",
    "finance_hr", "onsite", "Coastline Marine Services", "Mangaluru", 2, 5),
row(16, """Android Developer (Kotlin) needed ASAP at Bytecraft. 100% remote. Min 3 yrs, Jetpack Compose, MVVM, CI/CD. Offering 16-22 LPA. Candidates should be based in India. We ship weekly and need someone who loves owning features. Our app has 5 million downloads and a 4.6 rating. Interview: 1 coding round, 1 system design, 1 culture chat.""",
    "software_engineering", "remote", "Bytecraft", None, 3, 22),
row(17, """Fintech startup LendEasy mein DevOps Engineer ki zarurat hai. Location Chandigarh, hybrid model (hafte mein 2 din office). 4-6 saal ka experience, AWS, Terraform aur Kubernetes ka knowledge. Package 18 LPA tak. Notice period 30 din se kam ho to better. Apna CV bhejein.""",
    "software_engineering", "hybrid", "LendEasy", "Chandigarh", 4, 18),
row(18, """Account Executive (Enterprise) – Vertex Cloud – Bengaluru – Hybrid. 4-8 yrs of enterprise sales experience. Compensation: 25-35 LPA (fixed). Territory: South India. You will manage a portfolio of 12 key accounts and report to the regional head.""",
    "sales", "hybrid", "Vertex Cloud", "Bengaluru", 4, 35),
row(19, """Brand Manager wanted at Masala Mile Foods, Nagpur. Onsite. 7+ years in FMCG brand management, with experience handling an agency and a budget over 5 crore. Salary 18–24 LPA. MBA from a reputed institute preferred.""",
    "marketing", "onsite", "Masala Mile Foods", "Nagpur", 7, 24),
row(20, """Data Engineer at Streamline Analytics (Remote). Spark, Airflow, SQL, AWS Glue. Salary: 20 LPA. We work in IST hours. No fixed experience requirement, we care about what you have built. Share a link to your GitHub with your application.""",
    "data_ai", "remote", "Streamline Analytics", None, None, 20),
row(21, """Supply Chain Analyst | Hubli | Rail Link Cargo | 1-3 years | Excel, SQL, demand forecasting | CTC: 4.2 lakhs p.a. | Work from office. You will track vendor performance and prepare weekly reports for the plant head.""",
    "operations", "onsite", "Rail Link Cargo", "Hubli", 1, 4.2),
row(22, """Associate Product Manager at Kiraana Connect, Lucknow. 0-2 years of experience, fresher with good analytical skills can apply. This role is hybrid. Salary: ₹8 LPA - ₹10 LPA. You will support the PM in writing PRDs and analysing funnel data.""",
    "product", "hybrid", "Kiraana Connect", "Lucknow", 0, 10),
row(23, """Social Media Manager needed at Spark & Co Creatives, Kochi. 3 years experience in handling brand pages. Salary 5-6.5 LPA. Hybrid: 2 days a week at the Kochi office, rest from home. Must be good at reels and short-form video.""",
    "marketing", "hybrid", "Spark & Co Creatives", "Kochi", 3, 6.5),
row(24, """Financial Analyst at Meridian Capital, Mumbai. CA/CFA preferred, 3-5 years in equity research or corporate finance. Salary: 15-22 LPA depending on profile. In-office role. Heavy Excel modelling and report writing.""",
    "finance_hr", "onsite", "Meridian Capital", "Mumbai", 3, 22),
row(25, """Walk-in drive for freshers! Java Developer trainee at Infoveda Systems, Coimbatore. 2025/2026 batch. Training for 3 months and then project work. Package 3.5 LPA. Onsite. Date: 14 Dec, 10 AM. Carry your resume and a photo ID.""",
    "software_engineering", "onsite", "Infoveda Systems", "Coimbatore", 0, 3.5),
row(26, """Warehouse Supervisor needed at Greenleaf Agro, Raipur. 5 yrs experience in warehouse operations. Onsite. Accommodation provided. Salary negotiable. Call us for more details.""",
    "operations", "onsite", "Greenleaf Agro", "Raipur", 5, None),
row(27, """AI Engineer (LLMs) at Verbo AI. Remote. 1-3 yrs of experience building RAG apps with Python. 14-20 LPA. Ability to evaluate prompts systematically and work with product teams. Small team, high ownership.""",
    "data_ai", "remote", "Verbo AI", None, 1, 20),
row(28, """Performance Marketing Manager at Glowbar Beauty, Delhi. Own paid acquisition on Meta and Google with a monthly spend of ₹50 lakh. 5-8 years' experience. Salary: 20 to 28 LPA. Hybrid, 3 days WFO.""",
    "marketing", "hybrid", "Glowbar Beauty", "Delhi", 5, 28),
row(29, """HR Business Partner – Ranchi – Jharkhand Steel Works. 8+ years experience in manufacturing HR and labour laws. 12-16 LPA. Onsite at the plant. Must handle a workforce of 1200 employees.""",
    "finance_hr", "onsite", "Jharkhand Steel Works", "Ranchi", 8, 16),
row(30, """Sales Executive chahiye Bright Solar mein. Field sales, ghar ghar jaakar solar panel ke baare mein batana hai. 1 saal ka experience. Salary 2.5 LPA + commission. Gujarat ke andar kaam.""",
    "sales", None, "Bright Solar", None, 1, 2.5),
]

if __name__ == "__main__":
    for r in ROWS:
        o, t = r["output"], r["input"]
        assert not o["company"] or o["company"] in t, r["id"]
        assert not o["location"] or o["location"] in t, r["id"]
    write_jsonl("data/hard_test.jsonl", ROWS)
    print(f"wrote data/hard_test.jsonl ({len(ROWS)} rows)")
