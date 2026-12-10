"""Simulated Draup-style data graph and RAG corpus.

Everything here is synthetic and deterministic (fixed seed), so eval
expectations computed from it are stable across runs and deployments.
"""
from __future__ import annotations

import random
import unicodedata
from datetime import date, timedelta

SEED = 20261208
_r = random.Random(SEED)


def _u(a: float, b: float) -> float:
    return a + (b - a) * _r.random()


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s or ""))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


# ---------------------------------------------------------------- locations
# name, country, office cost per seat (USD/yr), salary multiplier, pool multiplier, maturity 1-5
_LOCS = [
    ("Bengaluru", "India", 9000, .28, 1.0, 5), ("Hyderabad", "India", 7500, .25, .72, 4),
    ("Pune", "India", 6800, .24, .5, 4), ("Gurugram", "India", 8500, .27, .46, 4),
    ("Chennai", "India", 6500, .23, .45, 3), ("Warsaw", "Poland", 14000, .48, .3, 4),
    ("Kraków", "Poland", 12000, .45, .18, 3), ("Dublin", "Ireland", 22000, .8, .15, 4),
    ("Lisbon", "Portugal", 13000, .42, .12, 3), ("Austin", "USA", 26000, .95, .35, 5),
    ("Toronto", "Canada", 21000, .72, .3, 4), ("Singapore", "Singapore", 28000, .85, .2, 5),
]
LOCATIONS = [dict(location=n, country=c, office_cost_per_seat_usd=s, ecosystem_maturity=m,
                  _sal=sm, _pool=pm) for n, c, s, sm, pm, m in _LOCS]

# ---------------------------------------------------------------- roles
_ROLES = [
    ("GenAI Engineer", 195e3, 18e3, 45), ("ML Engineer", 175e3, 6e4, 22),
    ("Data Scientist", 15e4, 7e4, 8), ("Data Engineer", 15e4, 9e4, 14),
    ("Backend Engineer", 16e4, 22e4, 6), ("Product Manager", 165e3, 8e4, 9),
    ("Pricing Analyst", 115e3, 2e4, 18), ("Cloud Security Engineer", 17e4, 4e4, 20),
    ("DevOps / SRE", 155e3, 9e4, 7), ("Inside Sales Rep", 85e3, 12e4, -4),
]
ROLES = [r[0] for r in _ROLES]

SUPPLY = []
for name, sal, pool, g in _ROLES:
    for loc in LOCATIONS:
        SUPPLY.append(dict(
            role=name, location=loc["location"],
            talent_pool=round(pool * loc["_pool"] * _u(.7, 1.3) / 10) * 10,
            median_salary_usd=round(sal * loc["_sal"] * _u(.9, 1.1) / 500) * 500,
            demand_growth_pct=round(g + _u(-8, 8)),
            time_to_hire_days=round(_u(28, 72)),
            attrition_pct=round(_u(10, 24)),
            competition_index=round(_u(3, 10)),
        ))

# ---------------------------------------------------------------- skills
SKILLS = [dict(skill=s, category=c, demand_growth_pct=g, supply_gap_index=gap, postings_12m=p, adjacent_skills=a)
          for s, c, g, gap, p, a in [
    ("Agentic AI", "AI", 71, 82, 41000, ["LLM Evaluation", "RAG", "Prompt Engineering"]),
    ("LLM Evaluation", "AI", 64, 79, 12000, ["Agentic AI", "Experimentation"]),
    ("RAG", "AI", 52, 66, 38000, ["Vector Databases", "Agentic AI"]),
    ("Prompt Engineering", "AI", 18, 31, 55000, ["Agentic AI"]),
    ("Vector Databases", "Data", 44, 58, 21000, ["RAG", "Data Contracts"]),
    ("MLOps", "AI", 26, 54, 47000, ["Kubernetes", "LLM Evaluation"]),
    ("Dynamic Pricing", "Pricing", 33, 71, 9000, ["Revenue Management", "Causal Inference"]),
    ("Revenue Management", "Pricing", 15, 62, 14000, ["Dynamic Pricing", "Experimentation"]),
    ("Causal Inference", "Data", 21, 68, 11000, ["Experimentation", "Dynamic Pricing"]),
    ("Experimentation", "Data", 12, 40, 33000, ["Causal Inference"]),
    ("Data Contracts", "Data", 29, 47, 8000, ["Vector Databases"]),
    ("Kubernetes", "Cloud", 9, 28, 140000, ["MLOps", "Zero Trust Security"]),
    ("Zero Trust Security", "Security", 31, 74, 26000, ["Kubernetes", "Cloud FinOps"]),
    ("Cloud FinOps", "Cloud", 24, 61, 13000, ["Kubernetes"]),
    ("Rust", "Engineering", 19, 57, 24000, ["Go"]),
    ("Go", "Engineering", 7, 33, 61000, ["Rust", "Kubernetes"]),
]]

# ---------------------------------------------------------------- companies (fictional)
COMPANIES = [dict(company=c, sector=s, hq=hq, headcount=h, headcount_yoy_pct=y, open_roles=o,
                  ai_talent_share_pct=ai, attrition_pct=at, hubs=hubs, top_hiring_roles=tr)
             for c, s, hq, h, y, o, ai, at, hubs, tr in [
    ("Transitly", "Intercity mobility marketplace", "Bengaluru", 4200, 12, 310, 9, 14,
     {"Bengaluru": 2900, "Hyderabad": 600, "Singapore": 250, "Dublin": 150}, ["GenAI Engineer", "Pricing Analyst", "Backend Engineer"]),
    ("RouteNova", "Bus and rail operations SaaS", "Pune", 1800, 21, 190, 11, 17,
     {"Pune": 1100, "Bengaluru": 400, "Warsaw": 300}, ["ML Engineer", "Data Engineer", "Inside Sales Rep"]),
    ("FareWise Labs", "Pricing and revenue-management AI", "Austin", 950, 34, 140, 28, 15,
     {"Austin": 400, "Bengaluru": 350, "Kraków": 200}, ["Pricing Analyst", "ML Engineer", "GenAI Engineer"]),
    ("Voyagr", "Online travel agency", "Singapore", 7600, -4, 120, 6, 21,
     {"Singapore": 2100, "Gurugram": 3400, "Bengaluru": 1500, "Lisbon": 600}, ["Backend Engineer", "Data Scientist"]),
    ("TripStack Systems", "Travel distribution APIs", "Toronto", 2300, 7, 160, 8, 13,
     {"Toronto": 1100, "Hyderabad": 800, "Warsaw": 400}, ["Backend Engineer", "DevOps / SRE", "Cloud Security Engineer"]),
    ("Northwind Mobility", "Fleet telematics", "Dublin", 3100, 3, 95, 7, 18,
     {"Dublin": 900, "Chennai": 1500, "Kraków": 700}, ["Data Engineer", "DevOps / SRE"]),
    ("Kestrel Cloud", "Cloud infrastructure", "Austin", 12500, 9, 880, 12, 12,
     {"Austin": 5200, "Hyderabad": 4100, "Toronto": 1800, "Warsaw": 1400}, ["Cloud Security Engineer", "DevOps / SRE", "GenAI Engineer"]),
    ("Orbit Commerce", "Marketplace commerce platform", "Gurugram", 5400, -9, 60, 5, 24,
     {"Gurugram": 3900, "Bengaluru": 1500}, ["Inside Sales Rep", "Product Manager"]),
    ("Halcyon Travel Group", "Hotels and holidays", "Lisbon", 6800, 2, 75, 3, 19,
     {"Lisbon": 3100, "Dublin": 1200, "Chennai": 2500}, ["Data Scientist", "Product Manager"]),
    ("Meridian AI", "Applied AI consultancy", "Bengaluru", 1400, 48, 260, 64, 22,
     {"Bengaluru": 900, "Toronto": 300, "Warsaw": 200}, ["GenAI Engineer", "ML Engineer", "Data Scientist"]),
]]

SIGNALS = [dict(date=d, company=c, location=l, type=t, signal=s) for d, c, l, t, s in [
    ("2026-11-18", "Kestrel Cloud", "Hyderabad", "new hub", "Announced a 1,500-seat AI engineering campus"),
    ("2026-11-05", "Voyagr", "Gurugram", "layoff", "Cut about 600 roles in support and marketplace operations"),
    ("2026-10-29", "Meridian AI", "Warsaw", "hiring surge", "Posted 80 GenAI roles in a single week"),
    ("2026-10-14", "FareWise Labs", "Bengaluru", "hiring surge", "Doubled pricing-analytics openings quarter on quarter"),
    ("2026-10-02", "Orbit Commerce", "Gurugram", "layoff", "Restructured inside sales; 420 roles affected"),
    ("2026-09-20", "Transitly", "Bengaluru", "leadership", "Hired a Chief AI Officer from Kestrel Cloud"),
    ("2026-09-11", "RouteNova", "Warsaw", "new hub", "Opened a Warsaw R&D centre targeting 300 engineers"),
    ("2026-08-27", "Northwind Mobility", "Chennai", "hiring surge", "Data-engineering hiring up 45% on the previous quarter"),
    ("2026-08-09", "Halcyon Travel Group", "Lisbon", "acquisition", "Acquired a 120-person data-science boutique"),
    ("2026-07-22", "TripStack Systems", "Toronto", "layoff", "Trimmed 8% of engineering after a platform consolidation"),
    ("2026-07-03", "Kestrel Cloud", "Austin", "poaching", "Offering 25-30% premiums to cloud-security engineers"),
    ("2026-06-18", "Transitly", "Hyderabad", "new hub", "Opened a 600-seat Hyderabad tech centre"),
    ("2026-06-02", "Meridian AI", "Bengaluru", "poaching", "Hiring GenAI engineers away from Transitly and Voyagr"),
    ("2026-05-15", "FareWise Labs", "Kraków", "new hub", "Set up a 200-person Kraków engineering hub"),
]]

# ---------------------------------------------------------------- RAG corpus
ROLE_SKILLS = {
    "GenAI Engineer": ["Agentic AI", "RAG", "LLM Evaluation", "Prompt Engineering", "Vector Databases"],
    "ML Engineer": ["MLOps", "Kubernetes", "Experimentation", "RAG"],
    "Data Scientist": ["Causal Inference", "Experimentation", "LLM Evaluation"],
    "Data Engineer": ["Data Contracts", "Vector Databases", "Kubernetes", "Go"],
    "Backend Engineer": ["Go", "Rust", "Kubernetes"],
    "Product Manager": ["Experimentation", "LLM Evaluation", "Agentic AI"],
    "Pricing Analyst": ["Dynamic Pricing", "Causal Inference", "Revenue Management", "Experimentation"],
    "Cloud Security Engineer": ["Zero Trust Security", "Kubernetes", "Cloud FinOps"],
    "DevOps / SRE": ["Kubernetes", "Cloud FinOps", "Go"],
    "Inside Sales Rep": ["Account research", "CRM hygiene", "Outbound sequencing"],
}
MISSION = {
    "GenAI Engineer": ("build the agents behind our customer-facing assistants", "ship retrieval and tool-calling pipelines", "own offline and online evaluation of LLM answers"),
    "ML Engineer": ("take models from notebook to production", "run training and serving on Kubernetes", "set up experiment tracking and model monitoring"),
    "Data Scientist": ("turn product data into decisions", "design experiments and causal studies", "partner with product on metric definitions"),
    "Data Engineer": ("own the pipelines that feed analytics and ML", "define data contracts with upstream teams", "keep freshness and quality SLAs green"),
    "Backend Engineer": ("scale the services behind search and booking", "design APIs used by partners", "cut p95 latency on core flows"),
    "Product Manager": ("own an AI-powered product area end to end", "define success metrics and eval criteria", "work with enterprise customers on adoption"),
    "Pricing Analyst": ("set and test prices across routes and segments", "build demand and elasticity models", "run pricing experiments with clear guardrails"),
    "Cloud Security Engineer": ("harden our multi-cloud estate", "roll out zero-trust access", "lead incident response drills"),
    "DevOps / SRE": ("keep the platform reliable", "automate infrastructure as code", "drive down cloud cost per transaction"),
    "Inside Sales Rep": ("build pipeline with mid-market accounts", "qualify inbound demand", "run discovery calls and demos"),
}
SENIORITY = ["Associate", "", "Senior", "Lead"]
_jr = random.Random(SEED + 1)


def _sup(role: str, loc: str) -> dict:
    return next(s for s in SUPPLY if s["role"] == role and s["location"] == loc)


DOCS: list[dict] = []
_n = 0
for co in COMPANIES:
    for role in co["top_hiring_roles"]:
        for loc in co["hubs"]:
            for _ in range(_jr.choice([1, 1, 2])):
                _n += 1
                med = _sup(role, loc)["median_salary_usd"]
                sen = _jr.choice(SENIORITY)
                mult = {"Associate": .8, "": 1.0, "Senior": 1.25, "Lead": 1.5}[sen]
                lo, hi = round(med * mult * .85 / 500) * 500, round(med * mult * 1.15 / 500) * 500
                sk = ROLE_SKILLS[role]
                must = sk[:2] + _jr.sample(sk[2:], min(1, len(sk) - 2))
                nice = [s for s in sk if s not in must][:2]
                m = MISSION[role]
                days = _jr.choice([2, 3, 3, 4, 5])
                posted = date(2026, 5, 1) + timedelta(days=_jr.randint(0, 210))
                title = f"{(sen + ' ') if sen else ''}{role}"
                text = (f"{co['company']} ({co['sector']}) is hiring a {title} in {loc} to {m[0]}. "
                        f"You will {m[1]} and {m[2]}. Must have: {', '.join(must)}. "
                        + (f"Nice to have: {', '.join(nice)}. " if nice else "")
                        + f"Salary band: ${lo:,}-${hi:,} USD per year (reported by employer). "
                        f"Hybrid, {days} days a week in the {loc} office.")
                DOCS.append(dict(doc_id=f"JD-{_n:04d}", doc_type="job_posting", title=f"{title}, {co['company']}, {loc}",
                                 company=co["company"], role=role, location=loc, date=posted.isoformat(),
                                 salary_band_usd=[lo, hi], skills=must + nice, text=text))

BRIEFS = [
    ("BR-01", "GenAI talent: India vs Central Europe", "2026-11", ["GenAI Engineer"], ["Bengaluru", "Hyderabad", "Warsaw", "Kraków"], [
        "Indian hubs hold the deepest GenAI engineering pools at the lowest cost per engineer. Bengaluru remains the default choice for teams above twenty people, with Hyderabad a close second where large cloud employers are expanding.",
        "Retention is the weak point in Bengaluru. AI-native consultancies are recruiting GenAI engineers directly from product companies, and our interviews with hiring leaders point to counter-offers becoming routine within the first year. Teams that publish an internal AI career ladder and rotate engineers onto customer-facing agent work report noticeably lower regretted attrition.",
        "Warsaw and Kraków are smaller and more expensive, but attrition is steadier and the time-zone overlap with EU customers is better. Analysts favour a primary Indian hub with a small EU satellite for customer-facing AI work."]),
    ("BR-02", "Pricing and revenue-management talent is a thin market", "2026-10", ["Pricing Analyst"], [], [
        "Few professionals combine pricing theory, causal inference and production ML. Demand from travel and mobility firms is outpacing supply, and job postings increasingly ask for causal inference rather than descriptive analytics.",
        "Firms that grow this talent internally from data-science and analyst ranks report faster ramp-up than external hiring. A structured six-month rotation through pricing experiments is the most cited programme."]),
    ("BR-03", "What a seat really costs", "2026-09", [], [], [
        "Fully loaded seat costs vary roughly fourfold between Indian tier-1 cities and US or Singapore hubs. Salary still dominates total cost for senior AI roles, so location choice matters more for large, mid-level teams than for small senior teams.",
        "Recruiting costs are often missed in business cases. A first-year recruiting cost of around fifteen per cent of salary is a reasonable planning assumption for specialised technical roles."]),
    ("BR-04", "Attrition watch: travel tech", "2026-08", [], ["Gurugram", "Bengaluru"], [
        "Layoffs at large travel platforms have released backend and data talent into the market, while AI-native firms keep attrition elevated for GenAI and ML roles.",
        "Retention risk is highest in Gurugram and Bengaluru. Inside-sales teams in Gurugram are being restructured, which creates a short-term pool of experienced sellers."]),
    ("BR-05", "Cloud security: paying the premium", "2026-07", ["Cloud Security Engineer"], ["Austin", "Hyderabad"], [
        "Cloud-security engineers are among the hardest technical hires of 2026. Large cloud providers are paying sharp premiums in Austin, and the effect is spilling into Hyderabad where the same employers run large centres.",
        "Zero-trust experience is the scarcest skill in postings. Reskilling DevOps engineers with Kubernetes depth is the fastest internal route."]),
    ("BR-06", "Skills to build, not buy: the AI product stack", "2026-11", ["Product Manager", "Data Scientist"], [], [
        "LLM evaluation and agentic AI design are the fastest-growing skill clusters, and supply is not keeping up. Product managers who can define answer quality and run eval sets are in short supply.",
        "The strongest adjacency path runs from experimentation and causal inference into LLM evaluation. Data scientists with a testing background make the quickest transition."]),
]
for bid, title, dt, roles, locs, paras in BRIEFS:
    for i, p in enumerate(paras, 1):
        DOCS.append(dict(doc_id=f"{bid}#p{i}", doc_type="analyst_brief", title=title, company="", role=", ".join(roles),
                         location=", ".join(locs), date=dt, text=p))

METHOD = [
    ("MT-01", "Definition: talent pool", "Talent pool counts professionals whose current title and skills map to the role, located within commuting distance of the city, observed in public profiles and postings over the last 12 months. It is an estimate of addressable supply, not the number of active job seekers."),
    ("MT-02", "Salary data: reported vs modeled", "Median salary figures in the supply tables are modeled: they blend employer-reported bands from job postings with survey data and are adjusted to a common seniority mix. Salary bands quoted inside individual job postings are reported by the employer. Treat modeled medians as planning estimates with roughly plus or minus 10 per cent uncertainty."),
    ("MT-03", "Coverage and refresh", "The data graph covers 12 locations (Bengaluru, Hyderabad, Pune, Gurugram, Chennai, Warsaw, Kraków, Dublin, Lisbon, Austin, Toronto, Singapore), 10 roles, 16 skills and 10 peer companies. Cities outside this list, including Mumbai, are not tracked. Workforce diversity, individual candidates and internal HR data are out of scope. Supply tables refresh monthly; signals refresh daily."),
]
for mid, title, text in METHOD:
    DOCS.append(dict(doc_id=mid, doc_type="methodology", title=title, company="", role="", location="", date="2026-12", text=text))

CORPUS_SUMMARY = {
    "job_postings": sum(d["doc_type"] == "job_posting" for d in DOCS),
    "brief_passages": sum(d["doc_type"] == "analyst_brief" for d in DOCS),
    "methodology_notes": sum(d["doc_type"] == "methodology" for d in DOCS),
}


def public_locations() -> list[dict]:
    return [{k: v for k, v in l.items() if not k.startswith("_")} for l in LOCATIONS]
