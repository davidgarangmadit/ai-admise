"""Synthetic EMIS-like data generator for the AI-ADMISE prototype.

Real EMIS, UNEB and grant data were not available, so this module creates a realistic
stand-in with *known* ground truth. A share of schools is secretly given one of five
inflation patterns, and a few honest schools get legitimate but unusual changes
(refugee influx, expansion) so the model is tested against realistic false alarms.

Outputs (data/raw/):
  districts.csv       district, region, refugee-hosting flag, school-age population (census proxy)
  schools.csv         school master list (EMIS number, name, district, level, location)
  school_years.csv    one row per school per year (enrolment, attendance, teachers, UNEB, grants)
  learners_2025.csv   learner-level register for the latest year (LIN, name, DOB, class)
  ground_truth.csv    planted labels -- NEVER used by the model, only for evaluation
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from .config import CAPITATION_UGX, CURRENT_YEAR, FINAL_CLASS, RANDOM_SEED, RAW, YEARS

# --------------------------------------------------------------------------------------
# Reference lists (illustrative)
# --------------------------------------------------------------------------------------
DISTRICTS = [
    # name, region, urban_share, refugee_hosting
    ("Kampala", "Central", 0.95, False), ("Wakiso", "Central", 0.60, False),
    ("Mukono", "Central", 0.40, False), ("Luwero", "Central", 0.20, False),
    ("Masaka", "Central", 0.30, False), ("Jinja", "Eastern", 0.40, False),
    ("Iganga", "Eastern", 0.15, False), ("Mbale", "Eastern", 0.30, False),
    ("Tororo", "Eastern", 0.15, False), ("Soroti", "Eastern", 0.20, False),
    ("Lira", "Northern", 0.25, False), ("Gulu", "Northern", 0.30, False),
    ("Arua", "Northern", 0.20, True), ("Adjumani", "Northern", 0.10, True),
    ("Moroto", "Northern", 0.10, False), ("Kotido", "Northern", 0.05, False),
    ("Mbarara", "Western", 0.35, False), ("Isingiro", "Western", 0.10, True),
    ("Kabale", "Western", 0.20, False), ("Kasese", "Western", 0.15, False),
    ("Hoima", "Western", 0.25, False), ("Kagadi", "Western", 0.10, True),
]

PLACES = [
    "Bukoto", "Nakawa", "Kisaasi", "Namugongo", "Kireka", "Bweyogerere", "Nansana", "Kakiri",
    "Busunju", "Wobulenzi", "Kalagala", "Bombo", "Kyotera", "Nyendo", "Bugembe", "Budondo",
    "Busembatia", "Namutumba", "Nakaloke", "Bumbobi", "Nagongera", "Mulanda", "Arapai", "Gweri",
    "Adekokwok", "Ober", "Layibi", "Bardege", "Pece", "Koro", "Oli", "Pajulu", "Ofua", "Pakele",
    "Dzaipi", "Nadunget", "Katikekile", "Rengen", "Nakapelimoru", "Kakoba", "Nyamitanga",
    "Rwanyamahembe", "Nakivale", "Rugaaga", "Kabingo", "Kyanamira", "Rubaya", "Bwera", "Kisinga",
    "Kitswamba", "Bugambe", "Kigorobya", "Kyangwali", "Muhorro", "Mabaale", "Rugashari", "Kitwe",
    "Kiboga", "Lwemiyaga", "Buwama", "Mpigi", "Kayunga", "Kasawo", "Ntenjeru", "Busaana",
]
PREFIXES = ["St. Mary's", "St. Joseph's", "St. Peter's", "Uganda Martyrs", "Bishop", "Kings",
            "Mother Kevin", "St. Kizito", "St. Charles Lwanga", "Muslim", "Church of Uganda",
            "Seventh-day Adventist", "Community", "Model", "Integrated", "Mixed", "Light", "Hope"]

FIRST_M = ["John", "Joseph", "Peter", "Paul", "David", "Moses", "Isaac", "Samuel", "Daniel", "Brian",
           "Ivan", "Allan", "Emmanuel", "Ronald", "Denis", "Patrick", "Godfrey", "Robert", "Hassan",
           "Ali", "Ibrahim", "Kato", "Wasswa", "Okello", "Opio", "Ocen", "Odongo", "Mugisha", "Tumusiime",
           "Byaruhanga", "Kiiza", "Ssali", "Mukasa", "Ojok", "Lokiru", "Lomongin", "Arinaitwe", "Jonah",
           "Elijah", "Collins", "Frank", "Henry", "Simon", "Julius", "Martin", "Andrew", "Timothy",
           "Steven", "Mark", "Gerald", "Edward", "Richard", "Charles", "Shafik", "Yusuf", "Nicholas"]
FIRST_F = ["Mary", "Grace", "Esther", "Sarah", "Ruth", "Agnes", "Florence", "Juliet", "Prossy", "Sharon",
           "Brenda", "Patience", "Joan", "Doreen", "Harriet", "Rebecca", "Annet", "Christine", "Aisha",
           "Fatuma", "Mariam", "Nakato", "Babirye", "Akello", "Auma", "Apio", "Atim", "Nankya",
           "Kyomuhendo", "Ainembabazi", "Natukunda", "Achen", "Lochoro", "Nabukenya", "Namubiru",
           "Aber", "Lakot", "Anena", "Mercy", "Faith", "Hope", "Rose", "Lydia", "Winnie", "Gloria",
           "Diana", "Irene", "Josephine", "Margaret", "Betty", "Stella", "Martha", "Hadijah", "Zainab"]
SURNAMES = ["Mukasa", "Ssempala", "Kato", "Nsubuga", "Kiggundu", "Lubega", "Ssebunya", "Kawooya",
            "Namatovu", "Nakimuli", "Wandera", "Wafula", "Mutebi", "Barasa", "Ouma", "Okiror", "Ekwaru",
            "Ebong", "Odeke", "Okello", "Ochieng", "Opio", "Acen", "Ogwang", "Olweny", "Oryema", "Komakech",
            "Ojara", "Drani", "Adriko", "Bileni", "Lokwang", "Longole", "Lomuria", "Tumwine", "Mugisha",
            "Byamugisha", "Kamugisha", "Ahimbisibwe", "Asiimwe", "Turyasingura", "Bagonza", "Kiiza",
            "Kahwa", "Baluku", "Masereka", "Bwambale", "Muhindo", "Isabirye", "Waiswa", "Mulondo",
            "Nabirye", "Kasirye", "Namukose", "Kyeyune", "Sserwadda", "Mwesigwa", "Atuhaire",
            "Nuwagaba", "Kyomugisha", "Akankwasa", "Twinomujuni", "Abaasa", "Rukundo", "Habimana",
            "Niyonzima", "Ladu", "Modi", "Lemi", "Taban", "Juma", "Kizza", "Mayanja", "Musoke", "Kasozi"]

CLASS_SHARES = {
    "Primary": {"P1": .20, "P2": .17, "P3": .15, "P4": .14, "P5": .13, "P6": .11, "P7": .10},
    "Secondary": {"S1": .30, "S2": .27, "S3": .23, "S4": .20},
}
CLASS_ENTRY_AGE = {**{f"P{i}": 5 + i for i in range(1, 8)}, **{f"S{i}": 12 + i for i in range(1, 5)}}

# Share of schools per planted pattern (inflation) and per legitimate "trap" pattern.
INFLATION_TYPES = {
    "ghost_learners": 0.030,        # fabricated learners, poorly hidden
    "covered_jump": 0.020,          # sudden jump with attendance partly inflated too
    "duplicate_learners": 0.020,    # learners copied from other schools
    "exam_class_inflation": 0.015,  # P7/S4 inflated, UNEB candidates unchanged
    "gradual_inflation": 0.015,     # slow multi-year inflation (hardest case)
}
LEGIT_TYPES = {"refugee_influx": 0.35, "expansion": 0.012}  # refugee share applies within refugee districts


# --------------------------------------------------------------------------------------
def luhn_check_digit(number: str) -> int:
    total = 0
    for i, ch in enumerate(reversed(number)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (10 - total % 10) % 10


def make_lin(rng: np.random.Generator) -> str:
    """Synthetic Learner Identification Number: 'UL' + 9 digits + Luhn check digit."""
    body = "".join(str(d) for d in rng.integers(0, 10, 9))
    return f"UL{body}{luhn_check_digit(body)}"


def fake_lin(rng: np.random.Generator) -> str:
    """A fabricated LIN; the check digit is right only by chance (~10%)."""
    body = "".join(str(d) for d in rng.integers(0, 10, 9))
    return f"UL{body}{rng.integers(0, 10)}"


def lin_is_valid(lin) -> bool:
    if not isinstance(lin, str) or len(lin) != 12 or not lin.startswith("UL") or not lin[2:].isdigit():
        return False
    return luhn_check_digit(lin[2:11]) == int(lin[11])


def misspell(name: str, rng: np.random.Generator) -> str:
    """Small variations clerks make when copying a learner into another register."""
    parts = name.split()
    r = rng.random()
    if r < 0.35 and len(parts) >= 2:
        parts = parts[::-1]                       # surname/first-name swap
    elif r < 0.65:
        w = rng.integers(len(parts))
        p = parts[w]
        if len(p) > 3:
            i = rng.integers(1, len(p) - 1)
            p = p[:i] + p[i + 1:]                 # dropped letter
        parts[w] = p
    elif r < 0.85:
        w = rng.integers(len(parts))
        p = parts[w]
        swaps = {"e": "i", "i": "e", "o": "u", "u": "o", "k": "c", "c": "k"}
        for a, b in swaps.items():
            if a in p[1:]:
                p = p[0] + p[1:].replace(a, b, 1)
                break
        parts[w] = p
    return " ".join(parts)


# --------------------------------------------------------------------------------------
def generate(n_schools: int = 1000, seed: int = RANDOM_SEED, out_dir=RAW) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- schools ----------------
    dnames = [d[0] for d in DISTRICTS]
    dweights = rng.uniform(0.6, 1.6, len(DISTRICTS))
    dweights /= dweights.sum()
    rows = []
    used_names = set()
    for i in range(n_schools):
        d = DISTRICTS[rng.choice(len(DISTRICTS), p=dweights)]
        level = "Primary" if rng.random() < 0.75 else "Secondary"
        urban = rng.random() < d[2]
        while True:
            nm = f"{rng.choice(PREFIXES)} {rng.choice(PLACES)} {'Primary' if level == 'Primary' else 'Secondary'} School"
            if nm not in used_names:
                used_names.add(nm)
                break
        rows.append({
            "school_id": f"{'P' if level == 'Primary' else 'S'}{i + 1:05d}",
            "school_name": nm, "district": d[0], "region": d[1], "level": level,
            "location": "Urban" if urban else "Rural",
            "ownership": "Government" if rng.random() < 0.8 else "Government-aided",
            "refugee_hosting_district": d[3],
        })
    schools = pd.DataFrame(rows)

    # ---------------- assign planted patterns ----------------
    pattern = np.array(["normal"] * n_schools, dtype=object)
    idx = rng.permutation(n_schools)
    pos = 0
    for t, share in INFLATION_TYPES.items():
        k = int(round(share * n_schools))
        pattern[idx[pos:pos + k]] = t
        pos += k
    remaining = idx[pos:]
    for j in remaining:
        if schools.at[j, "refugee_hosting_district"] and rng.random() < LEGIT_TYPES["refugee_influx"] * 0.25:
            pattern[j] = "refugee_influx"
        elif rng.random() < LEGIT_TYPES["expansion"]:
            pattern[j] = "expansion"
    schools["_pattern"] = pattern

    # ---------------- true trajectories ----------------
    sy_rows = []
    truth_rows = []
    for j, s in schools.iterrows():
        lvl = s.level
        base = rng.lognormal(np.log(620 if lvl == "Primary" else 420), 0.45)
        if s.location == "Urban":
            base *= 1.25
        base = max(base, 90)
        growth = rng.normal(0.025, 0.035)
        ptr_target = rng.normal(48 if lvl == "Primary" else 28, 9 if lvl == "Primary" else 5)
        if s.region == "Northern":
            ptr_target += 6
        ptr_target = float(np.clip(ptr_target, 22 if lvl == "Primary" else 14, 90))
        ppc_target = float(np.clip(rng.normal(62 if lvl == "Primary" else 48, 14), 25, 130))
        att_rate = float(np.clip(rng.normal(0.86, 0.05), 0.65, 0.98))
        final_share = CLASS_SHARES[lvl][FINAL_CLASS[lvl]] * rng.uniform(0.8, 1.2)
        sit_rate = rng.uniform(0.92, 0.99)
        p = s._pattern

        true_e = []
        e = base
        for y in YEARS:
            if y > YEARS[0]:
                e *= 1 + growth + rng.normal(0, 0.025)
            if y > YEARS[0] and p == "normal" and rng.random() < 0.02:
                e *= rng.uniform(0.8, 1.25)   # legitimate shock: neighbour school closed, merger, drought
            if y == CURRENT_YEAR and p == "refugee_influx":
                e *= rng.uniform(1.35, 1.9)
            if y == CURRENT_YEAR and p == "expansion":
                e *= rng.uniform(1.25, 1.5)
            true_e.append(e)

        teachers = max(4, round(true_e[0] / ptr_target))
        classrooms = max(3, round(true_e[0] / ppc_target))
        inflation_pct = {y: 0.0 for y in YEARS}
        final_infl = {y: 0.0 for y in YEARS}
        att_cover = 0.0
        if p == "ghost_learners":
            inflation_pct[CURRENT_YEAR] = rng.uniform(0.12, 0.45)
        elif p == "covered_jump":
            inflation_pct[CURRENT_YEAR] = rng.uniform(0.2, 0.5)
            att_cover = rng.uniform(0.5, 0.9)  # share of ghosts also "counted" in attendance returns
        elif p == "duplicate_learners":
            inflation_pct[CURRENT_YEAR] = rng.uniform(0.08, 0.25)
        elif p == "exam_class_inflation":
            final_infl[CURRENT_YEAR] = rng.uniform(0.3, 0.8)
            final_infl[YEARS[-2]] = rng.uniform(0.0, 0.3)
        elif p == "gradual_inflation":
            step = rng.uniform(0.03, 0.06)
            for k, y in enumerate(YEARS[1:], start=1):
                inflation_pct[y] = step * k
            att_cover = rng.uniform(0.2, 0.5)

        for k, y in enumerate(YEARS):
            te = true_e[k]
            # teachers/classrooms respond slowly to *real* change only
            if k > 0:
                teachers = max(4, round(teachers + (te / ptr_target - teachers) * rng.uniform(0.15, 0.45)
                                    + rng.normal(0, 1.0)))
                if p == "expansion" and y == CURRENT_YEAR:
                    teachers = round(te / ptr_target * rng.uniform(0.9, 1.05))
                    classrooms = round(te / ppc_target * rng.uniform(0.9, 1.05))
                elif rng.random() < 0.12:
                    classrooms += int(rng.integers(1, 3))
            true_final = te * final_share
            ghosts_final = true_final * final_infl[y]
            ghosts = te * inflation_pct[y] + ghosts_final
            reported = int(round(te + ghosts + rng.normal(0, 3)))
            rep_final = int(round(true_final + ghosts_final + ghosts * final_share * (inflation_pct[y] > 0)
                                  + rng.normal(0, 1.5)))
            true_att = te * float(np.clip(att_rate + rng.normal(0, 0.035), 0.5, 0.99))
            attendance = int(round(true_att + ghosts * att_rate * att_cover))
            candidates = int(round(true_final * sit_rate + rng.normal(0, 1.5)))
            girls_share = float(np.clip(rng.normal(0.505 if lvl == "Primary" else 0.48, 0.03), 0.35, 0.65))
            girls = int(round(reported * girls_share))
            sy_rows.append({
                "school_id": s.school_id, "year": y,
                "enrolment_reported": reported, "boys": reported - girls, "girls": girls,
                "final_class_enrolment": max(rep_final, 0),
                "avg_daily_attendance": attendance,
                "teachers_on_payroll": int(teachers),
                "classrooms": int(classrooms),
                "uneb_candidates": max(candidates, 0),
                "capitation_grant_ugx": reported * CAPITATION_UGX[lvl],
                "_true_enrolment": int(round(te)),
            })
        truth_rows.append({
            "school_id": s.school_id, "pattern": p,
            "is_inflated": int(p in INFLATION_TYPES),
            "inflation_pct_current": round(inflation_pct[CURRENT_YEAR], 3),
        })

    sy = pd.DataFrame(sy_rows)
    truth = pd.DataFrame(truth_rows)

    # Light data-quality noise found in any real EMIS extract (typos in a handful of rows).
    noise_idx = rng.choice(len(sy), size=int(0.01 * len(sy)), replace=False)
    sy.loc[noise_idx, "avg_daily_attendance"] = (sy.loc[noise_idx, "avg_daily_attendance"] *
                                                 rng.uniform(0.6, 1.2, len(noise_idx))).round().astype(int)

    # ---------------- learner register for the current year ----------------
    cur = sy[sy.year == CURRENT_YEAR].set_index("school_id")
    ref_date = dt.date(CURRENT_YEAR, 2, 1)
    learners = []
    lid = 0

    def person(sex):
        first = rng.choice(FIRST_M if sex == "M" else FIRST_F)
        name = f"{rng.choice(SURNAMES)} {first}"
        if rng.random() < 0.45:
            name += f" {rng.choice(FIRST_M if sex == 'M' else FIRST_F)}"
        return name

    def dob_for(cls, off_age=False):
        age = CLASS_ENTRY_AGE[cls] + rng.choice([0, 0, 0, 1, 1, 2, 3], p=None)
        if off_age:
            age = int(rng.choice([2, 3, 4, 25, 31, 40]))  # impossible ages for the class
        days = int(age * 365.25 + rng.integers(0, 365))
        return ref_date - dt.timedelta(days=days)

    school_of = schools.set_index("school_id")
    for sid, row in cur.iterrows():
        lvl = school_of.at[sid, "level"]
        p = school_of.at[sid, "_pattern"]
        classes = list(CLASS_SHARES[lvl])
        shares = np.array([CLASS_SHARES[lvl][c] for c in classes])
        n_true = row._true_enrolment
        n_final_rep = row.final_class_enrolment
        n_rep = row.enrolment_reported
        # genuine learners by class
        counts = rng.multinomial(n_true, shares / shares.sum())
        for c, n in zip(classes, counts):
            for _ in range(n):
                sex = "F" if rng.random() < 0.5 else "M"
                has_lin = rng.random() < (0.85 if c in ("P1", "S1") else 0.95)
                lin = make_lin(rng) if has_lin else None
                if lin and rng.random() < 0.01:   # real-world transcription slip in the LIN
                    lin = lin[:-1] + str((int(lin[-1]) + 1) % 10)
                learners.append({"learner_row": lid, "school_id": sid, "class": c, "sex": sex,
                                 "full_name": person(sex), "dob": dob_for(c, off_age=rng.random() < 0.01),
                                 "lin": lin, "_kind": "genuine"})
                lid += 1
        n_extra = max(n_rep - n_true, 0)
        if n_extra == 0:
            continue
        if p == "duplicate_learners":
            continue  # filled in a second pass (needs other schools' registers)
        # ghost records
        quality = {"ghost_learners": 0.4, "covered_jump": 0.6, "exam_class_inflation": 0.45,
                   "gradual_inflation": 0.55}.get(p, 0.9)
        final = FINAL_CLASS[lvl]
        for _ in range(n_extra):
            if p == "exam_class_inflation":
                c = final
            else:
                c = classes[rng.choice(len(classes), p=shares / shares.sum())]
            sex = "F" if rng.random() < 0.5 else "M"
            good = rng.random() < quality
            if good:
                lin = make_lin(rng) if rng.random() < 0.85 else None
            else:
                lin = None if rng.random() < 0.6 else fake_lin(rng)
            learners.append({"learner_row": lid, "school_id": sid, "class": c, "sex": sex,
                             "full_name": person(sex), "dob": dob_for(c, off_age=(not good and rng.random() < 0.35)),
                             "lin": lin, "_kind": "ghost"})
            lid += 1

    learners_df = pd.DataFrame(learners)
    # second pass: duplicate-learner schools copy real learners from other schools in the district
    dup_schools = schools[schools._pattern == "duplicate_learners"]
    genuine = learners_df[learners_df._kind == "genuine"]
    genuine = genuine.merge(schools[["school_id", "district"]], on="school_id")
    extra = []
    for _, s in dup_schools.iterrows():
        n_extra = max(cur.at[s.school_id, "enrolment_reported"] - cur.at[s.school_id, "_true_enrolment"], 0)
        pool = genuine[(genuine.district == s.district) & (genuine.school_id != s.school_id)]
        pool = pool[pool["class"].str[0] == s.level[0]]
        if len(pool) < n_extra:
            pool = genuine[(genuine.school_id != s.school_id) & (genuine["class"].str[0] == s.level[0])]
        src = pool.sample(n=n_extra, random_state=int(rng.integers(1e9)))
        for _, r in src.iterrows():
            lin = r.lin if rng.random() < 0.4 else None
            extra.append({"learner_row": lid, "school_id": s.school_id, "class": r["class"], "sex": r.sex,
                          "full_name": misspell(r.full_name, rng) if rng.random() < 0.7 else r.full_name,
                          "dob": r.dob, "lin": lin, "_kind": "duplicate"})
            lid += 1
    learners_df = pd.concat([learners_df, pd.DataFrame(extra)], ignore_index=True)
    learners_df["dob"] = pd.to_datetime(learners_df["dob"]).dt.date
    learners_df = learners_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    learners_df["learner_row"] = np.arange(len(learners_df))

    # ---------------- districts with census proxy ----------------
    d_true = (sy[sy.year == CURRENT_YEAR].merge(schools[["school_id", "district"]])
              .groupby("district")._true_enrolment.sum())
    districts = pd.DataFrame(DISTRICTS, columns=["district", "region", "urban_share", "refugee_hosting"])
    # ASSUMPTION: government schools serve ~60-80% of the school-age population in this sample frame
    districts["school_age_population"] = [
        int(d_true.get(d, 0) / rng.uniform(0.6, 0.8)) for d in districts.district]

    # ---------------- write ----------------
    keep_sy = [c for c in sy.columns if not c.startswith("_")]
    schools.drop(columns=["_pattern"]).to_csv(out_dir / "schools.csv", index=False)
    sy[keep_sy].to_csv(out_dir / "school_years.csv", index=False)
    learners_df.drop(columns=["_kind"]).to_csv(out_dir / "learners_2025.csv", index=False)
    districts.to_csv(out_dir / "districts.csv", index=False)
    truth.to_csv(out_dir / "ground_truth.csv", index=False)
    # learner-level truth (for evaluating the duplicate matcher only)
    learners_df[["learner_row", "_kind"]].rename(columns={"_kind": "record_kind"}).to_csv(
        out_dir / "learner_truth.csv", index=False)
    return {"schools": schools, "school_years": sy, "learners": learners_df, "truth": truth,
            "districts": districts}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--schools", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    a = ap.parse_args()
    out = generate(a.schools, a.seed)
    print(out["truth"].pattern.value_counts())
    print("learner records:", len(out["learners"]))
