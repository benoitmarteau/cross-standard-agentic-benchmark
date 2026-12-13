"""Clinical-knowledge RAG (corpus B) for the cross-standard benchmark (the `clinical_docs` arm).

The 'WHAT to find' axis at the *clinical* level, distinct from:
  - `vocab` (T3)         : the exact ICD/SNOMED CODE set for a term (structured lookup)
  - `standard_docs` (T2) : HOW to express a query in each standard's interface
  - `oracle`             : the gold code set handed over (upper bound)

clinical_docs gives the agent the *clinical meaning* of the phenotype named in the question: its canonical
name, common synonyms/abbreviations, and a one-line definition of what the condition IS. It deliberately does
NOT contain code lists -- so it is not a leak; the agent still has to resolve codes (via vocab or its own
knowledge) and build the query. This isolates the question: does knowing *what the condition is* (vs the bare
phrase) help the agent retrieve it?

Because clinical knowledge is independent of the storage standard, this corpus is the SAME for all five
surfaces (raw/omop_*/fhir/fhir_sql) -- the clean mirror of standard_docs (which is per-surface). The phenotype
set is the Elixhauser comorbidity index (Quan 2005) plus the named acute conditions used in the GT; notes are
canonical clinical facts, frozen and logged, not tuned to results.

retrieve(question) -> str | None
"""
from __future__ import annotations

import re

# phenotype_key -> (match terms, clinical note). Match terms are lower-case substrings searched in the question;
# the note is injected when any matches. Notes: canonical name + synonyms/abbreviations + one-line definition.
# NO ICD/SNOMED codes (that is the vocab/oracle arm's job) -- this is clinical meaning only.
_CLIN = {
    # ---- Elixhauser comorbidities (Quan 2005) ----
    "chf": (["congestive heart failure", "heart failure", "chf"],
            "Congestive heart failure (CHF): the heart cannot pump enough blood; includes systolic/diastolic "
            "failure, left/right-sided failure, and cardiomyopathy. Synonyms: cardiac failure, heart failure."),
    "carit": (["cardiac arrhythmia", "arrhythmia", "atrial fibrillation", "atrial flutter"],
              "Cardiac arrhythmias: abnormal heart rhythm -- includes atrial fibrillation/flutter, heart block, "
              "and other conduction/rhythm disorders."),
    "valv": (["valvular", "valve disease", "heart valve"],
             "Valvular disease: disease of the heart valves (mitral/aortic/tricuspid), including rheumatic and "
             "non-rheumatic stenosis or regurgitation."),
    "pcd": (["pulmonary circulation", "pulmonary hypertension", "pulmonary embolism"],
            "Pulmonary circulation disorders: elevated pulmonary artery pressure and related vascular disease "
            "(pulmonary hypertension, pulmonary embolism, cor pulmonale)."),
    "pvd": (["peripheral vascular", "peripheral artery", "pvd"],
            "Peripheral vascular disorders: atherosclerotic disease of non-cardiac/non-cerebral arteries "
            "(claudication, aortic aneurysm, peripheral artery disease)."),
    "hypunc": (["hypertension uncomplicated", "uncomplicated hypertension", "essential hypertension"],
               "Hypertension, uncomplicated: high blood pressure without end-organ damage (essential/primary "
               "hypertension)."),
    "hypc": (["hypertension complicated", "complicated hypertension", "hypertensive heart", "hypertensive kidney"],
             "Hypertension, complicated: high blood pressure WITH end-organ involvement (hypertensive heart "
             "and/or kidney/renal disease, secondary hypertension)."),
    "ond": (["neurological", "neurodegenerative", "parkinson", "epilepsy", "multiple sclerosis"],
            "Other neurological disorders: chronic CNS disease such as Parkinson's, epilepsy/seizures, multiple "
            "sclerosis, and other degenerative/movement disorders."),
    "cpd": (["chronic pulmonary", "copd", "asthma", "chronic obstructive"],
            "Chronic pulmonary disease: chronic lower-airway disease -- COPD, chronic bronchitis, emphysema, "
            "asthma, and related occupational lung disease."),
    "diabunc": (["diabetes uncomplicated", "uncomplicated diabetes", "diabetes without"],
                "Diabetes, uncomplicated: diabetes mellitus without chronic end-organ complications."),
    "diabc": (["diabetes complicated", "complicated diabetes", "diabetic", "diabetes with"],
              "Diabetes, complicated: diabetes WITH chronic complications -- retinopathy, nephropathy, "
              "neuropathy, or peripheral circulatory complications."),
    "hypothy": (["hypothyroid", "thyroid", "myxedema"],
                "Hypothyroidism: underactive thyroid / low thyroid hormone (includes acquired and goitrous "
                "hypothyroidism, myxedema)."),
    "rf": (["renal failure", "kidney failure", "chronic kidney", "ckd", "dialysis", "esrd"],
           "Renal failure: chronic or end-stage kidney disease, including dialysis dependence (CKD/ESRD)."),
    "ld": (["liver disease", "cirrhosis", "hepatic", "hepatitis"],
           "Liver disease: chronic liver disease/cirrhosis, portal hypertension, hepatic failure, chronic "
           "viral/alcoholic hepatitis."),
    "metacanc": (["metastatic", "metastasis", "secondary malignancy", "metastatic cancer"],
                 "Metastatic cancer: solid tumor that has spread to secondary sites (metastasis)."),
    "solidtum": (["solid tumor", "solid tumour", "malignancy without metastasis", "carcinoma"],
                 "Solid tumor without metastasis: localized solid malignancy (carcinoma) without documented "
                 "distant spread."),
    "rheumd": (["rheumatoid", "collagen vascular", "lupus", "connective tissue", "rheumatic disease"],
               "Rheumatoid arthritis / collagen vascular disease: autoimmune connective-tissue disease "
               "(rheumatoid arthritis, SLE/lupus, scleroderma, vasculitis)."),
    "coag": (["coagulopathy", "bleeding disorder", "clotting disorder", "thrombocytopenia"],
             "Coagulopathy: impaired blood clotting -- includes thrombocytopenia and inherited/acquired "
             "coagulation-factor defects."),
    "obes": (["obesity", "obese", "morbid obesity"],
             "Obesity: excess body weight/adiposity (includes morbid obesity)."),
    "wloss": (["weight loss", "malnutrition", "cachexia"],
              "Weight loss: significant unintentional weight loss, malnutrition, or cachexia."),
    "fed": (["fluid and electrolyte", "electrolyte disorder", "hyponatremia", "hypokalemia", "acidosis"],
            "Fluid and electrolyte disorders: imbalances such as hypo/hypernatremia, hypo/hyperkalemia, volume "
            "depletion, and acid-base disorders."),
    "dane": (["deficiency anemia", "iron deficiency anemia", "iron-deficiency anemia"],
             "Deficiency anemia: anemia from a nutrient deficiency (iron, B12, folate); distinct from blood "
             "loss anemia."),
    "alcohol": (["alcohol abuse", "alcohol use", "alcoholism", "alcohol dependence"],
                "Alcohol abuse: harmful use/dependence on alcohol (alcohol use disorder), including withdrawal "
                "and alcohol-induced disorders. NOT the same as alcoholic liver disease."),
    "drug": (["drug abuse", "substance abuse", "drug dependence", "opioid", "substance use"],
             "Drug abuse: harmful use/dependence on non-alcohol substances (opioids, cocaine, etc.; substance "
             "use disorder), including withdrawal."),
    "psycho": (["psychoses", "psychosis", "psychotic", "schizophrenia", "delusional"],
               "Psychoses: psychotic disorders such as schizophrenia, schizoaffective, and delusional disorder."),
    "depre": (["depression", "depressive", "major depressive", "dysthymia"],
              "Depression: depressive disorders (major depressive disorder, dysthymia)."),
    # ---- named acute conditions (single-occurrence GT phenotypes) ----
    "sepsis": (["sepsis", "septicemia", "septic shock"],
               "Sepsis: life-threatening organ dysfunction from a dysregulated host response to infection "
               "(includes septicemia and septic shock)."),
    "pneumonia": (["pneumonia"],
                  "Pneumonia: infection of the lung parenchyma (bacterial, viral, or aspiration)."),
    "copd": (["copd", "chronic obstructive pulmonary"],
             "COPD: chronic obstructive pulmonary disease -- progressive airflow limitation (emphysema/chronic "
             "bronchitis)."),
    "acute_kidney_injury": (["acute kidney injury", "acute renal failure", "aki"],
                            "Acute kidney injury (AKI): abrupt loss of kidney function (acute renal failure)."),
    "acute_myocardial_infarction": (["myocardial infarction", "heart attack", "stemi", "nstemi", "ami"],
                                     "Acute myocardial infarction (AMI): heart attack -- acute myocardial "
                                     "necrosis from coronary occlusion (STEMI/NSTEMI)."),
    "heart_failure": (["heart failure"],
                      "Heart failure: the heart cannot pump enough blood to meet demand (systolic/diastolic)."),
    "atrial_fibrillation": (["atrial fibrillation", "afib", "a-fib"],
                            "Atrial fibrillation: irregular, often rapid atrial rhythm (a common arrhythmia)."),
    "ischemic_stroke": (["ischemic stroke", "ischaemic stroke", "cerebral infarction", "stroke"],
                        "Ischemic stroke: brain infarction from arterial occlusion (cerebral infarction)."),
    "urinary_tract_infection": (["urinary tract infection", "uti", "cystitis", "pyelonephritis"],
                                "Urinary tract infection (UTI): infection of the urinary system (cystitis, "
                                "pyelonephritis)."),
    "gi_hemorrhage": (["gi hemorrhage", "gi bleed", "gastrointestinal hemorrhage", "gastrointestinal bleed"],
                      "Gastrointestinal hemorrhage: bleeding in the GI tract (upper or lower)."),
    "mechanical_ventilation": (["mechanical ventilation", "ventilator", "intubation", "intubated"],
                               "Mechanical ventilation: a PROCEDURE -- assisted breathing via ventilator "
                               "(invasive intubation or non-invasive)."),
    "central_venous_catheter": (["central venous catheter", "central line", "cvc"],
                                "Central venous catheter: a PROCEDURE -- placement of a catheter into a central "
                                "vein."),
    "coronary_angiography": (["coronary angiography", "cardiac catheterization", "coronary angiogram"],
                             "Coronary angiography: a PROCEDURE -- imaging of the coronary arteries via cardiac "
                             "catheterization."),
}


def retrieve(question, max_notes=2):
    q = question.lower()
    hits = []
    for key, (terms, note) in _CLIN.items():
        if any(t in q for t in terms):
            hits.append(note)
    if not hits:
        return None
    seen, out = set(), []
    for d in hits:
        if d not in seen:
            seen.add(d); out.append(d)
        if len(out) >= max_notes:
            break
    return "Relevant clinical background:\n- " + "\n- ".join(out)
