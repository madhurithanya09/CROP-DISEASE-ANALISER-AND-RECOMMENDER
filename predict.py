

import os
import json
import argparse
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from torchvision.models import EfficientNet_B2_Weights

# ================================================================
#  PATHS
# ================================================================
BASE_DIR  = r"C:\Python_project\procodenew"
MODEL_DIR = os.path.join(BASE_DIR, "model_output")

# ================================================================
#  DISEASE DATABASE  --  all 38 PlantVillage classes
#  Keys = EXACT folder names from Kaggle dataset
# ================================================================
DB = {

    # ── APPLE ─────────────────────────────────────────────
    "Apple___Apple_scab": {
        "crop"       : "Apple",
        "disease"    : "Apple Scab",
        "cause"      : "Venturia inaequalis (fungus)",
        "severity"   : "Moderate – High",
        "symptoms"   : "Olive-green to black velvety spots on leaves and fruit. Leaves may curl and drop early.",
        "medication" : [
            "Myclobutanil 20% WP at 0.5 g/L — spray from bud break every 10 days.",
            "Captan 50% WP at 2.5 g/L water.",
            "Trifloxystrobin 25% WG at 0.5 g/L.",
            "Rake and destroy all fallen infected leaves.",
        ],
        "fertiliser" : [
            "Balanced NPK 12-12-17. Avoid excess nitrogen.",
            "Calcium spray (Ca-NO3 0.5%) monthly during fruit development.",
            "Zinc sulphate 0.3% foliar spray after petal fall.",
        ],
        "prevention" : "Plant resistant varieties (Liberty, Redfree). Prune for airflow.",
    },
    "Apple___Black_rot": {
        "crop"       : "Apple",
        "disease"    : "Black Rot",
        "cause"      : "Botryosphaeria obtusa (fungus)",
        "severity"   : "High",
        "symptoms"   : "Purple spots on leaves expanding to brown; dark sunken lesions on fruit; mummified fruit.",
        "medication" : [
            "Captan 50% WP at 2.5 g/L every 10–14 days.",
            "Thiophanate-methyl 70% WP at 1 g/L.",
            "Remove and destroy all mummified fruit immediately.",
        ],
        "fertiliser" : [
            "Balanced NPK. Calcium nitrate (0.5%) foliar spray.",
            "Boron (0.2%) foliar spray at bloom.",
        ],
        "prevention" : "Prune dead wood. Remove all mummies. Maintain tree vigor with proper nutrition.",
    },
    "Apple___Cedar_apple_rust": {
        "crop"       : "Apple",
        "disease"    : "Cedar Apple Rust",
        "cause"      : "Gymnosporangium juniperi-virginianae (fungus)",
        "severity"   : "Moderate",
        "symptoms"   : "Bright orange-yellow spots on upper leaf surface; tube-like structures on undersides.",
        "medication" : [
            "Myclobutanil 20% WP — spray from pink bud through 3rd cover.",
            "Propiconazole 25% EC at 1 mL/L.",
            "Triadimefon 25% WP at 1 g/L.",
        ],
        "fertiliser" : [
            "Balanced NPK. Potassium (K2O 60 kg/ha) to improve resistance.",
        ],
        "prevention" : "Remove nearby juniper and cedar trees. Plant rust-resistant apple varieties.",
    },
    "Apple___healthy": {
        "crop"       : "Apple",
        "disease"    : "Healthy",
        "cause"      : "None",
        "severity"   : "None",
        "symptoms"   : "No disease symptoms detected. Plant appears healthy.",
        "medication" : ["No treatment required."],
        "fertiliser" : [
            "NPK 12-12-17 in early spring.",
            "Micronutrient spray (Zn, Mn, B) at petal fall.",
            "Compost mulch around tree base.",
        ],
        "prevention" : "Annual pruning, regular scouting, balanced drip irrigation.",
    },

    # ── BLUEBERRY ─────────────────────────────────────────
    "Blueberry___healthy": {
        "crop"       : "Blueberry",
        "disease"    : "Healthy",
        "cause"      : "None",
        "severity"   : "None",
        "symptoms"   : "No disease symptoms detected. Plant appears healthy.",
        "medication" : ["No treatment required."],
        "fertiliser" : [
            "Acidic fertiliser (Ammonium sulphate) — blueberries need soil pH 4.5–5.5.",
            "NPK 10-10-10 in early spring.",
        ],
        "prevention" : "Maintain soil acidity. Net against birds. Scout for mummy berry disease.",
    },

    # ── CHERRY ────────────────────────────────────────────
    "Cherry_(including_sour)___Powdery_mildew": {
        "crop"       : "Cherry",
        "disease"    : "Powdery Mildew",
        "cause"      : "Podosphaera clandestina (fungus)",
        "severity"   : "Moderate",
        "symptoms"   : "White powdery coating on young leaves, shoots, and fruit. Leaf curling and distortion.",
        "medication" : [
            "Sulphur 80% WG at 3 g/L — do NOT spray when temperature > 32 degree C.",
            "Myclobutanil 20% WP at 0.5 g/L every 14 days.",
            "Potassium bicarbonate 5 g/L as organic option.",
        ],
        "fertiliser" : [
            "Reduce nitrogen. Apply potassium sulphate (50 kg/ha).",
            "Silicon foliar spray improves plant resistance.",
        ],
        "prevention" : "Prune for airflow. Avoid overhead irrigation. Plant resistant varieties.",
    },
    "Cherry_(including_sour)___healthy": {
        "crop"       : "Cherry",
        "disease"    : "Healthy",
        "cause"      : "None",
        "severity"   : "None",
        "symptoms"   : "No disease symptoms detected.",
        "medication" : ["No treatment required."],
        "fertiliser" : ["Balanced NPK 15-15-15 in spring."],
        "prevention" : "Prune annually. Protect from brown rot during harvest period.",
    },

    # ── CORN / MAIZE ──────────────────────────────────────
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "crop"       : "Corn (Maize)",
        "disease"    : "Gray Leaf Spot (Cercospora)",
        "cause"      : "Cercospora zeae-maydis (fungus)",
        "severity"   : "Moderate – High",
        "symptoms"   : "Long rectangular tan/grey lesions parallel to leaf veins. Severe blighting in humid conditions.",
        "medication" : [
            "Azoxystrobin 23% SC at 1 mL/L — spray at silking stage.",
            "Pyraclostrobin 20% EC at 1 mL/L.",
            "Propiconazole 25% EC at 1 mL/L.",
        ],
        "fertiliser" : [
            "Balanced NPK — adequate potassium (MOP 60 kg/ha) reduces severity.",
            "Split nitrogen application. Do not apply excess N after silking.",
        ],
        "prevention" : "Plant resistant hybrids. Crop rotation. Bury crop residue by tillage.",
    },
    "Corn_(maize)___Common_rust_": {
        "crop"       : "Corn (Maize)",
        "disease"    : "Common Rust",
        "cause"      : "Puccinia sorghi (fungus)",
        "severity"   : "Moderate",
        "symptoms"   : "Brick-red oval pustules on both leaf surfaces. Turns black late in season.",
        "medication" : [
            "Propiconazole 25% EC at 1 mL/L — spray at first rust appearance.",
            "Trifloxystrobin 25% WG at 0.5 g/L.",
            "Tebuconazole 25% EC at 1 mL/L.",
        ],
        "fertiliser" : [
            "Potassium sulphate (60 kg K2O/ha) to strengthen cell walls.",
            "Balanced NPK at sowing.",
        ],
        "prevention" : "Plant resistant hybrids. Early sowing. Scout from V6 stage.",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "crop"       : "Corn (Maize)",
        "disease"    : "Northern Leaf Blight",
        "cause"      : "Exserohilum turcicum (fungus)",
        "severity"   : "Moderate – High",
        "symptoms"   : "Long cigar-shaped grey-green then tan lesions on leaves. Can cause 50% yield loss.",
        "medication" : [
            "Mancozeb 75% WP at 2 g/L — spray at tasseling stage.",
            "Azoxystrobin 23% SC at 1 mL/L.",
            "Propiconazole 25% EC at 1 mL/L.",
        ],
        "fertiliser" : [
            "Adequate phosphorus (P2O5 60 kg/ha) at sowing.",
            "Balanced nitrogen — avoid luxury N application.",
        ],
        "prevention" : "Resistant hybrids. Crop rotation with soybean or wheat. Bury residue.",
    },
    "Corn_(maize)___healthy": {
        "crop"       : "Corn (Maize)",
        "disease"    : "Healthy",
        "cause"      : "None",
        "severity"   : "None",
        "symptoms"   : "No disease symptoms detected.",
        "medication" : ["No treatment required."],
        "fertiliser" : [
            "Split nitrogen: 30% at sowing, 70% at V6 stage.",
            "Phosphorus (60 kg/ha) and Potassium (40 kg/ha) as basal dose.",
            "Zinc sulphate (25 kg/ha) in zinc-deficient soils.",
        ],
        "prevention" : "Scout weekly from seedling to harvest stage.",
    },

    # ── GRAPE ─────────────────────────────────────────────
    "Grape___Black_rot": {
        "crop"       : "Grape",
        "disease"    : "Black Rot",
        "cause"      : "Guignardia bidwellii (fungus)",
        "severity"   : "High",
        "symptoms"   : "Circular tan spots with dark borders on leaves. Black shrivelled mummified berries.",
        "medication" : [
            "Myclobutanil 20% WP — apply from bud break to veraison every 10–14 days.",
            "Mancozeb 75% WP at 2.5 g/L.",
            "Captan 50% WP at 2.5 g/L.",
        ],
        "fertiliser" : [
            "Balanced NPK. Avoid excess nitrogen.",
            "Potassium sulphate (50 kg/ha) to harden berries.",
        ],
        "prevention" : "Remove all mummified berries and canes after harvest. Prune for airflow.",
    },
    "Grape___Esca_(Black_Measles)": {
        "crop"       : "Grape",
        "disease"    : "Esca (Black Measles)",
        "cause"      : "Complex fungal — Phaeomoniella chlamydospora + Phaeoacremonium spp.",
        "severity"   : "High — chronic vine disease",
        "symptoms"   : "Tiger-stripe yellowing between leaf veins. Dark spots on berries. Internal wood discolouration.",
        "medication" : [
            "No fully curative fungicide available.",
            "Remove and burn severely infected vines.",
            "Apply wound sealant (Thiophanate-methyl paste) on all pruning cuts.",
        ],
        "fertiliser" : [
            "Balanced nutrition to reduce plant stress.",
            "Foliar potassium and magnesium to maintain leaf health.",
        ],
        "prevention" : "Prune only in dry weather. Disinfect tools with bleach. Use certified rootstocks.",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "crop"       : "Grape",
        "disease"    : "Leaf Blight (Isariopsis Leaf Spot)",
        "cause"      : "Pseudocercospora vitis (fungus)",
        "severity"   : "Moderate",
        "symptoms"   : "Irregular dark brown spots on upper leaf surface. Defoliation in severe cases.",
        "medication" : [
            "Mancozeb 75% WP at 2.5 g/L.",
            "Copper oxychloride 50% WP at 3 g/L.",
            "Carbendazim 50% WP at 1 g/L.",
        ],
        "fertiliser" : [
            "Balanced NPK with adequate potassium.",
            "Avoid excess nitrogen which promotes soft susceptible growth.",
        ],
        "prevention" : "Train vines properly for airflow. Remove infected leaves promptly.",
    },
    "Grape___healthy": {
        "crop"       : "Grape",
        "disease"    : "Healthy",
        "cause"      : "None",
        "severity"   : "None",
        "symptoms"   : "No disease symptoms detected.",
        "medication" : ["No treatment required."],
        "fertiliser" : [
            "NPK 10-10-10 in spring. Switch to K-heavy (5-5-20) post-veraison.",
            "Magnesium sulphate foliar spray if interveinal yellowing appears.",
        ],
        "prevention" : "Monitor for downy and powdery mildew. Annual pruning required.",
    },

    # ── ORANGE ────────────────────────────────────────────
    "Orange___Haunglongbing_(Citrus_greening)": {
        "crop"       : "Orange (Citrus)",
        "disease"    : "Huanglongbing — Citrus Greening",
        "cause"      : "Candidatus Liberibacter asiaticus (bacteria) — spread by Asian Citrus Psyllid",
        "severity"   : "CRITICAL — No cure. Tree eventually dies.",
        "symptoms"   : "Asymmetric yellow mottling (blotchy mottle). Stunted bitter fruit. Twig dieback.",
        "medication" : [
            "No curative treatment available for this disease.",
            "Control psyllid vector: Imidacloprid 17.8% SL — soil drench or foliar spray.",
            "Remove and destroy all infected trees immediately to prevent spread.",
        ],
        "fertiliser" : [
            "Foliar spray of Zinc, Manganese, Magnesium to prolong tree life.",
            "Potassium nitrate (2%) foliar spray to improve fruit quality in mild cases.",
        ],
        "prevention" : "Use certified disease-free nursery plants. Install psyllid monitoring traps. Quarantine new plant material.",
    },

    # ── PEACH ─────────────────────────────────────────────
    "Peach___Bacterial_spot": {
        "crop"       : "Peach",
        "disease"    : "Bacterial Spot",
        "cause"      : "Xanthomonas arboricola pv. pruni (bacteria)",
        "severity"   : "Moderate – High",
        "symptoms"   : "Small water-soaked spots on leaves turning purple/brown. Fruit cracking. Cankers on twigs.",
        "medication" : [
            "Copper hydroxide 77% WP at 2 g/L — spray every 7–10 days.",
            "Oxytetracycline antibiotic spray (check local regulations before use).",
            "Switch to drip irrigation — avoid overhead watering completely.",
        ],
        "fertiliser" : [
            "Reduce nitrogen. Apply calcium nitrate (0.5%) as foliar spray.",
            "Balanced potassium for cell wall strength.",
        ],
        "prevention" : "Plant resistant varieties. Use copper sprays preventively in spring.",
    },
    "Peach___healthy": {
        "crop"       : "Peach",
        "disease"    : "Healthy",
        "cause"      : "None",
        "severity"   : "None",
        "symptoms"   : "No disease symptoms detected.",
        "medication" : ["No treatment required."],
        "fertiliser" : [
            "Balanced NPK 10-10-10 in early spring.",
            "Zinc and iron foliar spray after leaf emergence.",
        ],
        "prevention" : "Annual dormant pruning. Apply copper spray at leaf drop.",
    },

    # ── PEPPER ────────────────────────────────────────────
    "Pepper,_bell___Bacterial_spot": {
        "crop"       : "Bell Pepper",
        "disease"    : "Bacterial Spot",
        "cause"      : "Xanthomonas campestris pv. vesicatoria (bacteria)",
        "severity"   : "Moderate – High",
        "symptoms"   : "Small water-soaked spots on leaves with yellow halos. Raised scabby spots on fruit.",
        "medication" : [
            "Copper hydroxide 77% WP at 2 g/L every 7 days.",
            "Mancozeb 75% WP tank-mixed with copper for better control.",
            "Remove and dispose of infected plant material.",
        ],
        "fertiliser" : [
            "Calcium nitrate (0.5%) foliar spray weekly.",
            "Reduce nitrogen fertiliser. Increase potassium application.",
        ],
        "prevention" : "Use disease-free transplants. Use drip irrigation. Rotate crops every 3 years.",
    },
    "Pepper,_bell___healthy": {
        "crop"       : "Bell Pepper",
        "disease"    : "Healthy",
        "cause"      : "None",
        "severity"   : "None",
        "symptoms"   : "No disease symptoms detected.",
        "medication" : ["No treatment required."],
        "fertiliser" : [
            "NPK 120:60:60 kg/ha for the season.",
            "Calcium and Boron foliar spray at flowering stage.",
        ],
        "prevention" : "Stake plants. Monitor for aphids and thrips regularly.",
    },

    # ── POTATO ────────────────────────────────────────────
    "Potato___Early_blight": {
        "crop"       : "Potato",
        "disease"    : "Early Blight",
        "cause"      : "Alternaria solani (fungus)",
        "severity"   : "Moderate",
        "symptoms"   : "Dark brown concentric ring target lesions on older leaves. Yellowing and premature defoliation.",
        "medication" : [
            "Chlorothalonil 75% WP at 2 g/L every 7–10 days.",
            "Mancozeb 75% WP at 2.5 g/L.",
            "Azoxystrobin 23% SC at 1 mL/L.",
        ],
        "fertiliser" : [
            "Balanced NPK 120:60:80 kg/ha.",
            "Potassium sulphate (80 kg/ha) at tuber initiation stage.",
            "Avoid excess nitrogen after flowering.",
        ],
        "prevention" : "Use certified seed tubers. Hilling. Crop rotation every 3 years.",
    },
    "Potato___Late_blight": {
        "crop"       : "Potato",
        "disease"    : "Late Blight",
        "cause"      : "Phytophthora infestans (oomycete)",
        "severity"   : "CRITICAL — Act immediately. Entire crop can be destroyed.",
        "symptoms"   : "Water-soaked oily lesions on leaves. White sporulation on undersides. Brown tuber rot.",
        "medication" : [
            "Metalaxyl 8% + Mancozeb 64% WP at 2.5 g/L — SPRAY IMMEDIATELY.",
            "Cymoxanil 8% + Mancozeb 64% WP at 3 g/L every 5–7 days.",
            "Fluopicolide + Propamocarb (Infinito) at 1.5 mL/L.",
            "Destroy infected haulms before harvest.",
        ],
        "fertiliser" : [
            "Calcium foliar spray (Ca-NO3 1%) twice per week.",
            "Potassium sulphate (80 kg/ha). Do NOT over-apply nitrogen.",
        ],
        "prevention" : "Plant resistant varieties (Sarpo Mira). Ensure drainage. Destroy volunteer plants.",
    },
    "Potato___healthy": {
        "crop"       : "Potato",
        "disease"    : "Healthy",
        "cause"      : "None",
        "severity"   : "None",
        "symptoms"   : "No disease symptoms detected.",
        "medication" : ["No treatment required."],
        "fertiliser" : [
            "NPK 120:60:100 kg/ha.",
            "Zinc sulphate 25 kg/ha at planting.",
            "Micronutrient foliar spray at 30 and 60 days after planting.",
        ],
        "prevention" : "Scout weekly. Use certified seed tubers. Practice hilling.",
    },

    # ── RASPBERRY ─────────────────────────────────────────
    "Raspberry___healthy": {
        "crop"       : "Raspberry",
        "disease"    : "Healthy",
        "cause"      : "None",
        "severity"   : "None",
        "symptoms"   : "No disease symptoms detected.",
        "medication" : ["No treatment required."],
        "fertiliser" : [
            "Balanced NPK 10-10-10 in early spring.",
            "Sulphur application to maintain soil pH 5.5–6.5.",
        ],
        "prevention" : "Remove old canes after harvest. Scout for cane blight and spur blight.",
    },

    # ── SOYBEAN ───────────────────────────────────────────
    "Soybean___healthy": {
        "crop"       : "Soybean",
        "disease"    : "Healthy",
        "cause"      : "None",
        "severity"   : "None",
        "symptoms"   : "No disease symptoms detected.",
        "medication" : ["No treatment required."],
        "fertiliser" : [
            "Inoculate seeds with Rhizobium bacteria — soybeans fix their own nitrogen.",
            "Phosphorus (60 kg/ha) and Potassium (40 kg/ha) at sowing.",
        ],
        "prevention" : "Crop rotation. Scout for soybean rust after the R1 growth stage.",
    },

    # ── SQUASH ────────────────────────────────────────────
    "Squash___Powdery_mildew": {
        "crop"       : "Squash / Cucurbits",
        "disease"    : "Powdery Mildew",
        "cause"      : "Podosphaera xanthii and Erysiphe cichoracearum (fungi)",
        "severity"   : "Moderate",
        "symptoms"   : "White powdery coating on leaf surfaces and stems. Leaves turn yellow and die.",
        "medication" : [
            "Sulphur 80% WG at 3 g/L — spray every 7–10 days.",
            "Myclobutanil 20% WP at 0.5 g/L.",
            "Neem oil (2%) as organic option.",
        ],
        "fertiliser" : [
            "Reduce nitrogen. Apply potassium sulphate (50 kg/ha).",
            "Silicon foliar spray (potassium silicate 0.2%) to strengthen cell walls.",
        ],
        "prevention" : "Plant resistant varieties. Adequate plant spacing. Avoid wetting leaves.",
    },

    # ── STRAWBERRY ────────────────────────────────────────
    "Strawberry___Leaf_scorch": {
        "crop"       : "Strawberry",
        "disease"    : "Leaf Scorch",
        "cause"      : "Diplocarpon earlianum (fungus)",
        "severity"   : "Moderate",
        "symptoms"   : "Irregular purple spots on leaves. Spots merge giving a scorched appearance. Leaves die.",
        "medication" : [
            "Captan 50% WP at 2 g/L every 7–10 days.",
            "Myclobutanil 20% WP at 0.5 g/L.",
            "Remove and destroy all infected leaves.",
        ],
        "fertiliser" : [
            "Balanced NPK. Adequate calcium and boron at fruiting stage.",
        ],
        "prevention" : "Remove old plant debris. Use drip irrigation. Plant in well-drained soil.",
    },
    "Strawberry___healthy": {
        "crop"       : "Strawberry",
        "disease"    : "Healthy",
        "cause"      : "None",
        "severity"   : "None",
        "symptoms"   : "No disease symptoms detected.",
        "medication" : ["No treatment required."],
        "fertiliser" : [
            "NPK 10-10-10 at planting.",
            "Potassium nitrate (1%) foliar spray during fruiting.",
        ],
        "prevention" : "Renovate beds after harvest. Scout for grey mould regularly.",
    },

    # ── TOMATO (10 classes) ───────────────────────────────
    "Tomato___Bacterial_spot": {
        "crop"       : "Tomato",
        "disease"    : "Bacterial Spot",
        "cause"      : "Xanthomonas vesicatoria (bacteria)",
        "severity"   : "Moderate – High",
        "symptoms"   : "Small water-soaked spots on leaves and fruit with yellow halos. Spots turn brown.",
        "medication" : [
            "Copper hydroxide 77% WP at 2 g/L every 7 days.",
            "Mancozeb 75% WP tank-mixed with copper.",
            "Remove and destroy heavily infected plants.",
        ],
        "fertiliser" : [
            "Reduce nitrogen. Calcium nitrate (1%) foliar spray.",
            "Potassium (K2O 60 kg/ha) to strengthen cell walls.",
        ],
        "prevention" : "Use drip irrigation. Disease-free certified seeds. 3-year crop rotation.",
    },
    "Tomato___Early_blight": {
        "crop"       : "Tomato",
        "disease"    : "Early Blight",
        "cause"      : "Alternaria solani (fungus)",
        "severity"   : "Moderate",
        "symptoms"   : "Dark brown target-ring spots on older leaves. Yellow halo around lesions. Defoliation.",
        "medication" : [
            "Chlorothalonil 75% WP at 2 g/L every 7–10 days.",
            "Azoxystrobin 23% SC at 1 mL/L.",
            "Mancozeb and Metalaxyl combination spray.",
        ],
        "fertiliser" : [
            "Balanced NPK 19:19:19 at transplanting.",
            "Potassium sulphate (50 kg/ha) during fruiting.",
        ],
        "prevention" : "Mulching. Remove lower infected leaves. Proper plant spacing.",
    },
    "Tomato___Late_blight": {
        "crop"       : "Tomato",
        "disease"    : "Late Blight",
        "cause"      : "Phytophthora infestans (oomycete)",
        "severity"   : "CRITICAL — Can destroy entire crop rapidly",
        "symptoms"   : "Greasy water-soaked lesions on leaves. White mould on undersides in humid weather. Brown fruit.",
        "medication" : [
            "Metalaxyl 8% + Mancozeb 64% WP at 2.5 g/L — SPRAY IMMEDIATELY.",
            "Cymoxanil 8% + Mancozeb 64% WP at 3 g/L every 5 days.",
            "Fosetyl-Al 80% WP as curative spray.",
        ],
        "fertiliser" : [
            "Calcium and Boron foliar spray weekly.",
            "Reduce nitrogen. Increase phosphorus (P2O5 40 kg/ha).",
        ],
        "prevention" : "Destroy volunteer plants. Avoid waterlogged soil. Use resistant varieties.",
    },
    "Tomato___Leaf_Mold": {
        "crop"       : "Tomato",
        "disease"    : "Leaf Mold",
        "cause"      : "Passalora fulva (fungus)",
        "severity"   : "Moderate — worse in greenhouses",
        "symptoms"   : "Pale green-yellow spots on upper leaf surface. Olive-brown mould on underside. Defoliation.",
        "medication" : [
            "Chlorothalonil 75% WP at 2 g/L.",
            "Copper oxychloride 50% WP at 3 g/L.",
            "Prune lower leaves to improve air circulation.",
        ],
        "fertiliser" : [
            "Balanced NPK. Avoid excess nitrogen.",
            "Calcium nitrate (0.5%) foliar spray.",
        ],
        "prevention" : "Reduce greenhouse humidity below 85%. Increase ventilation. Space plants well.",
    },
    "Tomato___Septoria_leaf_spot": {
        "crop"       : "Tomato",
        "disease"    : "Septoria Leaf Spot",
        "cause"      : "Septoria lycopersici (fungus)",
        "severity"   : "Moderate",
        "symptoms"   : "Small circular spots with dark borders and grey-white centres. Spots have dark pycnidia inside.",
        "medication" : [
            "Mancozeb 75% WP at 2.5 g/L every 7–10 days.",
            "Chlorothalonil 75% WP at 2 g/L.",
            "Copper fungicide as preventive spray.",
        ],
        "fertiliser" : [
            "Balanced NPK. Calcium and potassium supplements improve resistance.",
        ],
        "prevention" : "Mulching. Avoid wetting foliage. Crop rotation. Remove infected leaves.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "crop"       : "Tomato",
        "disease"    : "Spider Mites (Two-spotted)",
        "cause"      : "Tetranychus urticae (arachnid — not a fungus or bacteria)",
        "severity"   : "Moderate – High (worse in hot and dry weather)",
        "symptoms"   : "Fine webbing on undersides of leaves. Stippled bronzed leaves. Severe infestation causes leaf drop.",
        "medication" : [
            "Abamectin 1.8% EC at 0.5 mL/L — spray undersides of leaves thoroughly.",
            "Spiromesifen 22.9% SC at 0.75 mL/L.",
            "Neem oil 2% with soap solution as organic option.",
        ],
        "fertiliser" : [
            "Ensure adequate watering — moisture stress increases mite severity.",
            "Balanced NPK. Avoid excess nitrogen.",
        ],
        "prevention" : "Maintain humidity. Introduce predatory mites (Phytoseiulus persimilis). Avoid dusty field conditions.",
    },
    "Tomato___Target_Spot": {
        "crop"       : "Tomato",
        "disease"    : "Target Spot",
        "cause"      : "Corynespora cassiicola (fungus)",
        "severity"   : "Moderate",
        "symptoms"   : "Brown circular lesions with concentric rings on leaves. Spots also appear on stems and fruit.",
        "medication" : [
            "Azoxystrobin 23% SC at 1 mL/L.",
            "Fluxapyroxad 200 g/L SC at 0.75 mL/L.",
            "Remove and destroy infected leaves immediately.",
        ],
        "fertiliser" : [
            "Balanced NPK. Avoid excess nitrogen.",
        ],
        "prevention" : "Ensure proper plant spacing. Avoid leaf wetness. Stake plants for airflow.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "crop"       : "Tomato",
        "disease"    : "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "cause"      : "Begomovirus — spread by Bemisia tabaci (whitefly)",
        "severity"   : "HIGH — Virus. No cure once plant is infected.",
        "symptoms"   : "Upward curling of young leaves. Yellow leaf margins. Stunted plant. Flower drop. No fruit set.",
        "medication" : [
            "Control whitefly vector: Imidacloprid 17.8% SL at 0.5 mL/L soil drench.",
            "Thiamethoxam 25% WG at 0.3 g/L foliar spray.",
            "Remove and destroy all infected plants immediately.",
            "Use yellow sticky traps to monitor whitefly populations.",
        ],
        "fertiliser" : [
            "Balanced fertiliser to maintain health of remaining uninfected plants.",
            "Avoid excess nitrogen which promotes lush growth attractive to whiteflies.",
        ],
        "prevention" : "Plant resistant varieties with TY-1 gene. Use 50-mesh insect-proof nets. Install reflective mulch.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "crop"       : "Tomato",
        "disease"    : "Tomato Mosaic Virus (ToMV)",
        "cause"      : "Tobamovirus — mechanically transmitted by contact",
        "severity"   : "HIGH — Virus. No cure.",
        "symptoms"   : "Mosaic light and dark green mottling on leaves. Leaf distortion. Stunted growth. Brown fruit streaks.",
        "medication" : [
            "Remove and destroy infected plants promptly.",
            "Disinfect all tools with 10% bleach or 70% alcohol solution.",
            "Control aphid vectors with systemic insecticide.",
        ],
        "fertiliser" : [
            "Balanced NPK to maintain plant health of uninfected plants.",
        ],
        "prevention" : "Use virus-free certified seeds. Wash hands before handling plants. Control aphids.",
    },
    "Tomato___healthy": {
        "crop"       : "Tomato",
        "disease"    : "Healthy",
        "cause"      : "None",
        "severity"   : "None",
        "symptoms"   : "No disease symptoms detected. Plant looks healthy.",
        "medication" : ["No treatment required."],
        "fertiliser" : [
            "NPK 120:60:60 kg/ha for the full season.",
            "Calcium nitrate (0.5%) foliar spray at flowering stage.",
            "Micronutrient spray (Zinc, Iron, Manganese, Boron) every 3 weeks.",
        ],
        "prevention" : "Scout weekly. Stake plants. Use drip irrigation.",
    },
}

# ================================================================
#  BUILD MODEL (same architecture as train_model.py)
# ================================================================
def build_model(num_classes):
    m = models.efficientnet_b2(weights=None)
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_f, 512),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(512, num_classes),
    )
    return m

# ================================================================
#  LOAD MODEL  (called once and reused by app.py)
# ================================================================
_cache = {}   # simple cache so model loads only once

def load_predictor(model_dir=MODEL_DIR):
    if "model" in _cache:
        return _cache["model"], _cache["idx_to_class"], _cache["device"]

    cfg_path = os.path.join(model_dir, "config.json")
    idx_path = os.path.join(model_dir, "class_indices.json")
    wts_path = os.path.join(model_dir, "best_model.pth")

    for p in (cfg_path, idx_path, wts_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"\n[ERROR] File not found: {p}\n"
                "  Please run train_model.py first!"
            )

    with open(cfg_path) as f:
        cfg = json.load(f)
    with open(idx_path) as f:
        idx_to_class = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = build_model(cfg["num_classes"])
    model.load_state_dict(torch.load(wts_path, map_location=device))
    model  = model.to(device).eval()

    _cache["model"]        = model
    _cache["idx_to_class"] = idx_to_class
    _cache["device"]       = device
    return model, idx_to_class, device

# ================================================================
#  PREDICT FUNCTION  (called by app.py and CLI)
# ================================================================
def predict(image_path, model_dir=MODEL_DIR, top_k=5):
    model, idx_to_class, device = load_predictor(model_dir)

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    img    = Image.open(image_path).convert("RGB")
    tensor = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1).cpu().numpy()[0]

    top_idx     = np.argsort(probs)[::-1][:top_k]
    top_k_preds = [(idx_to_class[str(i)], float(probs[i])) for i in top_idx]
    pred_class  = top_k_preds[0][0]
    confidence  = top_k_preds[0][1]

    # Look up disease info (fallback for any unknown class)
    info = DB.get(pred_class, {
        "crop"      : pred_class.split("___")[0],
        "disease"   : pred_class.split("___")[-1].replace("_", " "),
        "cause"     : "Unknown — consult your local agronomist",
        "severity"  : "Unknown",
        "symptoms"  : "See local plant disease guide.",
        "medication": ["Consult your local agricultural extension officer."],
        "fertiliser": ["Apply balanced NPK as per soil test results."],
        "prevention": "Maintain field hygiene and practice crop rotation.",
    })

    return {
        "predicted_class": pred_class,
        "confidence"     : confidence,
        "top_k_preds"    : top_k_preds,
        "disease_info"   : info,
    }

# ================================================================
#  CLI  — python predict.py --image leaf.jpg
# ================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop Disease Predictor")
    parser.add_argument("--image",     required=True, help="Path to leaf image")
    parser.add_argument("--model_dir", default=MODEL_DIR)
    parser.add_argument("--top_k",    type=int, default=5)
    args   = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"\n[ERROR] Image not found: {args.image}\n")
        raise SystemExit(1)

    print("\n  Analysing image...")
    result = predict(args.image, args.model_dir, args.top_k)
    info   = result["disease_info"]

    print("\n" + "=" * 60)
    print("  CROP DISEASE ANALYSER REPORT")
    print("=" * 60)
    print(f"  Crop       : {info['crop']}")
    print(f"  Disease    : {info['disease']}")
    print(f"  Confidence : {result['confidence']*100:.1f}%")
    print(f"  Severity   : {info['severity']}")
    print(f"  Cause      : {info['cause']}")
    print(f"\n  Symptoms:\n    {info['symptoms']}")
    print(f"\n  Medication / Treatment:")
    for i, m in enumerate(info["medication"], 1):
        print(f"    {i}. {m}")
    print(f"\n  Fertiliser Recommendation:")
    for i, fert in enumerate(info["fertiliser"], 1):
        print(f"    {i}. {fert}")
    print(f"\n  Prevention:\n    {info['prevention']}")
    print(f"\n  Top-{args.top_k} Predictions:")
    for cls, prob in result["top_k_preds"]:
        bar = "█" * int(prob * 30) + "░" * (30 - int(prob * 30))
        print(f"    {bar}  {prob*100:5.1f}%  {cls}")
    print("=" * 60)
