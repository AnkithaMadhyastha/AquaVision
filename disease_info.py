# disease_info.py
def load_disease_descriptions():
    return {
        "healthy":{
            "Description":"A fish showing no signs of disease, with normal behavior, intact fins, clear eyes, and shiny skin.",
            "Symptoms":"Active swimming, regular feeding, vibrant coloration, no lesions or abnormal growths.",
            "Precautions":"Provide balanced nutrition, maintain optimal water parameters (pH, oxygen, temperature), perform regular tank/pool cleaning, and avoid sudden environmental changes."

        },
        "bacterial": {
            "Description":"Caused by pathogenic bacteria such as Aeromonas or Pseudomonas. Common in polluted or overcrowded water conditions.",
            "Symptoms":"Ulcers on body, red spots, fin rot, swollen abdomen, bleeding gills, lethargic behavior.",
            "Precautions":"Maintain clean water, avoid overstocking, quarantine infected fish, use antibiotics under expert guidance, and disinfect equipment regularly."
    },
        "fungal": {
            "Description":"Fungal spores (like Saprolegnia) infect injured or weak fish, appearing as cotton-like growths on skin, gills, or fins.",
            "Symptoms":"White to gray fuzzy patches, loss of appetite, rubbing against objects, clamped fins, slow movement.",
            "Precautions":"Remove dead or injured fish promptly, improve water quality, reduce stress, and treat with antifungal baths (e.g., salt, potassium permanganate)."
        }
    }
