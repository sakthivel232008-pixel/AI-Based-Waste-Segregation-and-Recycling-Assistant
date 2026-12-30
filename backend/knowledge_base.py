"""
Structured, factually grounded bilingual (English + Tamil) waste segregation
knowledge base aligned with India's Solid Waste Management (SWM) Rules 2016
color-coding standard and general recycling best practices.

Note on carbon impact estimates:
All per-item diversion CO2e values are clearly flagged as approximate reference
ranges derived from typical US EPA WARM / lifecycle screening factors (order-of-
magnitude guidance for educational tracking, not certified carbon audits).
"""
from typing import Dict, Any

# Standard municipal bin colors (India SWM Rules 2016 / widely adopted 3-bin + special)
BINS: Dict[str, Dict[str, Any]] = {
    "wet_organic": {
        "code": "wet_organic",
        "color_hex": "#16a34a",
        "bin_en": "Green Bin — Wet / Organic Waste",
        "bin_ta": "பச்சை குப்பைத்தொட்டி — ஈர / மக்கக்கூடிய கழிவு",
        "short_en": "Green (Wet)",
        "short_ta": "பச்சை (ஈரக் கழிவு)",
    },
    "dry_recyclable": {
        "code": "dry_recyclable",
        "color_hex": "#2563eb",
        "bin_en": "Blue Bin — Dry / Recyclable Waste",
        "bin_ta": "நீல குப்பைத்தொட்டி — உலர் / மறுசுழற்சி கழிவு",
        "short_en": "Blue (Dry)",
        "short_ta": "நீலம் (உலர் கழிவு)",
    },
    "hazardous_ewaste": {
        "code": "hazardous_ewaste",
        "color_hex": "#dc2626",
        "bin_en": "Red Bin / Authorized E-Waste Drop-Off",
        "bin_ta": "சிவப்பு குப்பைத்தொட்டி / அங்கீகரிக்கப்பட்ட மின்-கழிவு மையம்",
        "short_en": "Red (Hazardous/E-Waste)",
        "short_ta": "சிவப்பு (ஆபத்தான / மின்-கழிவு)",
    },
    "sanitary_reject": {
        "code": "sanitary_reject",
        "color_hex": "#4b5563",
        "bin_en": "Black / Grey Bin — General Reject Waste",
        "bin_ta": "கருப்பு / சாம்பல் குப்பைத்தொட்டி — மறுசுழற்சி செய்ய முடியாத கழிவு",
        "short_en": "Black (Reject)",
        "short_ta": "கருப்பு (பொதுக் கழிவு)",
    },
    "textile_reuse": {
        "code": "textile_reuse",
        "color_hex": "#9333ea",
        "bin_en": "Purple / Donation & Textile Recovery Drop-Off",
        "bin_ta": "ஊதா / தானம் மற்றும் துணி மறுபயன்பாட்டு மையம்",
        "short_en": "Reuse / Textile",
        "short_ta": "மறுபயன்பாடு / துணி",
    },
}

# Normalize class names across both our fine-tuned 6-class model and 12-class model
CLASS_ALIASES: Dict[str, str] = {
    "biodegradable": "biological",
    "biological": "biological",
    "organic": "biological",
    "food": "biological",
    "food_waste": "biological",
    "cardboard": "cardboard",
    "glass": "glass",
    "brown-glass": "brown-glass",
    "green-glass": "green-glass",
    "white-glass": "white-glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "battery": "battery",
    "clothes": "clothes",
    "shoes": "shoes",
    "trash": "trash",
}

WASTE_GUIDE: Dict[str, Dict[str, Any]] = {
    "biological": {
        "label_en": "Food / Organic Waste",
        "label_ta": "உணவு / மக்கக்கூடிய கழிவு",
        "bin": "wet_organic",
        "is_food_or_organic": True,
        "recyclable": False,
        "rinse_required_if_contaminated": False,
        "approx_weight_kg": 0.15,
        "approx_co2e_saved_kg": 0.08,
        "what_to_do_en": [
            "Place directly in the Green (Wet/Organic) bin without plastic bags.",
            "Compost at home (aerobic bin, vermicompost, or khamba pot) or send to biogas/municipal composting.",
            "Drain excess liquids/gravy first to prevent odor and leachate.",
            "If touching plastic, metal, glass, or cardboard items, separate and clean those recyclables before binning."
        ],
        "what_to_do_ta": [
            "பிளாஸ்டிக் பை இன்றி நேரடியாக பச்சை (ஈரக் கழிவு) குப்பைத்தொட்டியில் போடவும்.",
            "வீட்டில் மட்கச் செய்து உரம் (கம்போஸ்ட் / மண்புழு உரம்) தயாரிக்கலாம் அல்லது உயிரி எரிவாயு மையத்திற்கு அனுப்பலாம்.",
            "துர்நாற்றத்தைத் தவிர்க்க அதிகப்படியான நீர் அல்லது குழம்பை முதலில் வடிக்கவும்.",
            "பிளாஸ்டிக், உலோகம், கண்ணாடி அல்லது அட்டை மீது உணவு பட்டிருந்தால் அவற்றைத் தனியே பிரித்து சுத்தம் செய்யவும்."
        ],
        "household_tip_en": "Line your kitchen wet-waste caddy with newspaper or use a washable steel bucket instead of plastic liners.",
        "household_tip_ta": "சமையலறை ஈரக் கழிவு வாளியில் பிளாஸ்டிக் பைக்குப் பதிலாக செய்தித்தாள் அல்லது கழுவக்கூடிய எஃகு வாளியைப் பயன்படுத்தவும்.",
        "institution_tip_en": "Weigh daily canteen plate waste at peak hours; divert clean fruit/vegetable peels to an on-campus compost pit or OWC (Organic Waste Converter).",
        "institution_tip_ta": "உணவகத்தில் தினசரி மீதமாகும் உணவுக் கழிவை அளந்து, காய்கறித் தோல்களை வளாக உரக் குழி அல்லது OWC இயந்திரத்திற்கு அனுப்பவும்.",
        "upcycle_en": "Citrus peels make natural surface cleaners; coffee grounds and banana peels enrich garden soil.",
        "upcycle_ta": "எலுமிச்சை / ஆரஞ்சு தோல்களை இயற்கை சுத்திகரிப்பான் தயாரிக்கவும், வாழைப்பழத் தோல் மற்றும் காபித் தூளை செடிகளுக்கு உரமாகவும் பயன்படுத்தலாம்.",
    },
    "plastic": {
        "label_en": "Plastic Item",
        "label_ta": "பிளாஸ்டிக் பொருள்",
        "bin": "dry_recyclable",
        "is_food_or_organic": False,
        "recyclable": True,
        "rinse_required_if_contaminated": True,
        "approx_weight_kg": 0.04,
        "approx_co2e_saved_kg": 0.06,
        "what_to_do_en": [
            "Empty all remaining liquid or food inside.",
            "Rinse quickly with minimal water and air-dry before placing in the Blue (Dry) bin.",
            "Keep PET/HDPE bottles separate from thin single-use multi-layered wrappers (chips packets).",
            "Flatten bottles and replace caps (if accepted by your local recycler) to save collection space."
        ],
        "what_to_do_ta": [
            "உள்ளே இருக்கும் திரவம் அல்லது உணவை முழுமையாக வெளியேற்றவும்.",
            "குறைந்த நீரில் கழுவி, நன்கு உலர்த்திய பின் நீல (உலர் கழிவு) குப்பைத்தொட்டியில் போடவும்.",
            "PET/HDPE பாட்டில்களை மெல்லிய பல அடுக்கு பிளாஸ்டிக் உறைகளிலிருந்து (சிப்ஸ் பாக்கெட்) பிரித்து வைக்கவும்.",
            "சேகரிப்பு இடத்தைச் சேமிக்க பாட்டில்களை அழுத்தி வைக்கவும்."
        ],
        "household_tip_en": "Check the resin code (1 PET, 2 HDPE, 5 PP are most widely recycled). Avoid burning any plastic.",
        "household_tip_ta": "பிளாஸ்டிக் குறியீட்டைச் சரிபார்க்கவும் (1 PET, 2 HDPE, 5 PP எளிதில் மறுசுழற்சி செய்யப்படும்). பிளாஸ்டிக்கை ஒருபோதும் எரிக்க வேண்டாம்.",
        "institution_tip_en": "Set up a separate bottle-crush rack near water dispensers and cafeterias; partner with an authorized Plastic Recycling / PRO aggregator.",
        "institution_tip_ta": "குடிநீர் மற்றும் உணவக அருகே பாட்டில் சேகரிப்புத் தொட்டியை வைத்து, அங்கீகரிக்கப்பட்ட மறுசுழற்சி நிறுவனத்திடம் ஒப்படைக்கவும்.",
        "upcycle_en": "Clean sturdy PET bottles can become self-watering planters or drip-irrigation feeders.",
        "upcycle_ta": "சுத்தமான PET பாட்டில்களைச் செடித் தொட்டிகளாக அல்லது சொட்டு நீர்ப்பாசனக் குடுவைகளாக மாற்றலாம்.",
    },
    "paper": {
        "label_en": "Paper",
        "label_ta": "காகிதம்",
        "bin": "dry_recyclable",
        "is_food_or_organic": False,
        "recyclable": True,
        "rinse_required_if_contaminated": True,
        "approx_weight_kg": 0.03,
        "approx_co2e_saved_kg": 0.04,
        "what_to_do_en": [
            "Keep clean and dry — put directly in the Blue (Dry) bin.",
            "If heavily soaked with food oil, grease, or wet sauce, tear off clean parts for Blue bin and send oily/food-soiled paper to Green (Wet/Compost) bin.",
            "Remove plastic windows, heavy tape, and metal staples when possible.",
            "Avoid recycling thermal receipts (often coated with BPA/BPS) — put those in Reject (Black) bin."
        ],
        "what_to_do_ta": [
            "காகிதம் சுத்தமாகவும் உலர்வாகவும் இருந்தால் நேரடியாக நீல (உலர் கழிவு) குப்பைத்தொட்டியில் போடவும்.",
            "உணவு எண்ணெய் அல்லது குழம்பு ஊறியிருந்தால், சுத்தமான பகுதியை நீலத் தொட்டியிலும், எண்ணெய் பட்ட பகுதியை பச்சை (ஈர / உரம்) தொட்டியிலும் போடவும்.",
            "பிளாஸ்டிக் உறை, ஒட்டு நாடா மற்றும் ஸ்டேப்ளர் ஊசிகளை முடிந்தவரை அகற்றவும்.",
            "ரசீது காகிதங்களை (thermal receipts) கருப்புப் பொதுக் குப்பைத்தொட்டியில் போடவும்."
        ],
        "household_tip_en": "Bundle clean newspapers and office sheets flat so local kabadiwala/recyclers pay higher value.",
        "household_tip_ta": "பழைய செய்தித்தாள் மற்றும் காகிதங்களை மடிக்காமல் கட்டாகக் கட்டி மறுசுழற்சியாளர்களிடம் வழங்கவும்.",
        "institution_tip_en": "Place two-sided print reminders and dedicated shredded/office-paper bins next to every printer station.",
        "institution_tip_ta": "ஒவ்வொரு அச்சு இயந்திரத்தின் (printer) அருகிலும் இருபக்க அச்சிடுதல் அறிவுறுத்தலும் தனி காகிதத் தொட்டியும் வைக்கவும்.",
        "upcycle_en": "Reuse one-sided printouts as rough pads; clean scrap paper makes great seed-starter pots or gift wrap.",
        "upcycle_ta": "ஒரு பக்கம் அச்சிடப்பட்ட தாள்களை குறிப்பேடாகப் பயன்படுத்தவும்; சுத்தமான காகிதங்களை பரிசுப் பொட்டலமாக்கலாம்.",
    },
    "cardboard": {
        "label_en": "Cardboard",
        "label_ta": "அட்டைப்பெட்டி",
        "bin": "dry_recyclable",
        "is_food_or_organic": False,
        "recyclable": True,
        "rinse_required_if_contaminated": True,
        "approx_weight_kg": 0.18,
        "approx_co2e_saved_kg": 0.20,
        "what_to_do_en": [
            "Flatten boxes completely to save space and remove packing tape and shipping labels if easy.",
            "Place clean, dry cardboard in the Blue (Dry) bin.",
            "Pizza box rule: tear off the greasy food-stained bottom (Green/Compost or Reject) and recycle only the clean top lid in the Blue bin.",
            "Do not let cardboard get rained on — wet fibers lose recycling value."
        ],
        "what_to_do_ta": [
            "அட்டைப்பெட்டிகளைத் தட்டையாக மடித்து, முடிந்தால் ஒட்டு நாடாவை அகற்றி நீல (உலர்) தொட்டியில் போடவும்.",
            "பீட்சா பெட்டி விதி: எண்ணெய்/உணவு பட்ட அடிப்பகுதியை பச்சை (ஈர/உரம்) தொட்டியிலும், சுத்தமான மேல் மூடியை நீலத் தொட்டியிலும் போடவும்.",
            "அட்டை நனையாமல் உலர்வாகப் பாதுகாக்கவும்; நனைந்த அட்டையின் மறுசுழற்சி மதிப்பு குறையும்."
        ],
        "household_tip_en": "Flatten delivery cartons right after unboxing and stack them dry for weekly dry-waste collection.",
        "household_tip_ta": "ஆன்லைன் டெலிவரி அட்டைப்பெட்டிகளை உடனே தட்டையாக மடித்து உலர்வாகச் சேமிக்கவும்.",
        "institution_tip_en": "Deploy a collapsible cardboard cage near the mailroom/stores dock to prevent clean cartons from mixing with canteen waste.",
        "institution_tip_ta": "வளாகப் பொருட்கள் சேமிப்பறை அருகே அட்டைப்பெட்டிகளுக்குத் தனி கூண்டு அமைத்து உணவகக் கழிவுடன் கலக்காமல் தடுக்கவும்.",
        "upcycle_en": "Use clean brown cardboard as garden weed-barrier mulch, drawer organizers, or prototype craft boards.",
        "upcycle_ta": "சுத்தமான அட்டையைத் தோட்ட மண்ணுக்கு மூடாக்காகவும், அலமாரிப் பிரிப்பானாகவும் பயன்படுத்தலாம்.",
    },
    "metal": {
        "label_en": "Metal / Can",
        "label_ta": "உலோகம் / டின்",
        "bin": "dry_recyclable",
        "is_food_or_organic": False,
        "recyclable": True,
        "rinse_required_if_contaminated": True,
        "approx_weight_kg": 0.05,
        "approx_co2e_saved_kg": 0.25,
        "what_to_do_en": [
            "Empty contents, rinse food cans/beverage tins quickly, and drain dry.",
            "Place cleanly in the Blue (Dry) bin — aluminum and steel can be recycled repeatedly.",
            "Be careful of sharp tin lids: fold the lid slightly inward or wrap sharp edges safely.",
            "Pressurized aerosol cans with leftover chemicals must go to Red (Hazardous), not Blue."
        ],
        "what_to_do_ta": [
            "உள்ளே இருக்கும் உணவு அல்லது பானத்தை வெளியேற்றி, விரைவாகக் கழுவி உலர்த்தவும்.",
            "நீல (உலர் கழிவு) குப்பைத்தொட்டியில் போடவும் — அலுமினியம் மற்றும் எஃகு மீண்டும் மீண்டும் மறுசுழற்சி செய்யப்படும்.",
            "கூர்மையான டின் மூடிகளால் காயம் ஏற்படாமல் இருக்க மூடியை உள்ளே மடித்து வைக்கவும்.",
            "ரசாயனம் மீதமுள்ள ஸ்ப்ரே/ஏரோசால் கேன்களை சிவப்பு (ஆபத்தான) தொட்டியில் மட்டுமே போடவும்."
        ],
        "household_tip_en": "Aluminum cans are one of the highest-value recyclables — keep them rinsed so pests are not attracted.",
        "household_tip_ta": "அலுமினிய டின் மிக உயர்ந்த மறுசுழற்சி மதிப்புடையது; பூச்சிகள் வராமல் இருக்கக் கழுவி வைக்கவும்.",
        "institution_tip_en": "Separate aluminum beverage cans from steel food tins near cafeterias for direct scrap-dealer resale revenue.",
        "institution_tip_ta": "உணவகத்தில் அலுமினிய கேன்களை எஃகு டன்களிலிருந்து பிரித்து மறுசுழற்சி வருவாயை அதிகரிக்கலாம்.",
        "upcycle_en": "Cleaned food tins make sturdy desk pen holders, herb pots, or candle lanterns.",
        "upcycle_ta": "சுத்தமான டன்களை பேனா ஸ்டாண்ட், சிறு செடித் தொட்டி அல்லது அலங்கார விளக்குகளாக மாற்றலாம்.",
    },
    "glass": {
        "label_en": "Glass",
        "label_ta": "கண்ணாடி",
        "bin": "dry_recyclable",
        "is_food_or_organic": False,
        "recyclable": True,
        "rinse_required_if_contaminated": True,
        "approx_weight_kg": 0.25,
        "approx_co2e_saved_kg": 0.08,
        "what_to_do_en": [
            "Empty and rinse out food jars or beverage bottles, then let dry.",
            "Place intact bottles in the Blue (Dry) bin; separate metal caps (also Blue bin).",
            "If broken, wrap shards carefully in thick newspaper, label 'BROKEN GLASS', and hand separately to protect waste workers.",
            "Do NOT mix heat-resistant ovenware (Pyrex), window panes, or tube lights with regular container glass."
        ],
        "what_to_do_ta": [
            "கண்ணாடி பாட்டில் அல்லது ஜாடியில் உள்ள உணவு/திரவத்தை வெளியேற்றி கழுவி உலர்த்தவும்.",
            "உடையாத பாட்டில்களை நீல (உலர்) குப்பைத்தொட்டியில் போடவும்; உலோக மூடிகளைத் தனியே நீலத் தொட்டியில் போடவும்.",
            "உடைந்த கண்ணாடியைத் தடித்த செய்தித்தாளில் சுற்றி, 'உடைந்த கண்ணாடி' என எழுதித் தனியே ஒப்படைக்கவும்.",
            "வெப்பத் தாங்கும் கண்ணாடி, ஜன்னல் கண்ணாடி, டியூப் லைட் ஆகியவற்றைச் சாதாரண கண்ணாடி பாட்டில்களுடன் கலக்க வேண்டாம்."
        ],
        "household_tip_en": "Reuse sturdy jam/pickle jars at home first before recycling — reuse saves even more energy than recycling.",
        "household_tip_ta": "ஜாம்/ஊறுகாய் கண்ணாடி ஜாடிகளை மறுசுழற்சி செய்வதற்கு முன் வீட்டு சேமிப்பிற்கு மீண்டும் பயன்படுத்தவும்.",
        "institution_tip_en": "Use padded glass-return crates behind canteens and labs to avoid shattering and injury.",
        "institution_tip_ta": "உணவகம் மற்றும் ஆய்வகங்களில் கண்ணாடி உடையாமல் சேகரிக்க பாதுகாப்பான பெட்டிகளைப் பயன்படுத்தவும்.",
        "upcycle_en": "Clear glass jars are ideal for zero-waste dry-goods storage, overnight oats, or flower vases.",
        "upcycle_ta": "கண்ணாடி ஜாடிகளைப் பொருட்கள் சேமிக்க அல்லது பூந்தொட்டியாகப் பயன்படுத்தலாம்.",
    },
    "brown-glass": {
        "label_en": "Brown Glass",
        "label_ta": "பழுப்பு நிறக் கண்ணாடி",
        "bin": "dry_recyclable",
        "is_food_or_organic": False,
        "recyclable": True,
        "rinse_required_if_contaminated": True,
        "approx_weight_kg": 0.25,
        "approx_co2e_saved_kg": 0.08,
        "what_to_do_en": [
            "Empty and rinse out residue; dry before recycling in Blue (Dry) bin.",
            "Keep amber/brown glass separated by color if your local recycler requests color-sorted glass.",
            "If it contained medicine/chemicals, rinse carefully only if safe or follow Red (Hazardous) medical bottle rules."
        ],
        "what_to_do_ta": [
            "மீதமுள்ள திரவத்தை வெளியேற்றி கழுவி உலர்த்திய பின் நீல (உலர்) தொட்டியில் போடவும்.",
            "மறுசுழற்சி மையம் கேட்டால் பழுப்பு கண்ணாடியை நிறத்தின்படி தனியே பிரிக்கவும்.",
            "மருந்து/ரசாயன பாட்டிலாக இருந்தால் பாதுகாப்பாக சிவப்பு (ஆபத்தான) கழிவு விதிமுறைகளைப் பின்பற்றவும்."
        ],
        "household_tip_en": "Amber bottles naturally block UV light — great for reusing to store homemade oils or herbal preparations.",
        "household_tip_ta": "பழுப்பு பாட்டில்கள் சூரிய ஒளியைத் தடுப்பதால் எண்ணெய் போன்றவற்றைச் சேமிக்க மறுபயன்பாடு செய்யலாம்.",
        "institution_tip_en": "Separate beverage amber glass from laboratory chemical bottles — never mix lab reagent glass into regular recycling.",
        "institution_tip_ta": "பானப் பாட்டில்களையும் ஆய்வக ரசாயனப் பாட்டில்களையும் ஒருபோதும் ஒன்றாகக் கலக்க வேண்டாம்.",
        "upcycle_en": "Reuse rinsed amber bottles as minimalist vases or soap dispensers with a pump lid.",
        "upcycle_ta": "சுத்தமான பழுப்பு பாட்டில்களை சோப்பு குடுவை அல்லது அலங்காரப் பூந்தொட்டியாக மாற்றலாம்.",
    },
    "green-glass": {
        "label_en": "Green Glass",
        "label_ta": "பச்சை நிறக் கண்ணாடி",
        "bin": "dry_recyclable",
        "is_food_or_organic": False,
        "recyclable": True,
        "rinse_required_if_contaminated": True,
        "approx_weight_kg": 0.25,
        "approx_co2e_saved_kg": 0.08,
        "what_to_do_en": [
            "Empty and rinse clean, remove metal caps, and place in the Blue (Dry) bin.",
            "Sort green glass separately when color-specific glass collection is available.",
            "Wrap broken shards in newspaper and label clearly for worker safety."
        ],
        "what_to_do_ta": [
            "காலி செய்து கழுவி, உலோக மூடியை அகற்றி நீல (உலர்) தொட்டியில் போடவும்.",
            "நிறம் பிரித்து சேகரிக்கும் வசதி இருந்தால் பச்சைக் கண்ணாடியைத் தனியே வைக்கவும்.",
            "உடைந்திருந்தால் செய்தித்தாளில் சுற்றித் தெளிவாக எழுதி ஒப்படைக்கவும்."
        ],
        "household_tip_en": "Rinse immediately after use so sticky sugars/drinks do not dry inside the bottle.",
        "household_tip_ta": "பயன்படுத்திய உடனே கழுவினால் இனிப்பு/திரவக் கறை உள்ளே உலராமல் சுத்தமாக இருக்கும்.",
        "institution_tip_en": "Keep color-sorted bins at hospitality/event venues to raise glass cullet quality.",
        "institution_tip_ta": "நிகழ்வு மற்றும் உணவக இடங்களில் நிறம் வாரியாகக் கண்ணாடி சேகரித்தால் மறுசுழற்சி தரம் உயரும்.",
        "upcycle_en": "Turn clean green bottles into chilled drinking-water bottles or fairy-light table decor.",
        "upcycle_ta": "சுத்தமான பச்சை பாட்டில்களை குடிநீர் பாட்டில் அல்லது அலங்கார விளக்குகளாக மாற்றலாம்.",
    },
    "white-glass": {
        "label_en": "Clear / White Glass",
        "label_ta": "தெளிவான / வெள்ளைக் கண்ணாடி",
        "bin": "dry_recyclable",
        "is_food_or_organic": False,
        "recyclable": True,
        "rinse_required_if_contaminated": True,
        "approx_weight_kg": 0.25,
        "approx_co2e_saved_kg": 0.08,
        "what_to_do_en": [
            "Empty and rinse out all food/sauce residue completely; dry and place in the Blue (Dry) bin.",
            "Clear (flint) glass has the highest recycling flexibility — avoid mixing ceramic plates or mirrors.",
            "Wrap broken pieces securely in thick paper and label clearly."
        ],
        "what_to_do_ta": [
            "உணவு மற்றும் சாஸ் கறைகளை முழுமையாகக் கழுவி உலர்த்தி நீல (உலர்) தொட்டியில் போடவும்.",
            "தெளிவான கண்ணாடி எளிதில் மறுசுழற்சி ஆகும்; பீங்கான் அல்லது கண்ணாடி முகம் பார்க்கும் பிம்பக் கண்ணாடியுடன் கலக்க வேண்டாம்.",
            "உடைந்த கண்ணாடியை பாதுகாப்பாகச் செய்தித்தாளில் சுற்றித் தனியே ஒப்படைக்கவும்."
        ],
        "household_tip_en": "Keep clear food jars for spice and lentil storage to cut single-use plastic purchases.",
        "household_tip_ta": "மசாலா மற்றும் பருப்பு வகைகளைச் சேமிக்கத் தெளிவான கண்ணாடி ஜாடிகளை மீண்டும் பயன்படுத்தவும்.",
        "institution_tip_en": "Do not put broken fluorescent bulbs or lab borosilicate glass into clear container bins.",
        "institution_tip_ta": "உடைந்த பல்புகள் மற்றும் ஆய்வக கண்ணாடியை சாதாரண கண்ணாடித் தொட்டியில் போட வேண்டாம்.",
        "upcycle_en": "Ideal for DIY terrariums, propagation jars for indoor plants, or pantry containers.",
        "upcycle_ta": "செடி வளர்க்க, சிறிய டெரேரியம் அல்லது சமையலறை சேமிப்பு டப்பாவாகப் பயன்படுத்தலாம்.",
    },
    "battery": {
        "label_en": "Battery (Hazardous / E-Waste)",
        "label_ta": "மின்கலம் / பேட்டரி (ஆபத்தான மின்-கழிவு)",
        "bin": "hazardous_ewaste",
        "is_food_or_organic": False,
        "recyclable": True,
        "rinse_required_if_contaminated": False,
        "approx_weight_kg": 0.05,
        "approx_co2e_saved_kg": 0.12,
        "what_to_do_en": [
            "NEVER throw batteries into Green (Wet) or Blue (Dry) bins — risk of fire and toxic heavy-metal leaks.",
            "Tape over the metal terminals (especially lithium/9V batteries) with non-conductive tape.",
            "Store in a cool, dry, non-metal container until dropped off at an authorized E-Waste / battery collection point.",
            "If leaking or swollen, wear gloves, isolate in a sealed bag, and bring to hazardous-waste collection."
        ],
        "what_to_do_ta": [
            "பேட்டரிகளை ஒருபோதும் பச்சை அல்லது நீல குப்பைத்தொட்டியில் போட வேண்டாம் — தீ விபத்து மற்றும் நச்சுக் கசிவு அபாயம் உள்ளது.",
            "பேட்டரியின் உலோக முனைகளை (terminals) இன்சுலேஷன் டேப் மூலம் மூடவும்.",
            "அங்கீகரிக்கப்பட்ட மின்-கழிவு (E-Waste) சேகரிப்பு மையத்தில் ஒப்படைக்கும் வரை உலர்ந்த, குளிர்ந்த இடத்தில் சேமிக்கவும்.",
            "கசிவு அல்லது வீக்கம் இருந்தால் கையுறை அணிந்து தனியாகப் பாதுகாப்பாகப் பையில் வைக்கவும்."
        ],
        "household_tip_en": "Keep a small labeled jar for dead AA/AAA, button cells, and phone batteries; drop off quarterly.",
        "household_tip_ta": "பயனற்ற பேட்டரிகளுக்குத் தனி டப்பா வைத்து, 3 மாதத்திற்கு ஒருமுறை மின்-கழிவு மையத்தில் ஒப்படைக்கவும்.",
        "institution_tip_en": "Maintain a dedicated fire-safe e-waste & battery drop box at reception/hostels; log pickups with a CPCB/SPCB-authorized recycler.",
        "institution_tip_ta": "வரவேற்பறை மற்றும் விடுதியில் தீத்தடுப்பு மின்-கழிவுப் பெட்டி வைத்து, அங்கீகரிக்கப்பட்ட மறுசுழற்சி நிறுவனத்திடம் பதிவோடு ஒப்படைக்கவும்.",
        "upcycle_en": "Switch to rechargeable NiMH cells for remotes and lab tools to eliminate single-use battery waste.",
        "upcycle_ta": "மீண்டும் சார்ஜ் செய்யக்கூடிய (rechargeable) பேட்டரிகளைப் பயன்படுத்தி கழிவைக் குறைக்கலாம்.",
    },
    "clothes": {
        "label_en": "Clothes / Textile",
        "label_ta": "துணிகள் / ஆடை",
        "bin": "textile_reuse",
        "is_food_or_organic": False,
        "recyclable": True,
        "rinse_required_if_contaminated": False,
        "approx_weight_kg": 0.40,
        "approx_co2e_saved_kg": 1.20,
        "what_to_do_en": [
            "Wash and dry first; keep wearable clothes separate from torn/unusable rags.",
            "Donate clean, wearable garments to local NGOs, shelters, or clothing swap drives.",
            "Send worn-out textiles to a fabric recycling drop-off instead of general landfill bins.",
            "Clean cotton scraps can be reused as household cleaning rags."
        ],
        "what_to_do_ta": [
            "முதலில் துவைத்து உலர்த்தி, அணியக்கூடிய துணிகளையும் கிழிந்த துணிகளையும் பிரிக்கவும்.",
            "நல்ல நிலையில் உள்ள ஆடைகளை உள்ளூர் தொண்டு நிறுவனங்கள் (NGO) அல்லது தேவைப்படுவோருக்கு தானம் செய்யவும்.",
            "கிழிந்த துணிகளைப் பொதுக் குப்பையில் போடாமல் துணி மறுசுழற்சி மையத்திற்கு அனுப்பவும்.",
            "பருத்தி துணித் துண்டுகளை வீட்டுச் சுத்தப்படுத்தும் துணியாகப் பயன்படுத்தலாம்."
        ],
        "household_tip_en": "Repair minor tears/buttons before discarding — extending garment life saves water and resources.",
        "household_tip_ta": "சிறிய கிழிசல் அல்லது பொத்தான்களைச் சரிசெய்து மீண்டும் பயன்படுத்துங்கள்.",
        "institution_tip_en": "Run semester-end hostel clothing donation drives and redirect unwearable uniforms to textile shredders.",
        "institution_tip_ta": "விடுதிகளில் பருவ இறுதி ஆடைத் தான முகாம்கள் நடத்தி, பயன்படுத்த முடியாத சீருடைகளைத் துணி மறுசுழற்சிக்கு அனுப்பவும்.",
        "upcycle_en": "Turn old cotton t-shirts into reusable grocery tote bags, cleaning cloths, or braided mats.",
        "upcycle_ta": "பழைய பருத்தி சட்டைகளை மறுபயன்பாட்டுத் துணிப்பை அல்லது கால்மிதியாக மாற்றலாம்.",
    },
    "shoes": {
        "label_en": "Footwear / Shoes",
        "label_ta": "காலணிகள் / ஷூக்கள்",
        "bin": "textile_reuse",
        "is_food_or_organic": False,
        "recyclable": True,
        "rinse_required_if_contaminated": False,
        "approx_weight_kg": 0.50,
        "approx_co2e_saved_kg": 0.90,
        "what_to_do_en": [
            "If still usable, clean gently, tie pairs together, and donate to shelters or community drives.",
            "Repair loose soles or laces at a local cobbler to extend lifespan.",
            "If completely worn out, check brand take-back/rubber-recycling programs before placing in Reject (Black) bin."
        ],
        "what_to_do_ta": [
            "இன்னும் அணியக்கூடிய நிலையில் இருந்தால் சுத்தம் செய்து, ஜோடியாகக் கட்டி தானம் செய்யவும்.",
            "அடிப்பாகம் தளர்ந்திருந்தால் உள்ளூர் செருப்புத் தைப்பவரிடம் சரிசெய்து நீண்ட காலம் பயன்படுத்தவும்.",
            "முழுவதும் சேதமடைந்தால் நிறுவனத்தின் திரும்பப் பெறும் திட்டங்களைச் சரிபார்த்த பின் கருப்பு (பொது) தொட்டியில் போடவும்."
        ],
        "household_tip_en": "Always tie shoe pairs together so they don't get separated during donation sorting.",
        "household_tip_ta": "தானம் செய்யும்போது காலணிகள் பிரிந்து விடாமல் ஜோடியாகக் கட்டி வைக்கவும்.",
        "institution_tip_en": "Include footwear collection bins alongside annual hostel move-out sustainability drives.",
        "institution_tip_ta": "ஆண்டு விடுதி காலி செய்யும் போது காலணி தானப் பெட்டிகளையும் சேர்த்து அமைக்கவும்.",
        "upcycle_en": "Old sturdy boots can serve as quirky outdoor garden planters.",
        "upcycle_ta": "பயனற்ற பூட்ஸ்களை தோட்டத்தில் வித்தியாசமான செடித் தொட்டியாக மாற்றலாம்.",
    },
    "trash": {
        "label_en": "General Reject / Mixed Waste",
        "label_ta": "மறுசுழற்சி செய்ய முடியாத பொதுக் கழிவு",
        "bin": "sanitary_reject",
        "is_food_or_organic": False,
        "recyclable": False,
        "rinse_required_if_contaminated": False,
        "approx_weight_kg": 0.08,
        "approx_co2e_saved_kg": 0.00,
        "what_to_do_en": [
            "Inspect closely first — many 'mixed trash' items can actually be split into Wet (Green) and Dry (Blue).",
            "Non-recyclable composite items (foiled wrappers, soiled tissues, broken ceramics, dusty sweepings) go in the Black/Grey Reject bin.",
            "If the item looks sanitary, medical, or chemical, dispose safely in a wrapped Domestic Hazardous / Red bag."
        ],
        "what_to_do_ta": [
            "முதலில் நன்கு பரிசோதிக்கவும் — பல கலவைக் கழிவுகளில் ஈர மற்றும் உலர் பொருட்கள் பிரிக்கக்கூடியவை.",
            "மறுசுழற்சி செய்ய முடியாத பொருட்கள் (அழுக்குத் திசுக்கள், உடைந்த பீங்கான், தூசி) கருப்பு/சாம்பல் தொட்டியில் போடவும்.",
            "சுகாதார/மருத்துவ அல்லது ரசாயனக் கழிவாக இருந்தால் காகிதத்தில் சுற்றி சிவப்பு (ஆபத்தான) தொட்டியில் பாதுகாப்பாகப் போடவும்."
        ],
        "household_tip_en": "Track what lands in your reject bin for one week — switching those top 3 items to reusables cuts waste dramatically.",
        "household_tip_ta": "ஒரு வாரம் பொதுக் குப்பையில் விழும் பொருட்களைக் கவனித்து, அதிகம் வரும் பொருட்களுக்கு மறுபயன்பாட்டு மாற்றத்தைத் தேர்வு செய்யவும்.",
        "institution_tip_en": "Audit black/reject bags weekly; high reject volume usually signals poor bin signage or missing rinse stations.",
        "institution_tip_ta": "வாரந்தோறும் கருப்புக் குப்பைப் பைகளைத் தணிக்கை செய்து, தவறான பிரிப்பைத் தவிர்க்கத் தெளிவான அறிவிப்புப் பலகைகளை வைக்கவும்.",
        "upcycle_en": "Avoid multi-layer single-use items when a refillable or glass/metal alternative exists.",
        "upcycle_ta": "ஒருமுறை பயன்படுத்தும் பல அடுக்கு பொருட்களுக்குப் பதிலாக கண்ணாடி/உலோக மறுபயன்பாட்டுப் பொருட்களைத் தேர்வு செய்யவும்.",
    },
}


def normalize_class(raw_name: str) -> str:
    key = raw_name.strip().lower().replace("_", "-").replace(" ", "-")
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    if key.replace("-", "_") in CLASS_ALIASES:
        return CLASS_ALIASES[key.replace("-", "_")]
    if key in WASTE_GUIDE:
        return key
    # Fuzzy keyword fallbacks
    for kw, target in [
        ("food", "biological"),
        ("organic", "biological"),
        ("bio", "biological"),
        ("banana", "biological"),
        ("peel", "biological"),
        ("fruit", "biological"),
        ("veg", "biological"),
        ("cardboard", "cardboard"),
        ("box", "cardboard"),
        ("pizza", "cardboard"),
        ("paper", "paper"),
        ("bottle", "plastic"),
        ("plastic", "plastic"),
        ("wrapper", "plastic"),
        ("cup", "plastic"),
        ("can", "metal"),
        ("metal", "metal"),
        ("foil", "metal"),
        ("glass", "glass"),
        ("battery", "battery"),
        ("cloth", "clothes"),
        ("shirt", "clothes"),
        ("shoe", "shoes"),
    ]:
        if kw in key:
            return target
    return "trash"


def get_item_guidance(raw_class: str, contaminated: bool = False, mode: str = "household") -> Dict[str, Any]:
    norm = normalize_class(raw_class)
    guide = WASTE_GUIDE[norm]
    bin_info = BINS[guide["bin"]]

    override_bin = bin_info
    contam_alert_en = None
    contam_alert_ta = None
    action_en = list(guide["what_to_do_en"])
    action_ta = list(guide["what_to_do_ta"])

    if contaminated and guide["rinse_required_if_contaminated"]:
        if norm in ("paper", "cardboard"):
            contam_alert_en = (
                "FOOD CONTAMINATION WARNING: Oil, grease, or food residue lowers paper/cardboard "
                "recycling quality and can ruin an entire batch. Separate clean portions for the Blue "
                "(Dry) bin and move greasy/wet food-stained portions to the Green (Wet/Compost) bin."
            )
            contam_alert_ta = (
                "உணவுக் கழிவு கலப்பு எச்சரிக்கை: எண்ணெய், குழம்பு அல்லது உணவுக் கறை காகிதம்/அட்டையின் "
                "மறுசுழற்சி தரத்தைக் கெடுத்துவிடும். சுத்தமான பகுதியை நீல (உலர்) தொட்டியிலும், "
                "உணவு/எண்ணெய் பட்ட பகுதியை பச்சை (ஈர/உரம்) தொட்டியிலும் போடவும்."
            )
            action_en.insert(0, "STOP & CHECK: Remove food scraps and tear away oil/grease-stained sections before recycling!")
            action_ta.insert(0, "கவனம்: மறுசுழற்சி செய்வதற்கு முன் உணவுத் துணுக்குகளை நீக்கி, எண்ணெய் பட்ட பகுதியைக் கிழித்துப் பிரிக்கவும்!")
        else:
            contam_alert_en = (
                "FOOD CONTAMINATION WARNING: Food/organic residue detected on or next to this recyclable item. "
                "Empty, rinse lightly with minimal water, and let it dry BEFORE placing in the Blue (Dry) bin!"
            )
            contam_alert_ta = (
                "உணவுக் கழிவு கலப்பு எச்சரிக்கை: இந்த மறுசுழற்சிப் பொருளில் அல்லது அருகில் உணவுக் கழிவு உள்ளது. "
                "நீல (உலர்) குப்பைத்தொட்டியில் போடுவதற்கு முன் காலி செய்து, குறைந்த நீரில் கழுவி நன்கு உலர்த்தவும்!"
            )
            action_en.insert(0, "RINSE FIRST: Wash away food residue and dry thoroughly before dropping into Blue (Dry) bin.")
            action_ta.insert(0, "முதலில் கழுவவும்: நீல (உலர்) தொட்டியில் போடுவதற்கு முன் உணவுக் கறையைக் கழுவி நன்கு உலர்த்தவும்.")

    tip_en = guide["institution_tip_en"] if mode == "institution" else guide["household_tip_en"]
    tip_ta = guide["institution_tip_ta"] if mode == "institution" else guide["household_tip_ta"]

    return {
        "normalized_class": norm,
        "label_en": guide["label_en"],
        "label_ta": guide["label_ta"],
        "bin_code": override_bin["code"],
        "bin_color_hex": override_bin["color_hex"],
        "bin_en": override_bin["bin_en"],
        "bin_ta": override_bin["bin_ta"],
        "bin_short_en": override_bin["short_en"],
        "bin_short_ta": override_bin["short_ta"],
        "is_food_or_organic": guide["is_food_or_organic"],
        "recyclable": guide["recyclable"],
        "contaminated": contaminated,
        "contamination_alert_en": contam_alert_en,
        "contamination_alert_ta": contam_alert_ta,
        "what_to_do_en": action_en,
        "what_to_do_ta": action_ta,
        "mode_tip_en": tip_en,
        "mode_tip_ta": tip_ta,
        "upcycle_en": guide["upcycle_en"],
        "upcycle_ta": guide["upcycle_ta"],
        "approx_weight_kg": guide["approx_weight_kg"],
        "approx_co2e_saved_kg": guide["approx_co2e_saved_kg"] if not (contaminated and norm in ("paper", "cardboard")) else round(guide["approx_co2e_saved_kg"] * 0.4, 3),
    }
