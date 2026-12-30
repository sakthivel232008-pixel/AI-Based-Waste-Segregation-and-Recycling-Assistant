/* EcoSort AI — Bilingual (English + Tamil) Frontend Logic */
const state = {
  lang: "en",
  mode: "household",
  selectedFile: null,
  lastResult: null,
  sessionApiKey: localStorage.getItem("ecosort_session_gemini_key") || "",
  mediaStream: null,
  recognition: null,
  isListening: false,
  envFilePath: "",
};

const I18N = {
  en: {
    brandSub: "Smart Waste Segregation & Contamination Assistant",
    modeHousehold: "🏠 Household",
    modeInstitution: "🏢 Institution",
    tabScanner: "📸 Smart Scanner",
    tabAnalytics: "📊 Audit Dashboard",
    tabModels: "🧠 Dataset & Models",
    tabGuide: "📘 Bin Guide",
    scanTitle: "Scan Multiple Waste Items",
    scanSubtitle: "Detects multiple objects in one photo, checks for food/grease contamination, and recommends exact bin & cleanup steps.",
    btnCamera: "📷 Camera",
    btnCapture: "📸 Capture & Analyze",
    btnClose: "Close",
    dropTitle: "Drop a waste photo here or click to upload",
    dropSub: "Supports JPG, PNG, WEBP • Multi-object & food-contamination detection",
    confLabel: "Sensitivity:",
    geminiToggle: "Enable Gemini Vision check (when key is set)",
    btnAnalyze: "⚡ Analyze Image",
    samplesLabel: "Try real multi-object test images from our dataset:",
    analyzing: "Running multi-object YOLO detector & food-contamination analyzer…",
    btnSpeak: "🔊 Read Aloud",
    btnSpeakSummary: "🔊 Speak Summary",
    binActionTitle: "Where Each Item Goes",
    estWeight: "Est. Weight",
    estCo2: "Est. CO₂e Saved*",
    itemsTitle: "Detected Items & What To Do",
    voiceTitle: "🎙️ Voice Assistant",
    voiceSubtitle: "Speak or type in Tamil (தமிழ்) or English",
    autoSpeak: "Auto Voice",
    micReady: "Tap mic to speak (English)",
    micListening: "Listening… speak now!",
    btnStopVoice: "⏹ Stop Voice",
    btnSend: "Send",
    chatPlaceholder: "Ask about any waste item…",
    dashTitle: "Segregation & Contamination Dashboard",
    dashSubtitle: "Live statistics from your local SQLite scan history — zero mock data.",
    btnRefresh: "↻ Refresh",
    btnExportCsv: "⬇ Export CSV Audit",
    catBreakdown: "Items Detected by Category",
    binBreakdown: "Items by Disposal Bin",
    recentScans: "Recent Scan Audit Log",
    modelsTitle: "Dataset Provenance & Model Metrics",
    modelsSubtitle: "Every metric and chart below is computed directly from real downloaded data and actual training runs.",
    guideTitle: "Waste Segregation Guide (SWM Rules 2016)",
    guideSubtitle: "Color-coded disposal categories in English & Tamil, including food-contamination rules.",
    contamBannerTitle: "Food Contamination Alert — Clean Before Recycling!",
    quickPrompts: [
      "What did you detect in my scan?",
      "Is a greasy pizza box recyclable?",
      "How to dispose dead batteries?",
      "How to clean food jars for recycling?",
    ],
  },
  ta: {
    brandSub: "புத்திசாலித்தனமான கழிவு வகைப்பாடு & உணவுக் கறை கண்டறிதல் உதவியாளர்",
    modeHousehold: "🏠 வீடு",
    modeInstitution: "🏢 நிறுவனம்",
    tabScanner: "📸 ஸ்மார்ட் ஸ்கேனர்",
    tabAnalytics: "📊 தணிக்கை பலகை",
    tabModels: "🧠 தரவு & மாதிரிகள்",
    tabGuide: "📘 குப்பைத்தொட்டி வழிகாட்டி",
    scanTitle: "ஒரே படத்தில் பல கழிவுகளை ஸ்கேன் செய்க",
    scanSubtitle: "ஒரே புகைப்படத்தில் பல கழிவுகளைக் கண்டறிந்து, உணவுக் கறை உள்ளதா எனச் சரிபார்த்து, சரியான தொட்டி மற்றும் சுத்தம் செய்யும் வழியைக் கூறுகிறது.",
    btnCamera: "📷 கேமரா",
    btnCapture: "📸 படம் எடுத்து ஆய்வு செய்க",
    btnClose: "மூடு",
    dropTitle: "கழிவுப் படத்தை இங்கே இழுத்துப் போடவும் அல்லது கிளிக் செய்யவும்",
    dropSub: "JPG, PNG, WEBP ஆதரவு • பல பொருள் & உணவுக் கறை கண்டறிதல்",
    confLabel: "நுணுக்கம்:",
    geminiToggle: "Gemini Vision ஆய்வை இயக்கு (API விசை இருந்தால்)",
    btnAnalyze: "⚡ படத்தை ஆய்வு செய்க",
    samplesLabel: "உண்மையான தரவுத் தொகுப்பின் சோதனைப் படங்களை முயலுங்கள்:",
    analyzing: "YOLO பல-பொருள் கண்டறிப்பான் மற்றும் உணவுக் கறை பகுப்பாய்வி இயங்குகிறது…",
    btnSpeak: "🔊 சத்தமாகப் படி",
    btnSpeakSummary: "🔊 சுருக்கத்தைப் படி",
    binActionTitle: "எந்தப் பொருள் எந்தத் தொட்டிக்கு?",
    estWeight: "தோராய எடை",
    estCo2: "சேமித்த CO₂e*",
    itemsTitle: "கண்டறியப்பட்ட பொருட்களும் செய்ய வேண்டியவையும்",
    voiceTitle: "🎙️ குரல் உதவியாளர்",
    voiceSubtitle: "தமிழ் அல்லது ஆங்கிலத்தில் பேசவும் / தட்டச்சு செய்யவும்",
    autoSpeak: "தானியங்கி குரல்",
    micReady: "தமிழில் பேச மைக்கைத் தட்டவும்",
    micListening: "கேட்கிறேன்… இப்போது பேசுங்கள்!",
    btnStopVoice: "⏹ குரலை நிறுத்து",
    btnSend: "அனுப்பு",
    chatPlaceholder: "எந்தக் கழிவுப் பொருள் பற்றியும் கேளுங்கள்…",
    dashTitle: "கழிவு வகைப்பாடு & மாசு தணிக்கை பலகை",
    dashSubtitle: "உங்கள் உள்ளூர் SQLite தரவுத்தளத்திலிருந்து நேரடிப் புள்ளிவிவரங்கள்.",
    btnRefresh: "↻ புதுப்பி",
    btnExportCsv: "⬇ CSV அறிக்கை பதிவிறக்கு",
    catBreakdown: "வகை வாரியாகக் கண்டறியப்பட்ட பொருட்கள்",
    binBreakdown: "தொட்டி வாரியாகக் கழிவுகள்",
    recentScans: "சமீபத்திய ஸ்கேன் பதிவுகள்",
    modelsTitle: "தரவுத் தொகுப்பு & AI மாதிரி துல்லியம்",
    modelsSubtitle: "கீழுள்ள அனைத்து எண்களும் வரைபடங்களும் உண்மையான தரவு மற்றும் பயிற்சியிலிருந்து கணக்கிடப்பட்டவை.",
    guideTitle: "கழிவு வகைப்பாடு வழிகாட்டி (SWM விதிகள் 2016)",
    guideSubtitle: "நிறம் வாரியான தொட்டிகள் மற்றும் உணவுக் கறை சுத்தம் செய்யும் விதிகள் (தமிழ் & ஆங்கிலம்).",
    contamBannerTitle: "உணவுக் கறை எச்சரிக்கை — மறுசுழற்சிக்கு முன் சுத்தம் செய்யவும்!",
    quickPrompts: [
      "இப்போது படத்தில் என்ன கண்டறிந்தீர்கள்?",
      "எண்ணெய் பட்ட பீட்சா பெட்டியை மறுசுழற்சி செய்யலாமா?",
      "பழைய பேட்டரிகளை எங்கே போடுவது?",
      "உணவுக் கறை உள்ள பாட்டிலை எப்படி சுத்தம் செய்வது?",
    ],
  },
};

function t(key) {
  return (I18N[state.lang] && I18N[state.lang][key]) || I18N.en[key] || key;
}

function apiHeaders(extra = {}) {
  const h = { ...extra };
  if (state.sessionApiKey) h["X-Gemini-Key"] = state.sessionApiKey;
  return h;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ==================== Language & Mode ====================
function applyLanguage() {
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (I18N[state.lang][key]) el.textContent = I18N[state.lang][key];
  });
  document.getElementById("chatInput").placeholder = t("chatPlaceholder");
  document.getElementById("langEn").classList.toggle("active", state.lang === "en");
  document.getElementById("langTa").classList.toggle("active", state.lang === "ta");
  renderQuickChips();
  if (state.lastResult) renderResult(state.lastResult);
  if (document.getElementById("tab-guide").classList.contains("active")) loadGuide();
}

function renderQuickChips() {
  const wrap = document.getElementById("quickChips");
  wrap.innerHTML = "";
  t("quickPrompts").forEach((prompt) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip";
    btn.textContent = prompt;
    btn.onclick = () => sendChat(prompt);
    wrap.appendChild(btn);
  });
}

// ==================== Health & API Status ====================
async function refreshHealth() {
  try {
    const r = await fetch("/api/health", { headers: apiHeaders() });
    const data = await r.json();
    state.envFilePath = data.env_file_path || ".env";
    document.getElementById("envPathDisplay").textContent = state.envFilePath;
    const dot = document.getElementById("apiDot");
    const txt = document.getElementById("apiPillText");
    if (data.gemini_configured) {
      dot.classList.add("online");
      txt.textContent = `Gemini Active`;
    } else {
      dot.classList.remove("online");
      txt.textContent = `Local AI (Add Key)`;
    }
    return data;
  } catch (e) {
    document.getElementById("apiPillText").textContent = "Server Offline";
    return null;
  }
}

// ==================== Samples ====================
async function loadSamples() {
  try {
    const r = await fetch("/api/samples");
    const data = await r.json();
    const strip = document.getElementById("samplesStrip");
    strip.innerHTML = "";
    if (!data.samples || !data.samples.length) {
      strip.innerHTML = `<span class="muted small">Dataset preparation pending…</span>`;
      return;
    }
    data.samples.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-chip";
      const badge = s.has_biodegradable ? `<div class="sample-chip-tag">Food + Mix</div>` : `<div>Multi-object</div>`;
      btn.innerHTML = `
        <img src="${s.url}" alt="${escapeHtml(s.filename)}" loading="lazy" />
        <div class="sample-chip-cap">
          ${badge}
          <div>${s.num_boxes} boxes • ${escapeHtml(s.classes.slice(0, 2).join(", "))}</div>
        </div>`;
      btn.onclick = () => analyzeSample(s.filename);
      strip.appendChild(btn);
    });
  } catch (e) {
    console.error("samples error", e);
  }
}

// ==================== File Upload & Camera ====================
function setupUploadAndCamera() {
  const dz = document.getElementById("dropZone");
  const fi = document.getElementById("fileInput");
  const ab = document.getElementById("analyzeBtn");

  dz.onclick = () => fi.click();
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("dragover"); };
  dz.ondragleave = () => dz.classList.remove("dragover");
  dz.ondrop = (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) setSelectedFile(e.dataTransfer.files[0]);
  };
  fi.onchange = () => {
    if (fi.files && fi.files[0]) setSelectedFile(fi.files[0]);
  };
  ab.onclick = () => {
    if (state.selectedFile) analyzeUploadedFile(state.selectedFile);
  };

  const slider = document.getElementById("confSlider");
  const val = document.getElementById("confValue");
  slider.oninput = () => { val.textContent = Number(slider.value).toFixed(2); };

  // Camera
  document.getElementById("cameraToggleBtn").onclick = async () => {
    const box = document.getElementById("cameraBox");
    const video = document.getElementById("cameraVideo");
    try {
      state.mediaStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
      video.srcObject = state.mediaStream;
      box.classList.remove("hidden");
    } catch (e) {
      alert("Camera permission unavailable. Please upload an image instead.");
    }
  };
  document.getElementById("closeCameraBtn").onclick = stopCamera;
  document.getElementById("captureBtn").onclick = () => {
    const video = document.getElementById("cameraVideo");
    if (!video.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const f = new File([blob], "camera_capture.jpg", { type: "image/jpeg" });
      stopCamera();
      setSelectedFile(f);
      analyzeUploadedFile(f);
    }, "image/jpeg", 0.9);
  };
}

function stopCamera() {
  if (state.mediaStream) {
    state.mediaStream.getTracks().forEach((tr) => tr.stop());
    state.mediaStream = null;
  }
  document.getElementById("cameraBox").classList.add("hidden");
}

function setSelectedFile(file) {
  state.selectedFile = file;
  document.getElementById("analyzeBtn").disabled = false;
  const dz = document.getElementById("dropZone");
  const url = URL.createObjectURL(file);
  dz.innerHTML = `
    <img src="${url}" class="drop-preview" alt="Selected waste preview" />
    <div class="drop-title mt-8">${escapeHtml(file.name)}</div>
    <div class="drop-sub">${(file.size / 1024).toFixed(1)} KB • Click to change image</div>`;
}

// ==================== Analysis API Calls ====================
async function analyzeUploadedFile(file) {
  const loading = document.getElementById("loadingCard");
  const resArea = document.getElementById("resultsArea");
  loading.classList.remove("hidden");
  resArea.classList.add("hidden");

  const fd = new FormData();
  fd.append("file", file);
  fd.append("mode", state.mode);
  fd.append("language", state.lang);
  fd.append("confidence", document.getElementById("confSlider").value);
  fd.append("use_gemini", document.getElementById("useGeminiToggle").checked ? "true" : "false");

  try {
    const r = await fetch("/api/analyze", { method: "POST", body: fd, headers: apiHeaders() });
    if (!r.ok) {
      const err = await r.json().catch(() => ({ detail: r.statusText }));
      throw new Error(err.detail || "Analysis failed");
    }
    const data = await r.json();
    state.lastResult = data;
    renderResult(data);
  } catch (e) {
    alert("Error analyzing image: " + e.message);
  } finally {
    loading.classList.add("hidden");
  }
}

async function analyzeSample(sampleName) {
  const loading = document.getElementById("loadingCard");
  const resArea = document.getElementById("resultsArea");
  loading.classList.remove("hidden");
  resArea.classList.add("hidden");

  const conf = document.getElementById("confSlider").value;
  const useG = document.getElementById("useGeminiToggle").checked ? "true" : "false";
  try {
    const r = await fetch(
      `/api/analyze-sample/${encodeURIComponent(sampleName)}?mode=${state.mode}&language=${state.lang}&confidence=${conf}&use_gemini=${useG}`,
      { method: "POST", headers: apiHeaders() }
    );
    if (!r.ok) throw new Error("Sample analysis failed");
    const data = await r.json();
    state.lastResult = data;
    renderResult(data);
  } catch (e) {
    alert("Error: " + e.message);
  } finally {
    loading.classList.add("hidden");
  }
}

// ==================== Render Detection Results ====================
function renderResult(data) {
  const resArea = document.getElementById("resultsArea");
  resArea.classList.remove("hidden");
  const isTa = state.lang === "ta";

  document.getElementById("engineBadge").textContent = `Engine: ${data.engine_used}`;
  const summaryText = isTa ? data.summary_ta : data.summary_en;
  document.getElementById("resultSummary").textContent = summaryText;

  // Contamination Banner
  const banner = document.getElementById("contamBanner");
  const hasAlert = data.has_food_contamination_alert;
  banner.classList.toggle("hidden", !hasAlert);
  if (hasAlert) {
    document.getElementById("contamBannerTitle").textContent = t("contamBannerTitle");
    const desc = data.contaminated_count > 0
      ? (isTa
          ? `${data.contaminated_count} மறுசுழற்சிப் பொருட்களில் உணவு/எண்ணெய் கலப்பு கண்டறியப்பட்டது. நீல (உலர்) தொட்டியில் போடும் முன் நன்கு கழுவி உலர்த்தவும் அல்லது எண்ணெய் பட்ட காகிதம்/அட்டையைப் பிரித்துப் பச்சைத் தொட்டியில் போடவும்.`
          : `${data.contaminated_count} recyclable item(s) show food/organic contamination cues or proximity to food waste. Rinse & dry plastic/metal/glass before the Blue bin; tear away greasy paper/cardboard sections for the Green bin.`)
      : (isTa
          ? `இதே படத்தில் உணவுக் கழிவும் மறுசுழற்சிப் பொருட்களும் ஒன்றாக உள்ளன. அவற்றை ஒரே பையில் கலக்காமல் தனித்தனி தொட்டிகளில் போடவும்; ஈரம் பட்டிருப்பின் சுத்தம் செய்யவும்.`
          : `Food/organic waste and recyclable items appear together in this scene. Keep them separated — never drop wet food scraps into the Blue recycling bin.`);
    document.getElementById("contamBannerDesc").textContent = desc;
    document.getElementById("speakAlertBtn").onclick = () => speakText(desc, state.lang);
  }

  document.getElementById("speakSummaryBtn").onclick = () => speakText(summaryText, state.lang);

  // Annotated Image
  const imgEl = document.getElementById("annotatedImg");
  imgEl.src = data.annotated_image || "";

  // Bin Groups
  const bgList = document.getElementById("binGroupsList");
  bgList.innerHTML = "";
  (data.bin_groups || []).forEach((bg) => {
    const div = document.createElement("div");
    div.className = "bin-group-box";
    div.style.borderLeftColor = bg.color_hex;
    const itemLabels = bg.items.map((it) => {
      const name = isTa ? it.label_ta : it.label_en;
      return `#${it.id} ${name}${it.contaminated ? " ⚠️" : ""}`;
    }).join(", ");
    div.innerHTML = `
      <div class="bin-group-title" style="color:${bg.color_hex}">${escapeHtml(isTa ? bg.bin_ta : bg.bin_en)}</div>
      <div class="bin-group-items">${escapeHtml(itemLabels)}</div>`;
    bgList.appendChild(div);
  });

  document.getElementById("resWeight").textContent = `${data.approx_total_weight_kg ?? 0} kg`;
  document.getElementById("resCo2").textContent = `${data.approx_total_co2e_saved_kg ?? 0} kg`;

  // Gemini Vision Enrichment Card
  const gCard = document.getElementById("geminiCard");
  const g = data.gemini_analysis;
  if (g && !g.error) {
    const refined = (g.missed_or_refined_items || []).map((ri) => `
      <li><strong>${escapeHtml(isTa ? ri.item_ta : ri.item_en)}</strong> (${escapeHtml(ri.bin_color)}${ri.needs_cleaning ? " • Clean first" : ""}) — ${escapeHtml(isTa ? ri.action_ta : ri.action_en)}</li>
    `).join("");
    gCard.innerHTML = `
      <div class="gemini-head">
        <h3>✨ Gemini Vision Deep Inspection</h3>
        <span class="gemini-pill">${escapeHtml(g.model || "Gemini")}</span>
      </div>
      <p>${escapeHtml(isTa ? g.scene_summary_ta : g.scene_summary_en)}</p>
      <div class="item-alert mt-8"><strong>${isTa ? "உணவுக் கறை ஆய்வு:" : "Contamination Check:"}</strong> ${escapeHtml(isTa ? g.contamination_explanation_ta : g.contamination_explanation_en)}</div>
      ${refined ? `<ul class="item-steps mt-8">${refined}</ul>` : ""}
      ${(g.upcycle_or_reduce_tip_en || g.upcycle_or_reduce_tip_ta) ? `<div class="item-tip mt-8">💡 ${escapeHtml(isTa ? g.upcycle_or_reduce_tip_ta : g.upcycle_or_reduce_tip_en)}</div>` : ""}
    `;
  } else if (g && g.error) {
    gCard.innerHTML = `
      <div class="gemini-head"><h3>✨ Gemini Vision</h3><span class="gemini-pill">Error</span></div>
      <p class="muted small">Local detection succeeded, but Gemini call returned: ${escapeHtml(g.error)}</p>`;
  } else {
    gCard.innerHTML = `
      <div class="gemini-head">
        <h3>✨ ${isTa ? "மேம்பட்ட Gemini Vision ஆய்வு (விருப்பத்தேர்வு)" : "Optional Gemini Vision Deep Check"}</h3>
        <span class="gemini-pill">${isTa ? "API விசை சேர்க்கப்படவில்லை" : "Local Mode Active"}</span>
      </div>
      <p class="muted small">${isTa
        ? `உங்கள் <code>.env</code> கோப்பில் <code>GEMINI_API_KEY</code> சேர்த்தால், எண்ணெய் கறை, நுணுக்கமான உணவுத் துகள்கள், மற்றும் முழு தமிழ் AI உரையாடல் தானாக இயங்கும்.`
        : `Add your <code>GEMINI_API_KEY</code> in <code>${escapeHtml(state.envFilePath || ".env")}</code> (or click "Local AI" top-right) to unlock subtle grease/residue vision verification and full conversational Tamil & English AI.`}</p>`;
  }

  // Detected Item Cards
  const grid = document.getElementById("itemsGrid");
  grid.innerHTML = "";
  (data.items || []).forEach((it) => {
    const card = document.createElement("div");
    card.className = `item-card${it.contaminated ? " contaminated" : ""}`;
    const label = isTa ? it.label_ta : it.label_en;
    const binLabel = isTa ? it.bin_short_ta : it.bin_short_en;
    const steps = (isTa ? it.what_to_do_ta : it.what_to_do_en) || [];
    const tip = isTa ? it.mode_tip_ta : it.mode_tip_en;
    const upcycle = isTa ? it.upcycle_ta : it.upcycle_en;
    const alert = isTa ? it.contamination_alert_ta : it.contamination_alert_en;
    const reasons = (isTa ? it.contamination_reasons_ta : it.contamination_reasons_en) || [];
    const foodPct = it.food_crop_probability != null ? Math.round(it.food_crop_probability * 100) : null;
    const fillCol = foodPct >= 65 ? "#f59e0b" : foodPct >= 40 ? "#38bdf8" : "#10b981";

    card.innerHTML = `
      <div class="item-card-top">
        <div>
          <div class="item-title">#${it.id} ${escapeHtml(label)}</div>
          <span class="bin-tag" style="background:${it.bin_color_hex}">${escapeHtml(binLabel)}</span>
          ${it.contaminated ? `<span class="badge badge-contam">⚠️ ${isTa ? "கழுவவும்" : "Clean First"}</span>` : ""}
        </div>
        <button class="btn btn-ghost btn-xs speak-item-btn" title="Speak guidance">🔊</button>
      </div>
      <div class="item-meta">Confidence: <strong>${Math.round(it.confidence * 100)}%</strong> • ${escapeHtml(it.source_model)}</div>
      ${foodPct != null ? `
        <div class="prob-bar-wrap">
          <div class="prob-bar-label">
            <span>${isTa ? "உணவு/ஈரக் கழிவு சாத்தியக்கூறு" : "Food/Organic visual score"}</span>
            <strong>${foodPct}%</strong>
          </div>
          <div class="prob-bar"><div class="prob-fill" style="width:${foodPct}%;background:${fillCol}"></div></div>
        </div>` : ""}
      ${alert ? `<div class="item-alert"><strong>${escapeHtml(alert)}</strong>${reasons.length ? `<div class="small mt-8">• ${reasons.map(escapeHtml).join("<br>• ")}</div>` : ""}</div>` : ""}
      <ul class="item-steps">${steps.map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ul>
      <div class="item-tip"><strong>${state.mode === "institution" ? (isTa ? "நிறுவன குறிப்பு:" : "Institution Tip:") : (isTa ? "வீட்டு குறிப்பு:" : "Household Tip:")}</strong> ${escapeHtml(tip)}</div>
      <div class="small muted">♻️ <strong>${isTa ? "மறுபயன்பாடு:" : "Upcycle:"}</strong> ${escapeHtml(upcycle)}</div>
    `;
    const speakTextStr = `${label}. ${binLabel}. ${alert ? alert + " " : ""}${steps[0] || ""}`;
    card.querySelector(".speak-item-btn").onclick = () => speakText(speakTextStr, state.lang);
    grid.appendChild(card);
  });

  // Automatically read a short alert aloud if auto-voice is on and food contamination is found
  if (hasAlert && document.getElementById("autoSpeakToggle").checked && data.items.length > 0) {
    speakText(isTa ? data.summary_ta : data.summary_en, state.lang);
  }
}

// ==================== Bilingual Voice Assistant ====================
function appendMessage(role, text, meta = "", langForSpeak = state.lang) {
  const box = document.getElementById("chatMessages");
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.innerHTML = `
    <div>${escapeHtml(text)}</div>
    ${role === "bot" ? `
      <div class="msg-meta">
        <span>${escapeHtml(meta)}</span>
        <button type="button" class="speak-inline">🔊 ${langForSpeak === "ta" ? "கேள்" : "Play"}</button>
      </div>` : ""}`;
  if (role === "bot") {
    div.querySelector(".speak-inline").onclick = () => speakText(text, langForSpeak);
  }
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

async function sendChat(msgText) {
  const text = (msgText || "").trim();
  if (!text) return;
  appendMessage("user", text);
  document.getElementById("chatInput").value = "";

  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: apiHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        message: text,
        language: state.lang,
        mode: state.mode,
        scan_context: state.lastResult ? { items: state.lastResult.items } : null,
      }),
    });
    const data = await r.json();
    appendMessage("bot", data.reply, data.source || "assistant", data.language || state.lang);
    if (document.getElementById("autoSpeakToggle").checked) {
      speakText(data.reply, data.language || state.lang);
    }
  } catch (e) {
    appendMessage("bot", "Could not reach assistant backend. Please check the server.", "error");
  }
}

// Neural TTS via /api/tts with automatic fallback to browser speechSynthesis
async function speakText(text, lang = state.lang) {
  stopSpeaking();
  const stopBtn = document.getElementById("stopAudioBtn");
  const audioEl = document.getElementById("ttsAudio");
  try {
    const r = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, language: lang }),
    });
    if (!r.ok) throw new Error("TTS fallback");
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    audioEl.src = url;
    stopBtn.classList.remove("hidden");
    audioEl.onended = () => {
      stopBtn.classList.add("hidden");
      URL.revokeObjectURL(url);
    };
    await audioEl.play();
  } catch (e) {
    // Graceful browser Web Speech API fallback
    if ("speechSynthesis" in window) {
      const utt = new SpeechSynthesisUtterance(text);
      utt.lang = lang === "ta" ? "ta-IN" : "en-IN";
      stopBtn.classList.remove("hidden");
      utt.onend = () => stopBtn.classList.add("hidden");
      window.speechSynthesis.speak(utt);
    }
  }
}

function stopSpeaking() {
  const audioEl = document.getElementById("ttsAudio");
  audioEl.pause();
  audioEl.currentTime = 0;
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  document.getElementById("stopAudioBtn").classList.add("hidden");
}

function setupVoice() {
  const micBtn = document.getElementById("micBtn");
  const statusEl = document.getElementById("micStatus");
  document.getElementById("stopAudioBtn").onclick = stopSpeaking;

  document.getElementById("chatForm").onsubmit = (e) => {
    e.preventDefault();
    sendChat(document.getElementById("chatInput").value);
  };

  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    statusEl.textContent = "Voice mic requires Chrome/Edge. You can still type & hear replies!";
    micBtn.disabled = true;
    return;
  }

  micBtn.onclick = () => {
    if (state.isListening && state.recognition) {
      state.recognition.stop();
      return;
    }
    const rec = new SpeechRec();
    rec.lang = state.lang === "ta" ? "ta-IN" : "en-IN";
    rec.interimResults = false;
    rec.maxAlternatives = 1;
    state.recognition = rec;

    rec.onstart = () => {
      state.isListening = true;
      micBtn.classList.add("listening");
      statusEl.textContent = t("micListening");
    };
    rec.onresult = (ev) => {
      const transcript = ev.results[0][0].transcript;
      sendChat(transcript);
    };
    rec.onerror = (ev) => {
      statusEl.textContent = `Mic note: ${ev.error}. Try typing or check mic permissions.`;
    };
    rec.onend = () => {
      state.isListening = false;
      micBtn.classList.remove("listening");
      statusEl.textContent = t("micReady");
    };
    rec.start();
  };

  // Welcome message
  appendMessage(
    "bot",
    "Hello! Upload a waste photo or tap the mic and ask me in English or Tamil (தமிழ்) about recycling, disposal bins, or food contamination!",
    "EcoSort AI Ready",
    "en"
  );
}

// ==================== Analytics Dashboard ====================
async function loadAnalytics() {
  const [aRes, hRes] = await Promise.all([fetch("/api/analytics"), fetch("/api/history?limit=25")]);
  const a = await aRes.json();
  const h = await hRes.json();

  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi-card"><div class="muted small">Total Scans</div><div class="kpi-val">${a.total_scans}</div></div>
    <div class="kpi-card"><div class="muted small">Items Segregated</div><div class="kpi-val blue">${a.total_items}</div></div>
    <div class="kpi-card"><div class="muted small">Diversion Potential</div><div class="kpi-val green">${a.diversion_potential_pct}%</div></div>
    <div class="kpi-card"><div class="muted small">Contamination Rate</div><div class="kpi-val amber">${a.contamination_rate_pct}%</div></div>
    <div class="kpi-card"><div class="muted small">Hazardous / E-Waste</div><div class="kpi-val red">${a.hazardous_items}</div></div>
    <div class="kpi-card"><div class="muted small">Est. CO₂e Saved*</div><div class="kpi-val green">${a.approx_total_co2e_saved_kg} kg</div></div>
  `;

  renderBarChart("catChartBars", a.category_counts);
  renderBarChart("binChartBars", a.bin_counts);

  const tbody = document.getElementById("historyTableBody");
  if (!h.scans || !h.scans.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="muted">No scans yet. Analyze an image in the Smart Scanner tab to populate your real audit log!</td></tr>`;
  } else {
    tbody.innerHTML = h.scans.map((s) => `
      <tr>
        <td>#${s.id}</td>
        <td>${escapeHtml(s.created_at.replace("T", " ").slice(0, 19))}</td>
        <td>${escapeHtml(s.filename)}</td>
        <td>${escapeHtml(s.mode)}</td>
        <td><strong>${s.total_items}</strong></td>
        <td>${s.recyclable_items}</td>
        <td>${s.organic_items}</td>
        <td>${s.contaminated_items > 0 ? `<span class="badge badge-contam">⚠️ ${s.contaminated_items}</span>` : "0"}</td>
        <td class="small muted">${escapeHtml(s.engine_used)}</td>
      </tr>`).join("");
  }
  document.getElementById("analyticsDisclaimer").textContent = a.disclaimer || "";
}

function renderBarChart(containerId, obj) {
  const wrap = document.getElementById(containerId);
  const entries = Object.entries(obj || {}).sort((x, y) => y[1] - x[1]);
  if (!entries.length) {
    wrap.innerHTML = `<div class="muted small">Scan an image to view real counts.</div>`;
    return;
  }
  const maxVal = Math.max(...entries.map((e) => e[1]), 1);
  wrap.innerHTML = entries.map(([k, v]) => `
    <div class="bar-row">
      <div class="muted">${escapeHtml(k)}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${(v / maxVal) * 100}%"></div></div>
      <strong>${v}</strong>
    </div>`).join("");
}

// ==================== Dataset & Models Transparency ====================
async function loadModelInfo() {
  const r = await fetch("/api/model-info");
  const info = await r.json();
  const ds = info.dataset || {};
  const m = info.metrics || {};

  const dsCard = document.getElementById("datasetInfoCard");
  if (ds.raw_full_dataset) {
    const raw = ds.raw_full_dataset;
    dsCard.innerHTML = `
      <h3>📦 ${escapeHtml(ds.dataset_name)}</h3>
      <p class="muted small mt-8">License: <strong>${escapeHtml(ds.license)}</strong> • Source: <a href="${escapeHtml(ds.source_url)}" target="_blank" rel="noopener" style="color:#7dd3fc">${escapeHtml(ds.source_url)}</a></p>
      <div class="metric-row">
        <div class="metric-box"><div class="mv">${raw.total_images.toLocaleString()}</div><div class="ml">Total Real Images</div></div>
        <div class="metric-box"><div class="mv">${raw.total_annotations.toLocaleString()}</div><div class="ml">Bounding Boxes</div></div>
        <div class="metric-box"><div class="mv">${raw.total_multi_object_images.toLocaleString()}</div><div class="ml">Multi-Object Images</div></div>
        <div class="metric-box"><div class="mv">${raw.total_bio_plus_recyclable_images.toLocaleString()}</div><div class="ml">Food + Recyclable Scenes</div></div>
        <div class="metric-box"><div class="mv">${(ds.classes || []).length}</div><div class="ml">Core Classes</div></div>
      </div>
    `;
  } else {
    dsCard.innerHTML = `<p class="muted">Dataset summary not generated yet. Run <code>scripts/01_prepare_dataset.py</code>.</p>`;
  }

  const mGrid = document.getElementById("modelMetricsGrid");
  const cards = [];
  if (m.contamination_classifier) {
    const c = m.contamination_classifier;
    const tm = c.test_metrics || {};
    cards.push(`
      <div class="card">
        <h3>🧪 Food / Organic Contamination Classifier</h3>
        <p class="muted small mt-8">${escapeHtml(c.architecture)} • Test set: ${c.test_samples} real object crops • Trained in ${c.training_seconds}s</p>
        <div class="metric-row">
          <div class="metric-box"><div class="mv">${(tm.accuracy * 100).toFixed(1)}%</div><div class="ml">Test Accuracy</div></div>
          <div class="metric-box"><div class="mv">${(tm.f1_food * 100).toFixed(1)}%</div><div class="ml">Food F1</div></div>
          <div class="metric-box"><div class="mv">${(tm.precision_food * 100).toFixed(1)}%</div><div class="ml">Precision</div></div>
          <div class="metric-box"><div class="mv">${(tm.recall_food * 100).toFixed(1)}%</div><div class="ml">Recall</div></div>
          <div class="metric-box"><div class="mv">${(tm.roc_auc * 100).toFixed(1)}%</div><div class="ml">ROC-AUC</div></div>
        </div>
      </div>`);
  }
  if (m.yolo_detector) {
    const y = m.yolo_detector;
    const ym = y.test_metrics || {};
    cards.push(`
      <div class="card">
        <h3>🎯 Multi-Object Waste Detector (YOLOv8m-12cls + CPU Baseline)</h3>
        <p class="muted small mt-8">Production inference uses <strong>YOLOv8m-12cls</strong> (25.3M params, A100-trained, CC BY 4.0) covering 12 classes including battery e-waste, biological waste, clothes, shoes & glass colors.</p>
        <p class="muted small mt-8">Below: real held-out test metrics from our reproducible <strong>3-epoch CPU-only YOLOv8n baseline</strong> (${y.epochs} epochs @ ${y.imgsz}px, ${y.training_seconds}s — GPU-ready script in <code>scripts/03_train_yolo.py</code>; disabled by default during live inference to keep predictions clean):</p>
        <div class="metric-row">
          <div class="metric-box"><div class="mv">${(ym.mAP50 * 100).toFixed(1)}%</div><div class="ml">Baseline mAP@50</div></div>
          <div class="metric-box"><div class="mv">${(ym.mAP50_95 * 100).toFixed(1)}%</div><div class="ml">mAP@50-95</div></div>
          <div class="metric-box"><div class="mv">${(ym.precision * 100).toFixed(1)}%</div><div class="ml">Precision</div></div>
          <div class="metric-box"><div class="mv">${(ym.recall * 100).toFixed(1)}%</div><div class="ml">Recall</div></div>
        </div>
        <p class="muted small mt-12">Scale to <code>epochs=50, imgsz=640, device=0</code> on a GPU/Colab for high-mAP custom fine-tuning.</p>
      </div>`);
  }
  mGrid.innerHTML = cards.join("") || `<div class="card muted">Training metrics will appear here once training scripts finish.</div>`;

  const gallery = document.getElementById("plotsGallery");
  const niceTitles = {
    "dataset_eda.png": "Dataset Distribution & Food-Recyclable Co-occurrence (Real EDA)",
    "contamination_cls_eval.png": "MobileNetV3-Small Contamination Classifier — Loss, Accuracy & Test Confusion Matrix",
    "yolo_train_results.svg": "YOLOv8n 3-Epoch CPU Baseline — Training Curves (SVG)",
    "yolo_test_confusion_matrix_normalized.svg": "YOLOv8n Baseline — Test Normalized Confusion Matrix (SVG)",
    "yolo_test_BoxPR_curve.svg": "YOLOv8n Baseline — Test Precision-Recall Curve (SVG)",
    "yolo_train_results.png": "YOLOv8n Fine-Tuning Curves (Real Training Run)",
    "yolo_test_confusion_matrix_normalized.png": "YOLOv8n Test Set Normalized Confusion Matrix",
    "yolo_test_BoxPR_curve.png": "YOLOv8n Test Set Precision-Recall Curve",
  };
  gallery.innerHTML = (info.plots || []).map((p) => `
    <div class="card plot-card">
      <h3>${escapeHtml(niceTitles[p.name] || p.name)}</h3>
      <img src="${p.url}" alt="${escapeHtml(p.name)}" loading="lazy" />
    </div>`).join("");
}

// ==================== Bin Guide ====================
async function loadGuide() {
  const r = await fetch("/api/guide");
  const data = await r.json();
  const isTa = state.lang === "ta";
  document.getElementById("binsLegendGrid").innerHTML = Object.values(data.bins).map((b) => `
    <div class="bin-legend-card" style="border-top-color:${b.color_hex}">
      <strong style="color:${b.color_hex}">${escapeHtml(isTa ? b.bin_ta : b.bin_en)}</strong>
      <div class="muted small mt-8">${escapeHtml(isTa ? b.short_en : b.short_ta)}</div>
    </div>`).join("");

  document.getElementById("guideItemsGrid").innerHTML = Object.values(data.items).map((it) => {
    const b = data.bins[it.bin];
    const steps = isTa ? it.what_to_do_ta : it.what_to_do_en;
    return `
      <div class="item-card">
        <div>
          <div class="item-title">${escapeHtml(isTa ? it.label_ta : it.label_en)}</div>
          <span class="bin-tag" style="background:${b.color_hex}">${escapeHtml(isTa ? b.short_ta : b.short_en)}</span>
        </div>
        <ul class="item-steps">${steps.slice(0, 3).map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ul>
        <div class="small muted">♻️ ${escapeHtml(isTa ? it.upcycle_ta : it.upcycle_en)}</div>
      </div>`;
  }).join("");
}

// ==================== Tabs, Mode, Modal Init ====================
function init() {
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "analytics") loadAnalytics();
      if (btn.dataset.tab === "models") loadModelInfo();
      if (btn.dataset.tab === "guide") loadGuide();
    };
  });

  // Mode toggle
  document.getElementById("modeHousehold").onclick = () => {
    state.mode = "household";
    document.getElementById("modeHousehold").classList.add("active");
    document.getElementById("modeInstitution").classList.remove("active");
  };
  document.getElementById("modeInstitution").onclick = () => {
    state.mode = "institution";
    document.getElementById("modeInstitution").classList.add("active");
    document.getElementById("modeHousehold").classList.remove("active");
  };

  // Language toggle
  document.getElementById("langEn").onclick = () => { state.lang = "en"; applyLanguage(); };
  document.getElementById("langTa").onclick = () => { state.lang = "ta"; applyLanguage(); };
  document.getElementById("refreshDashBtn").onclick = loadAnalytics;

  // Settings Modal
  const modal = document.getElementById("settingsModal");
  document.getElementById("settingsBtn").onclick = () => {
    document.getElementById("sessionKeyInput").value = state.sessionApiKey;
    document.getElementById("apiTestStatus").textContent = "";
    modal.classList.remove("hidden");
  };
  document.getElementById("closeModalBtn").onclick = () => modal.classList.add("hidden");
  document.getElementById("modalBackdrop").onclick = () => modal.classList.add("hidden");
  document.getElementById("saveSessionKeyBtn").onclick = async () => {
    state.sessionApiKey = document.getElementById("sessionKeyInput").value.trim();
    if (state.sessionApiKey) localStorage.setItem("ecosort_session_gemini_key", state.sessionApiKey);
    else localStorage.removeItem("ecosort_session_gemini_key");
    const h = await refreshHealth();
    document.getElementById("apiTestStatus").textContent = h && h.gemini_configured
      ? "✅ Key detected! Gemini Vision & bilingual AI chat are now active for this session."
      : "ℹ️ No valid key set. Running in 100% Local Offline AI mode.";
  };
  document.getElementById("clearSessionKeyBtn").onclick = async () => {
    state.sessionApiKey = "";
    localStorage.removeItem("ecosort_session_gemini_key");
    document.getElementById("sessionKeyInput").value = "";
    await refreshHealth();
    document.getElementById("apiTestStatus").textContent = "Cleared session key.";
  };

  setupUploadAndCamera();
  setupVoice();
  applyLanguage();
  refreshHealth();
  loadSamples();
}

document.addEventListener("DOMContentLoaded", init);
