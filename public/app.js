/* ==========================================================================
   PakVal — Live ML Valuation & Automotive Cockpit Controller (FastAPI Edition)
   Resilient init · Cascading Brand -> Model · GPU translate3d H-Gate
   ========================================================================== */

let bootstrapData = null;
let currentMetric = "RMSE";
let lastDisplayedPrice = 0;
let predictDebounce = null;
let telemetryBarsVisible = false;
let currentGearCoords = { x: 44, y: 26 };
let gearShiftTimers = [];

const $ = (id) => document.getElementById(id);

function formatPKR(val) {
  return "PKR " + Math.round(Number(val)).toLocaleString("en-US");
}

function formatLacsShort(val) {
  const n = Number(val);
  if (n >= 10_000_000) return `${(n / 10_000_000).toFixed(2)}Cr`;
  if (n >= 100_000) return `${(n / 100_000).toFixed(2)}L`;
  return `${Math.round(n).toLocaleString("en-US")}`;
}

function formatSearchType(searchType, folds) {
  const label = searchType === "grid" ? "Grid search" : "Randomized";
  return `${label} (${folds}-fold)`;
}

function animateNumber(el, from, to, duration = 340) {
  if (!el) return;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    el.textContent = formatPKR(to);
    return;
  }
  const start = performance.now();
  function frame(now) {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    const val = from + (to - from) * eased;
    el.textContent = formatPKR(val);
    if (t < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

function populateSelect(id, options, preferred) {
  const select = $(id);
  if (!select) return;
  select.innerHTML = "";
  options.forEach((opt) => {
    const option = document.createElement("option");
    option.value = opt;
    option.textContent = opt;
    select.appendChild(option);
  });
  if (preferred && options.includes(preferred)) {
    select.value = preferred;
  }
}

function syncModelsForBrand(brand, preferredModel = null) {
  if (!bootstrapData) return;
  const map = bootstrapData.brand_models || {};
  const models = map[brand] && map[brand].length
    ? map[brand]
    : (bootstrapData.category_options.model || []);
  const current = preferredModel || $("model").value;
  populateSelect("model", models, models.includes(current) ? current : models[0]);
}

function getFormPayload() {
  return {
    model_year: Number($("model_year").value),
    mileage: Number($("mileage").value),
    engine_cc: Number($("engine_cc").value),
    brand: $("brand").value,
    model: $("model").value,
    fuel_type: $("fuel_type").value,
    transmission: $("transmission").value,
    city: $("city").value,
    body_type: $("body_type").value,
    color: $("color").value,
    assembly: $("assembly").value,
    paint_condition: $("paint_condition").value,
  };
}

function updateOdometerVisual(km) {
  const clamped = Math.max(0, Math.min(300000, Number(km) || 0));
  const ratio = clamped / 300000;
  const arcLen = 264;
  if ($("odometerArc")) {
    $("odometerArc").style.strokeDashoffset = String(arcLen * (1 - ratio));
  }
  const deg = -90 + ratio * 180;
  if ($("odometerNeedle")) {
    $("odometerNeedle").style.transform = `rotate(${deg}deg)`;
  }
  if ($("gaugeKmReadout")) {
    $("gaugeKmReadout").textContent = `${Math.round(clamped).toLocaleString("en-US")} km`;
  }

  const slider = $("mileageSlider");
  if (slider) {
    const sliderVal = Math.max(5000, Math.min(300000, Math.round(clamped / 5000) * 5000));
    slider.value = String(sliderVal);
    const pct = ((sliderVal - 5000) / (300000 - 5000)) * 100;
    slider.style.setProperty("--fill-pct", `${pct.toFixed(1)}%`);
  }
}

function updateStageHeader() {
  const payload = getFormPayload();
  if (!payload.brand || !payload.model) return;
  $("stageYearTag").textContent = String(payload.model_year);
  $("stageCarLabel").textContent = `${payload.brand} ${payload.model} · ${payload.transmission}`;
}

function renderSensitivityCurve(curve, currentMileage) {
  const svg = $("sensitivityChart");
  if (!svg || !curve || !curve.length) return;

  const W = 420;
  const H = 156;
  const pad = { top: 18, right: 16, bottom: 26, left: 46 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const prices = curve.map((d) => d.price_lacs);
  const minP = Math.min(...prices) * 0.92;
  const maxP = Math.max(...prices) * 1.06;
  const rangeP = Math.max(0.5, maxP - minP);

  const pts = curve.map((d, idx) => {
    const x = pad.left + (idx / (curve.length - 1)) * plotW;
    const y = pad.top + plotH - ((d.price_lacs - minP) / rangeP) * plotH;
    return { ...d, x, y };
  });

  const linePath = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
  const areaPath = `${linePath} L ${pts[pts.length - 1].x.toFixed(1)} ${(pad.top + plotH).toFixed(1)} L ${pts[0].x.toFixed(1)} ${(pad.top + plotH).toFixed(1)} Z`;

  let closestIdx = 0;
  let bestDiff = Infinity;
  pts.forEach((p, idx) => {
    const diff = Math.abs(p.mileage - currentMileage);
    if (diff < bestDiff) {
      bestDiff = diff;
      closestIdx = idx;
    }
  });

  const gridLines = [0, 0.5, 1].map((frac) => {
    const y = pad.top + plotH * (1 - frac);
    const val = (minP + rangeP * frac).toFixed(1);
    return `
      <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="rgba(238,240,245,0.07)" stroke-width="1" />
      <text x="${pad.left - 8}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="#788094" font-size="10" font-family="JetBrains Mono, monospace">${val}L</text>
    `;
  }).join("");

  const xLabels = pts.map((p) => `
    <text x="${p.x.toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="#788094" font-size="10" font-family="JetBrains Mono, monospace">${p.label}</text>
  `).join("");

  const dots = pts.map((p, idx) => {
    const isCurrent = idx === closestIdx;
    return `
      <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${isCurrent ? 5 : 3.2}"
        fill="${isCurrent ? "#e11d48" : "#12151c"}"
        stroke="${isCurrent ? "#eef0f5" : "#a3a9b8"}"
        stroke-width="${isCurrent ? 2 : 1.5}" />
    `;
  }).join("");

  svg.innerHTML = `
    <defs>
      <linearGradient id="curveGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#e11d48" stop-opacity="0.22" />
        <stop offset="100%" stop-color="#e11d48" stop-opacity="0.0" />
      </linearGradient>
    </defs>
    ${gridLines}
    <path d="${areaPath}" fill="url(#curveGrad)" />
    <path d="${linePath}" fill="none" stroke="#e11d48" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />
    ${dots}
    ${xLabels}
  `;
}

async function runPrediction() {
  if (!bootstrapData) return;
  const btn = $("predictBtn");
  const btnLabel = btn.querySelector(".btn-label");
  btn.classList.add("is-loading");
  if (btnLabel) btnLabel.textContent = "Calculating…";
  updateStageHeader();

  try {
    const payload = getFormPayload();
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const text = await res.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch {
      throw new Error(`HTTP ${res.status}: non-JSON response`);
    }
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }

    animateNumber($("resultPkr"), lastDisplayedPrice || data.predicted_pkr * 0.85, data.predicted_pkr);
    animateNumber($("stagePrice"), lastDisplayedPrice || data.predicted_pkr * 0.85, data.predicted_pkr);
    lastDisplayedPrice = data.predicted_pkr;

    $("resultUnits").textContent = data.pakistani_units;
    $("resultBand").textContent = `${data.range_low_units} – ${data.range_high_units} (± MAE)`;
    renderSensitivityCurve(data.mileage_curve, payload.mileage);
  } catch (err) {
    $("resultUnits").textContent = "Unavailable";
    $("resultBand").textContent = String(err.message).slice(0, 64);
  } finally {
    btn.classList.remove("is-loading");
    if (btnLabel) btnLabel.textContent = "Calculate market price";
  }
}

function schedulePrediction() {
  clearTimeout(predictDebounce);
  predictDebounce = setTimeout(runPrediction, 140);
}

function renderModelBars(metricKey, animateNow = true) {
  if (!bootstrapData) return;
  const container = $("modelBars");
  const entries = Object.entries(bootstrapData.models).map(([name, info]) => ({
    name,
    isBest: name === bootstrapData.best_model,
    val: info.test_metrics[metricKey],
  }));

  entries.sort((a, b) => (metricKey === "R2" ? b.val - a.val : a.val - b.val));
  const maxVal = Math.max(...entries.map((e) => e.val), 1e-6);

  container.innerHTML = entries
    .map((e) => {
      const ratio = metricKey === "R2" ? Math.max(0.06, e.val) : Math.max(0.1, e.val / maxVal);
      const displayVal = metricKey === "R2" ? e.val.toFixed(4) : formatPKR(e.val);
      return `
        <div class="bar-row ${e.isBest ? "is-best" : ""}">
          <div class="bar-row-head">
            <span class="bar-name">
              ${e.isBest ? '<span class="bar-winner-dot" aria-hidden="true"></span>' : ""}
              ${e.name}
            </span>
            <span class="bar-val mono">${displayVal}</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" data-scale="${ratio.toFixed(4)}"></div>
          </div>
        </div>
      `;
    })
    .join("");

  if (animateNow) {
    requestAnimationFrame(() => {
      container.querySelectorAll(".bar-fill").forEach((bar) => {
        bar.style.transform = `scaleX(${bar.dataset.scale})`;
      });
    });
  }
}

function renderMetricsTable() {
  if (!bootstrapData) return;
  const tbody = $("metricsTableBody");
  const rows = Object.entries(bootstrapData.models).sort(
    (a, b) => a[1].best_cv_rmse - b[1].best_cv_rmse
  );

  tbody.innerHTML = rows
    .map(([name, info]) => {
      const isBest = name === bootstrapData.best_model;
      const tm = info.test_metrics;
      return `
        <tr class="${isBest ? "is-best" : ""}">
          <td>
            <span class="bar-name">
              ${isBest ? '<span class="bar-winner-dot" aria-hidden="true"></span>' : ""}
              ${name}
            </span>
          </td>
          <td class="mono">${formatSearchType(info.search_type, info.cv_folds)}</td>
          <td class="num">${formatPKR(info.best_cv_rmse)}</td>
          <td class="num">${formatPKR(tm.MAE)}</td>
          <td class="num">${formatPKR(tm.RMSE)}</td>
          <td class="num">${tm.R2.toFixed(4)}</td>
        </tr>
      `;
    })
    .join("");
}

function animateArcGauges(bestMetrics, bestCvRmse) {
  const C = 251.3;
  const setArc = (id, fraction) => {
    const el = $(id);
    if (!el) return;
    const clamped = Math.max(0.08, Math.min(0.96, fraction));
    el.style.strokeDashoffset = String(C * (1 - clamped));
  };

  $("kpiR2").textContent = bestMetrics.R2.toFixed(3);
  $("kpiMae").textContent = formatLacsShort(bestMetrics.MAE);
  $("kpiRmse").textContent = formatLacsShort(bestMetrics.RMSE);
  $("kpiCv").textContent = formatLacsShort(bestCvRmse);

  requestAnimationFrame(() => {
    setArc("arcR2", bestMetrics.R2);
    const medianPrice = bootstrapData?.dataset_info?.price_median_pkr || 2120000;
    setArc("arcMae", 1 - Math.min(0.85, bestMetrics.MAE / medianPrice));
    setArc("arcRmse", 1 - Math.min(0.85, bestMetrics.RMSE / (medianPrice * 2.2)));
    setArc("arcCv", 1 - Math.min(0.85, bestCvRmse / (medianPrice * 2.2)));
  });
}

function moveKnobMechanical(targetX, targetY, gearText) {
  const knob = $("gearKnob");
  if (!knob) return;

  gearShiftTimers.forEach(clearTimeout);
  gearShiftTimers = [];

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const neutralY = 58;

  if (reduced || currentGearCoords.x === targetX) {
    knob.style.transform = `translate3d(${targetX}px, ${targetY}px, 0)`;
    knob.textContent = gearText;
    currentGearCoords = { x: targetX, y: targetY };
    return;
  }

  knob.style.transform = `translate3d(${currentGearCoords.x}px, ${neutralY}px, 0)`;
  gearShiftTimers.push(
    setTimeout(() => {
      knob.style.transform = `translate3d(${targetX}px, ${neutralY}px, 0)`;
    }, 95)
  );
  gearShiftTimers.push(
    setTimeout(() => {
      knob.style.transform = `translate3d(${targetX}px, ${targetY}px, 0)`;
      knob.textContent = gearText;
      currentGearCoords = { x: targetX, y: targetY };
    }, 190)
  );
}

function setupGearShifter() {
  const buttons = document.querySelectorAll(".gear-pos");
  const select = $("paint_condition");

  function setActiveButton(btn) {
    buttons.forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-checked", "false");
    });
    btn.classList.add("active");
    btn.setAttribute("aria-checked", "true");
    moveKnobMechanical(Number(btn.dataset.x), Number(btn.dataset.y), btn.dataset.gear);
  }

  function engageGear(btn) {
    setActiveButton(btn);
    const cond = btn.dataset.condition;
    $("shifterReadout").textContent = cond;
    if (select && [...select.options].some((o) => o.value === cond)) {
      select.value = cond;
    }
    schedulePrediction();
  }

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => engageGear(btn));
  });

  if (select) {
    select.addEventListener("change", () => {
      const match = [...buttons].find((b) => b.dataset.condition === select.value);
      if (match) setActiveButton(match);
      $("shifterReadout").textContent = select.value;
      schedulePrediction();
    });
  }
}

function setupTiltStage() {
  const stage = $("tiltStage");
  if (!stage || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const img = stage.querySelector(".stage-car-img");
  if (!img) return;

  stage.addEventListener("mousemove", (e) => {
    const rect = stage.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width - 0.5;
    const y = (e.clientY - rect.top) / rect.height - 0.5;
    img.style.transform = `scale(1.03) rotateY(${(x * 4).toFixed(2)}deg) rotateX(${(-y * 3).toFixed(2)}deg)`;
  });

  stage.addEventListener("mouseleave", () => {
    img.style.transform = "scale(1) rotateY(0deg) rotateX(0deg)";
  });
}

function setupBaseScrollReveals() {
  const revealEls = document.querySelectorAll(".reveal-scroll");
  if (!("IntersectionObserver" in window)) {
    revealEls.forEach((el) => el.classList.add("is-visible"));
    return;
  }
  const revealObs = new IntersectionObserver(
    (entries, obs) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          obs.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.08 }
  );
  revealEls.forEach((el) => revealObs.observe(el));
}

function setupTelemetryObservers(bestMetrics, bestCvRmse) {
  const kpiGrid = $("arcKpiGrid");
  const barsEl = $("modelBars");

  if (!("IntersectionObserver" in window)) {
    animateArcGauges(bestMetrics, bestCvRmse);
    telemetryBarsVisible = true;
    renderModelBars(currentMetric, true);
    return;
  }

  if (kpiGrid) {
    const kpiObs = new IntersectionObserver(
      (entries, obs) => {
        if (entries[0].isIntersecting) {
          animateArcGauges(bestMetrics, bestCvRmse);
          obs.unobserve(kpiGrid);
        }
      },
      { threshold: 0.15 }
    );
    kpiObs.observe(kpiGrid);
  }

  if (barsEl) {
    const barsObs = new IntersectionObserver(
      (entries, obs) => {
        if (entries[0].isIntersecting) {
          telemetryBarsVisible = true;
          barsEl.querySelectorAll(".bar-fill").forEach((bar) => {
            bar.style.transform = `scaleX(${bar.dataset.scale})`;
          });
          obs.unobserve(barsEl);
        }
      },
      { threshold: 0.15 }
    );
    barsObs.observe(barsEl);
  }
}

async function init() {
  // Always wire UI interactions & scroll reveals first so sections never stay hidden
  setupBaseScrollReveals();
  setupGearShifter();
  setupTiltStage();
  updateOdometerVisual($("mileage").value);

  const menuBtn = $("mobileMenuBtn");
  const nav = document.querySelector(".nav-links");
  if (menuBtn && nav) {
    menuBtn.addEventListener("click", () => {
      const open = nav.classList.toggle("is-open");
      menuBtn.setAttribute("aria-expanded", String(open));
    });
  }

  $("predictForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  $("brand").addEventListener("change", () => {
    syncModelsForBrand($("brand").value);
    schedulePrediction();
  });

  $("mileage").addEventListener("input", (e) => {
    updateOdometerVisual(e.target.value);
    schedulePrediction();
  });

  $("mileageSlider").addEventListener("input", (e) => {
    $("mileage").value = e.target.value;
    updateOdometerVisual(e.target.value);
    schedulePrediction();
  });

  ["model", "model_year", "engine_cc", "transmission", "fuel_type", "body_type", "city", "assembly", "color"].forEach((id) => {
    const el = $(id);
    if (el) el.addEventListener("change", schedulePrediction);
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      currentMetric = btn.dataset.metric;
      renderModelBars(currentMetric, telemetryBarsVisible);
    });
  });

  // Load real metrics, metadata, and Brand -> Model map from FastAPI
  try {
    const res = await fetch("/api/bootstrap");
    const text = await res.text();
    if (!res.ok) {
      throw new Error(`Bootstrap HTTP ${res.status}: ${text.slice(0, 120)}`);
    }
    bootstrapData = JSON.parse(text);
  } catch (err) {
    console.error("PakVal bootstrap failed:", err);
    $("resultUnits").textContent = "API Error";
    $("resultBand").textContent = String(err.message).slice(0, 64);
    return;
  }

  const {
    dataset_info,
    numeric_stats,
    numeric_features,
    categorical_features,
    category_options,
    best_model,
    best_metrics,
    best_cv_rmse,
  } = bootstrapData;

  $("heroMeta").textContent = `${dataset_info.cleaned_rows.toLocaleString("en-US")} PakWheels listings · ${best_model} pipeline`;
  $("heroR2").textContent = best_metrics.R2.toFixed(4);
  $("heroMae").textContent = `PKR ${(best_metrics.MAE / 100_000).toFixed(2)} Lac`;
  $("winnerTitle").textContent = best_model;
  $("specFeatureCount").textContent = `${numeric_features.length + categorical_features.length} (${numeric_features.length} num · ${categorical_features.length} cat)`;
  $("footerDataset").textContent = `${dataset_info.csv_path} · ${dataset_info.cleaned_rows.toLocaleString("en-US")} cleaned listings`;

  if (numeric_stats.model_year) {
    $("model_year").min = numeric_stats.model_year.min;
    $("model_year").max = numeric_stats.model_year.max;
    $("model_year").value = Math.min(2019, numeric_stats.model_year.max);
  }
  if (numeric_stats.mileage) {
    $("mileage").min = numeric_stats.mileage.min;
    $("mileage").max = numeric_stats.mileage.max;
    $("mileage").value = 65000;
  }
  if (numeric_stats.engine_cc) {
    $("engine_cc").min = numeric_stats.engine_cc.min;
    $("engine_cc").max = numeric_stats.engine_cc.max;
    $("engine_cc").value = 1500;
  }

  populateSelect("brand", category_options.brand || [], "Toyota");
  syncModelsForBrand($("brand").value, "Corolla");
  populateSelect("fuel_type", category_options.fuel_type || [], "Petrol");
  populateSelect("transmission", category_options.transmission || [], "Automatic");
  populateSelect("city", category_options.city || [], "Lahore");
  populateSelect("body_type", category_options.body_type || [], "Sedan");
  populateSelect("color", category_options.color || [], "White");
  populateSelect("assembly", category_options.assembly || [], "Local");
  populateSelect("paint_condition", category_options.paint_condition || [], "Total Genuine");

  updateOdometerVisual($("mileage").value);
  renderModelBars(currentMetric, false);
  renderMetricsTable();
  setupTelemetryObservers(best_metrics, best_cv_rmse);

  await runPrediction();
}

document.addEventListener("DOMContentLoaded", init);
