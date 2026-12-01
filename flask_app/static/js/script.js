document.addEventListener("DOMContentLoaded", () => {
  const valuationForm = document.getElementById("valuationForm");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const loaderStatusText = document.getElementById("loaderStatusText");
  const resultCard = document.getElementById("resultCard");
  const priceDisplay = document.getElementById("priceDisplay");
  const rangeDisplay = document.getElementById("rangeDisplay");

  // Dynamic status text rotater for loader
  const statusMessages = [
    "Analyzing engine specs...",
    "Evaluating market trends...",
    "Computing mileage depreciation...",
    "Finalizing target valuation..."
  ];
  let statusInterval;

  // Initialize Dynamic Form Options from API
  fetchOptions();

  async function fetchOptions() {
    try {
      const res = await fetch('/get_options');
      if (!res.ok) return;
      const data = await res.json();
      
      populateSelect('brand', data.brands);
      populateSelect('fuel_type', data.fuel_types);
      populateSelect('transmission', data.transmissions);
      
      // Update models live on Brand change
      document.getElementById('brand').addEventListener('change', (e) => {
        const selectedBrand = e.target.value;
        populateSelect('model', data.brand_model_map[selectedBrand] || []);
      });
      
      if (data.brands.length > 0) {
        populateSelect('model', data.brand_model_map[data.brands[0]] || []);
      }
    } catch (err) {
      console.error("Failed to load select options:", err);
    }
  }

  function populateSelect(id, options) {
    const el = document.getElementById(id);
    el.innerHTML = options.map(opt => `<option value="${opt}">${opt}</option>`).join('');
  }

  // Handle Form Submission
  valuationForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    
    // 1. Trigger Loader Modal
    showLoader();

    const formData = new FormData(valuationForm);
    const payload = Object.fromEntries(formData.entries());

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      const data = await response.json();
      
      // Small artificial delay to complete loader animation feel
      setTimeout(() => {
        hideLoader();
        
        if (data.predicted_price) {
          updateResults(data, payload);
        } else {
          alert("Valuation failed: " + (data.error || "Unknown error"));
        }
      }, 1200);

    } catch (err) {
      hideLoader();
      alert("Error submitting prediction request.");
    }
  });

  function showLoader() {
    loadingOverlay.classList.add("active");
    let msgIdx = 0;
    loaderStatusText.textContent = statusMessages[0];
    statusInterval = setInterval(() => {
      msgIdx = (msgIdx + 1) % statusMessages.length;
      loaderStatusText.textContent = statusMessages[msgIdx];
    }, 450);
  }

  function hideLoader() {
    loadingOverlay.classList.remove("active");
    clearInterval(statusInterval);
  }

  // Odometer Counter & Reveal Animation
  function updateResults(data, payload) {
    const targetPrice = data.predicted_price;
    const mae = data.mae || 105;
    const lowRange = Math.max(targetPrice - mae, 0);
    const highRange = targetPrice + mae;

    // Reveal Right Card
    resultCard.classList.add("revealed", "pulse-glow");
    setTimeout(() => resultCard.classList.remove("pulse-glow"), 1000);

    // Odometer Count-up effect
    animateCounter(priceDisplay, 0, targetPrice, 1000, true);
    rangeDisplay.textContent = `Estimated range: $${formatNum(lowRange)} – $${formatNum(highRange)}`;

    // Update Summary Details
    document.getElementById("summaryVehicle").textContent = `${payload.Brand} ${payload.Model} (${payload.Year})`;
    document.getElementById("summaryMileage").textContent = `${formatNum(payload.Mileage)} km`;
    document.getElementById("summaryEngine").textContent = `${payload.Engine_Size} L · ${payload.Fuel_Type}`;
    document.getElementById("summaryTransmission").textContent = payload.Transmission;
  }

  function animateCounter(element, start, end, duration, isCurrency = false) {
    const startTime = performance.now();
    function update(currentTime) {
      const elapsed = currentTime - startTime;
      const progress = Math.min(elapsed / duration, 1);
      
      // Ease-out cubic formula for realistic slowing towards end
      const easeProgress = 1 - Math.pow(1 - progress, 3);
      const currentVal = start + (end - start) * easeProgress;
      
      element.textContent = isCurrency ? `$${formatNum(currentVal.toFixed(2))}` : formatNum(Math.round(currentVal));
      
      if (progress < 1) {
        requestAnimationFrame(update);
      }
    }
    requestAnimationFrame(update);
  }

  function formatNum(num) {
    return Number(num).toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: 2 });
  }
});