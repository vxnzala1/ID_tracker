const sampleCount = document.getElementById("sampleCount");
const profileCount = document.getElementById("profileCount");
const modelStatus = document.getElementById("modelStatus");
const profilesList = document.getElementById("profilesList");

const refreshButton = document.getElementById("refreshButton");
const uploadForm = document.getElementById("uploadForm");
const uploadStatus = document.getElementById("uploadStatus");

const trainButton = document.getElementById("trainButton");
const trainStatus = document.getElementById("trainStatus");

const predictForm = document.getElementById("predictForm");
const predictStatus = document.getElementById("predictStatus");

const formatSelect = document.getElementById("formatSelect");
const profileInput = document.getElementById("profileInput");
const authorInput = document.getElementById("authorInput");
const fileInput = document.getElementById("fileInput");
const predictText = document.getElementById("predictText");
const topKInput = document.getElementById("topKInput");

const setStatus = (el, message, isError = false) => {
  el.textContent = message;
  el.classList.toggle("error", isError);
};

const formatScore = (score) => `${Math.round(score * 1000) / 10}%`;

const fetchJson = async (url, options) => {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    const detail = data.detail || "Error inesperado";
    throw new Error(detail);
  }
  return data;
};

const refreshProfiles = async () => {
  try {
    const [profilesData, modelData] = await Promise.all([
      fetchJson("/api/profiles"),
      fetchJson("/api/model"),
    ]);
    sampleCount.textContent = profilesData.samples;
    profileCount.textContent = profilesData.profiles.length;
    modelStatus.textContent = modelData.trained ? "Entrenado" : "Sin entrenar";

    profilesList.innerHTML = "";
    if (!profilesData.profiles.length) {
      profilesList.innerHTML = "<p class='muted'>Sin perfiles aun.</p>";
      return;
    }

    profilesData.profiles.forEach((profile) => {
      const item = document.createElement("div");
      item.className = "profile-item";
      item.innerHTML = `<span>${profile.profile}</span><span>${profile.count}</span>`;
      profilesList.appendChild(item);
    });
  } catch (error) {
    setStatus(uploadStatus, error.message, true);
  }
};

refreshButton.addEventListener("click", refreshProfiles);

formatSelect.addEventListener("change", () => {
  if (formatSelect.value === "plain") {
    authorInput.value = "";
  }
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  setStatus(uploadStatus, "Subiendo datos...");

  const file = fileInput.files[0];
  if (!file) {
    setStatus(uploadStatus, "Selecciona un archivo .txt", true);
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  formData.append("profile", profileInput.value.trim());
  formData.append("format", formatSelect.value);
  formData.append("author", authorInput.value.trim());

  try {
    const data = await fetchJson("/api/data/upload", {
      method: "POST",
      body: formData,
    });
    setStatus(uploadStatus, `Listo: ${data.inserted} mensajes guardados.`);
    fileInput.value = "";
    await refreshProfiles();
  } catch (error) {
    setStatus(uploadStatus, error.message, true);
  }
});

trainButton.addEventListener("click", async () => {
  setStatus(trainStatus, "Entrenando modelo...");
  try {
    const data = await fetchJson("/api/train", { method: "POST" });
    const metricText = data.metrics
      ? `accuracy: ${data.metrics.accuracy}`
      : "sin metrica (pocos datos)";
    setStatus(
      trainStatus,
      `Listo: ${data.samples} mensajes, ${data.profiles.length} perfiles, ${metricText}.`
    );
    await refreshProfiles();
  } catch (error) {
    setStatus(trainStatus, error.message, true);
  }
});

predictForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  setStatus(predictStatus, "Analizando...");

  const text = predictText.value.trim();
  if (!text) {
    setStatus(predictStatus, "Escribe un texto primero.", true);
    return;
  }

  const topK = Number(topKInput.value) || 3;

  try {
    const data = await fetchJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, top_k: topK }),
    });

    if (!data.results.length) {
      setStatus(predictStatus, "Sin resultados.");
      return;
    }

    const lines = data.results
      .map((result) => `${result.profile}: ${formatScore(result.score)}`)
      .join(" | ");
    setStatus(predictStatus, lines);
  } catch (error) {
    setStatus(predictStatus, error.message, true);
  }
});

refreshProfiles();
