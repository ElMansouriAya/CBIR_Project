(async () => {
  const results = document.getElementById("descriptor-results");
  const status = document.getElementById("descriptor-status");
  status.hidden = false;
  results.setAttribute("aria-busy", "true");

  function showError(message) {
    status.classList.replace("alert-info", "alert-warning");
    status.textContent = message;
  }

  try {
    const response = await fetch(results.dataset.extractUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/html" },
      body: JSON.stringify({ image_id: Number(results.dataset.imageId) }),
    });
    if (response.status === 401) {
      showError("Reconnectez-vous pour consulter les descripteurs.");
      return;
    }

    const contentType = response.headers.get("Content-Type") || "";
    if (!response.ok) {
      const error = contentType.includes("application/json") ? (await response.json()).error : null;
      showError(error || "Le calcul des descripteurs a échoué.");
      return;
    }
    if (!contentType.includes("text/html") || response.redirected) {
      throw new Error("Fragment de descripteurs attendu");
    }
    results.innerHTML = await response.text();
    status.className = "visually-hidden";
    status.textContent = "Descripteurs disponibles.";
  } catch {
    showError("Le service de calcul des descripteurs est indisponible.");
  } finally {
    results.setAttribute("aria-busy", "false");
  }
})();
