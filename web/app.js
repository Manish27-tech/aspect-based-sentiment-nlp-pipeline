const SAMPLE = "The battery lasts all day, but the camera takes blurry photos. Delivery was very fast and the price is reasonable.";

const $ = (id) => document.getElementById(id);

function chip(label, sentiment) {
  const el = document.createElement("span");
  el.className = `chip ${sentiment}`;
  el.textContent = `${label}: ${sentiment}`;
  return el;
}

function render(data) {
  $("summary").classList.remove("hidden");
  $("clauses").classList.remove("hidden");

  const overall = $("overall");
  overall.className = `overall ${data.overall_sentiment}`;
  overall.textContent = `Overall: ${data.overall_sentiment}`;

  const aspects = $("aspects");
  aspects.innerHTML = "";
  const entries = Object.entries(data.aspect_sentiments || {});
  if (entries.length === 0) {
    aspects.textContent = "No known aspect found in this review.";
  } else {
    entries.forEach(([aspect, sentiment]) => aspects.appendChild(chip(aspect, sentiment)));
  }

  const list = $("clause-list");
  list.innerHTML = "";
  (data.clauses || []).forEach((clause) => {
    const card = document.createElement("div");
    card.className = "clause";

    const text = document.createElement("div");
    text.className = "text";
    text.textContent = clause.text;
    card.appendChild(text);

    const meta = document.createElement("div");
    meta.className = "meta";
    meta.appendChild(chip(clause.sentiment, clause.sentiment));
    meta.appendChild(document.createTextNode(`confidence ${(clause.confidence * 100).toFixed(1)}%`));
    if (clause.aspects.length) {
      meta.appendChild(document.createTextNode(`aspects: ${clause.aspects.join(", ")}`));
    }
    card.appendChild(meta);

    if (clause.evidence && clause.evidence.length) {
      const ev = document.createElement("div");
      ev.className = "evidence";
      ev.textContent = "evidence: " + clause.evidence.map((e) => `${e.term} (${e.weight})`).join(", ");
      card.appendChild(ev);
    }
    list.appendChild(card);
  });
}

async function analyze() {
  const text = $("review").value.trim();
  const status = $("status");
  if (!text) {
    status.textContent = "Enter a review first.";
    return;
  }
  const button = $("analyze");
  button.disabled = true;
  status.textContent = "Analyzing...";
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, explain: true }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    render(data);
    status.textContent = "Done.";
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  } finally {
    button.disabled = false;
  }
}

$("analyze").addEventListener("click", analyze);
$("sample").addEventListener("click", () => {
  $("review").value = SAMPLE;
  analyze();
});
