"use strict";
const $ = (id) => document.getElementById(id),
  view = $("view"),
  controls = $("controls"),
  nav = document.querySelector("nav");
const models = Object.keys(D.names),
  [m0, , , , m4, m5] = models,
  metrics = Object.keys(D.metrics);
const colors = [
    "#c88018",
    "#c05c98",
    "#8471ce",
    "#819337",
    "#497fd3",
    "#0c9c88",
  ],
  teal = colors[5],
  blue = colors[4],
  grey = "#a2b3c5";
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length,
  score = (k, f) => mean(D[k].map((x) => x[f])),
  fmt = (x) => (x == null ? "—" : x.toFixed(4));
const sel = (id, label, options) =>
  `<label>${label}<select id="${id}">${options.map((o) => `<option>${o}</option>`).join("")}</select></label>`;
const table = (headers, rows) =>
  '<div class="scroll"><table><thead><tr>' +
  headers.map((h) => "<th>" + h + "</th>").join("") +
  "</tr></thead><tbody>" +
  rows
    .map((r) => "<tr>" + r.map((v) => "<td>" + v + "</td>").join("") + "</tr>")
    .join("") +
  "</tbody></table></div>";
const card = (l, v, t = "") =>
  `<div class="card"><small>${l}</small><b>${v}</b>${t}</div>`;
function render(html) {
  if ($("plot")) Plotly.purge("plot");
  view.innerHTML = html;
}
function plot(traces, layout = {}) {
  Plotly.newPlot(
    "plot",
    traces,
    {
      height: 360,
      margin: { t: 26, b: 45, l: 55, r: 32 },
      font: { family: "system-ui", color: "#27445b" },
      legend: { orientation: "h", y: 1.17 },
      ...layout,
    },
    { responsive: true, displayModeBar: false, scrollZoom: false },
  );
}
function bars(rows, max = 1.18) {
  const compact = $("plot").clientWidth < 540;
  plot(
    [
      {
        type: "bar",
        orientation: "h",
        y: rows.map((r) => r[0]),
        x: rows.map((r) => r[1]),
        marker: { color: rows.map((r) => r[2]) },
        text: rows.map((r) => fmt(r[1])),
        textposition: "outside",
        cliponaxis: false,
        customdata: rows.map((r) => r[3] || ""),
        hovertemplate: "%{y}<br>%{x:.4f} %{customdata}<extra></extra>",
      },
    ],
    {
      height: rows.length * (compact ? 65 : 49) + 65,
      bargap: 0.43,
      margin: { t: 10, b: 35, l: 5, r: 45 },
      xaxis: { range: [0, max], gridcolor: "#e3ecf3", fixedrange: true },
      yaxis: {
        type: "category",
        autorange: "reversed",
        automargin: true,
        fixedrange: true,
        tickmode: "array",
        tickvals: rows.map((r) => r[0]),
        ticktext: rows.map((r) =>
          compact
            ? r[0]
                .replace(" (image + metadata)", "")
                .replace(" (", "<br>(")
                .replace(" · ", "<br>")
                .replace("Multimodal fusion", "Multimodal<br>fusion")
            : r[0],
        ),
      },
    },
  );
}
function overview() {
  const p = "pauc_tpr80";
  render(`<h2>Does graph context help rank skin lesions by risk?</h2><p>We compared six models across five patient-level folds. LGKE-GNN is a graph neural network that connects lesions from the same patient and uses shared attributes and visual similarities.</p>
 <div class="cards">${card("Graph model · partial AUC", fmt(score(m5, p)))}${card("Partial AUC vs. fusion", "+" + ((fmt(score(m5, p)) - fmt(score(m4, p))) * 100).toFixed(2) + " pp")}${card("Graph model · AUROC", fmt(score(m5, "auroc")))}${card("Graph model · AUPRC", fmt(score(m5, "auprc")))}</div>
 <div class="grid"><div><h3>High-sensitivity performance</h3><div id="plot"></div><small>ISIC 2024 · Mean normalized partial AUC at sensitivity ≥ 80%. Higher is better. Difference in percentage points based on reported means.</small></div>
 <aside><h3>Reading the results</h3><strong>The trade-off</strong><p>The graph model achieved the highest partial AUC. Multimodal fusion achieved the highest AUPRC (0.0765 vs. 0.0708).</p><strong>Why patient-level splits?</strong><p>One patient can have many lesions. Keeping each patient in one test fold avoids testing on patients seen during training.</p><strong>What changes on a new dataset?</strong><p>Open Robustness &amp; fairness to compare direct transfer with fine-tuning on PAD.</p></aside></div>
 <details><summary>How the graph model works</summary><img src="architecture.svg" alt="Lesion features, graph context and prototype attention combine to produce a risk score."></details>
 <details><summary>Study design and data splits</summary><p>Image and metadata inputs → patient-grouped splits → model training → held-out evaluation. A constant reference is excluded from the six trained models.</p>${table(
   ["Split", "Samples", "Positives", "Positive fraction", "Patients"],
   D.splits.map((r) => [
     r.split,
     r.n_samples,
     r.n_positive,
     fmt(r.positive_rate),
     r.n_patients,
   ]),
 )}</details>`);
  bars(
    models
      .map((k) => [D.names[k], score(k, p), k === m5 ? teal : grey])
      .sort((a, b) => b[1] - a[1]),
  );
}
function compare() {
  controls.innerHTML =
    "<h2>Compare means and fold variation</h2>" +
    sel("metric", "Metric", metrics) +
    '<div class="row">' +
    models
      .map(
        (k) =>
          `<label><input type="checkbox" value="${k}" ${[m0, m4, m5].includes(k) ? "checked" : ""}>${D.names[k]}</label>`,
      )
      .join("") +
    "</div>";
  function update() {
    const chosen = [...controls.querySelectorAll("input:checked")].map(
        (i) => i.value,
      ),
      name = $("metric").value,
      f = D.metrics[name];
    if (!chosen.length)
      return render("<aside>Choose at least one model.</aside>");
    const traces = chosen.map((k) => ({
      type: "scatter",
      mode: "lines+markers",
      name: D.names[k],
      x: D[k].map((x) => x.fold),
      y: D[k].map((x) => x[f]),
      line: { color: colors[models.indexOf(k)] },
      marker: { size: 9 },
    }));
    render(
      `<p class="note">${D.notes[name]} Each point represents one held-out patient fold.</p><div id="plot"></div>` +
        table(
          ["Model", "Mean", "Sample SD", ...D[m0].map((x) => "Fold " + x.fold)],
          traces.map(({ name, y }) => [
            name,
            fmt(mean(y)),
            fmt(
              Math.sqrt(
                y.reduce((s, n) => s + (n - mean(y)) ** 2, 0) / (y.length - 1),
              ),
            ),
            ...y.map(fmt),
          ]),
        ),
    );
    plot(traces, {
      xaxis: { dtick: 1, tickprefix: "Fold " },
      yaxis: { title: { text: name }, automargin: true },
      legend: { orientation: "h", y: -0.17 },
      height: 410,
    });
  }
  controls.onchange = update;
  update();
}
function samples() {
  const keys = Object.keys(D.thresholds),
    example = "ISIC_0334742";
  controls.innerHTML =
    '<h2>One sample, three models</h2><p class="note">100 selected examples from fold 0. This subset overrepresents positive labels. Scores use different scales and are not calibrated probabilities.</p><div class="row"><button class="primary" id="load">Load threshold example</button><label><input type="checkbox" id="diff"> Show only model disagreements</label></div><div class="row">' +
    sel("label", "Reference label", ["All", "Positive", "Negative"]) +
    sel("sid", "Sample ID", []) +
    sel("rule", "Threshold rule", ["High sensitivity", "Youden index"]) +
    "</div>";
  let model = m5;
  function update() {
    const rule = $("rule").selectedIndex,
      threshold = (k, r = rule) =>
        D.thresholds[k][r ? "youden" : "sensitivity_at_least_0_90"];
    const ids = Object.keys(D.cases).filter((id) => {
      const sample = D.cases[id];
      return (
        (!$("label").selectedIndex ||
          sample.label === 2 - $("label").selectedIndex) &&
        (!$("diff").checked ||
          new Set(keys.map((k) => sample[k] >= threshold(k))).size > 1)
      );
    });
    const old = $("sid").value;
    $("sid").replaceChildren(...ids.map((id) => new Option(id, id)));
    if (ids.includes(old)) $("sid").value = old;
    const id = $("sid").value,
      x = D.cases[id],
      decision = (k, r = rule) =>
        x[k] >= threshold(k, r) ? "Flagged" : "Below threshold";
    render(
      `<small>${ids.length} of 100 examples match the filters. Each model uses its own threshold.</small>` +
        (x
          ? `<p>Reference label　<strong>${x.label ? "Positive" : "Negative"}</strong></p><div class="cards">${keys.map((k) => card(D.names[k], x[k].toFixed(5), "Threshold " + threshold(k).toFixed(5) + ' · <strong class="accent">' + decision(k) + "</strong>")).join("")}</div>`
          : "<aside>No examples match. Change the reference label or clear the disagreement filter.</aside>") +
        (id === example
          ? `<aside>Switch to <strong>${rule ? "High sensitivity" : "Youden index"}</strong>. The graph model’s score stays at ${x[m5].toFixed(5)}, but its threshold changes to ${threshold(m5, 1 - rule).toFixed(5)} and the decision flips to <strong>${decision(m5, 1 - rule)}</strong>.</aside>`
          : "") +
        "<p>" +
        sel(
          "dist",
          "Score distribution",
          keys.map((k) => D.names[k]),
        ) +
        "</p><small>All 100 examples · Dotted orange line = threshold" +
        (x ? " · Solid teal line = selected score" : "") +
        '</small><div id="plot"></div>',
    );
    $("dist").value = D.names[model];
    $("dist").onchange = () => {
      model = keys[$("dist").selectedIndex];
      update();
    };
    const values = Object.values(D.cases).map((row) => row[model]),
      step = (Math.max(...values, threshold(model)) * 1.02) / 40;
    const bins = Array(40).fill(0);
    values.forEach((v) => bins[Math.floor(v / step)]++);
    const line = (v, color, dash) => ({
      type: "line",
      x0: v,
      x1: v,
      y0: 0,
      y1: 1,
      yref: "paper",
      line: { color, dash, width: 3 },
    });
    plot(
      [
        {
          type: "bar",
          x: bins.map((_, i) => (i + 0.5) * step),
          y: bins,
          marker: { color: blue },
          customdata: bins.map(
            (_, i) =>
              (i * step).toPrecision(3) + "–" + ((i + 1) * step).toPrecision(3),
          ),
          hovertemplate: "%{customdata}<br>%{y} samples<extra></extra>",
        },
      ],
      {
        bargap: 0.04,
        xaxis: { title: { text: "Model score" }, range: [0, 40 * step] },
        yaxis: { title: { text: "Sample count" } },
        shapes: [
          line(threshold(model), "#e78a32", "dot"),
          ...(x ? [line(x[model], teal, "solid")] : []),
        ],
      },
    );
  }
  $("load").onclick = () => {
    $("diff").checked = false;
    $("label").selectedIndex = 0;
    $("rule").selectedIndex = 0;
    model = m5;
    update();
    $("sid").value = example;
    update();
  };
  controls.onchange = update;
  update();
}
function audit() {
  controls.innerHTML =
    '<div class="row">' +
    ["Dataset shift", "Subgroup performance", "Graph ablation"]
      .map(
        (s, i) =>
          `<label><input type="radio" name="analysis" value="${i}" ${i ? "" : "checked"}>${s}</label>`,
      )
      .join("") +
    '</div><div class="row" id="settings"></div>';
  const groups = {
    Sex: "性别",
    Age: "年龄段",
    "Anatomical site": "解剖部位",
    "Fitzpatrick type": "Fitzpatrick 类型（PAD）",
  };
  const abNames = {
    lesion_only: "No graph (image + metadata)",
    attributes: "Attribute nodes",
    patient: "Same-patient edges",
    visual_knn: "Visual kNN edges",
    prototypes: "Prototype attention",
    full: "Full LGKE-GNN",
  };
  const fields = { ...D.metrics, "False negative rate": "fnr" };
  function update() {
    const mode = controls.querySelector(":checked").value;
    if (mode === "0") {
      render(
        '<h2>Can the graph model transfer to PAD-UFES-20?</h2><p>ISIC uses lesion crops from 3D total-body photographs. PAD uses smartphone photos taken in a different clinical setting. Direct transfer uses the ISIC model without PAD training. Fine-tuning uses PAD training folds before evaluation on held-out PAD patients.</p><div id="plot"></div><small>The fine-tuned results measure adaptation to PAD, not zero-shot generalization.</small>',
      );
      plot(
        D.pad.map((r, i) => ({
          type: "bar",
          name: i ? "Fine-tuned on PAD" : "Direct transfer",
          marker: { color: i ? teal : blue },
          x: metrics,
          y: metrics.map((k) => r[fields[k]]),
          text: metrics.map((k) => fmt(r[fields[k]])),
          textposition: innerWidth < 740 ? "none" : "outside",
          hovertemplate: "%{x} · %{y:.4f}<extra>%{fullData.name}</extra>",
        })),
        {
          height: 410,
          yaxis: { range: [0, 1.06] },
          xaxis: { automargin: true },
        },
      );
    } else if (mode === "1") {
      const g = $("group").value,
        pad = g === "Fitzpatrick type",
        f = fields[$("measure").value];
      const rows = D.groups
        .filter((r) => r.group_variable === groups[g])
        .sort((a, b) => (a.subgroup === "UNK") - (b.subgroup === "UNK"));
      const name = (r) =>
        r.subgroup === "UNK"
          ? "Unknown"
          : pad
            ? "Type " + parseInt(r.subgroup)
            : r.subgroup.replace(">=", "≥").replace("-", "–");
      render(
        "<h2>" +
          (pad ? "PAD-UFES-20" : "ISIC 2024") +
          " · " +
          g +
          '</h2><small>Gray bars mark groups with fewer than 10 positives. These estimates can be unstable. Undefined values appear only in the table.</small><div id="plot"></div>' +
          table(
            [
              "Group",
              "Samples",
              "Positives",
              "AUROC",
              "Sensitivity",
              "False negative rate",
            ],
            rows.map((r) => [
              name(r),
              r.n_samples,
              r.n_positive,
              fmt(r.auroc),
              fmt(r.sensitivity),
              fmt(r.fnr),
            ]),
          ),
      );
      bars(
        rows
          .filter((r) => r[f] != null)
          .map((r) => [
            name(r) +
              " · " +
              r.n_positive +
              (r.n_positive === 1 ? " positive" : " positives"),
            r[f],
            r.n_positive < 10 ? grey : blue,
            " / " + r.n_samples + " samples",
          ]),
      );
    } else {
      const f = fields[$("abMetric").value],
        label = (r) => abNames[r.variant] + " (" + r.n_folds + " folds)";
      render(
        "<h2>Graph variants</h2><p>The full model also uses the final training configuration, so differences reflect both architecture and training. Prototype attention alone was evaluated on two folds. All other rows use five.</p><small>" +
          (f === "fnr" ? "Lower" : "Higher") +
          ' is better. Bars show means. The table reports mean ± sample SD. The no-graph variant is a separate experiment from the multimodal fusion baseline.</small><div id="plot"></div>' +
          table(
            ["Variant", "Partial AUC", "AUPRC", "False negative rate"],
            D.ab.map((r) => [label(r), r.pauc_tpr80, r.auprc, r.fnr]),
          ),
      );
      bars(
        D.ab
          .map((r) => [
            label(r),
            parseFloat(r[f]),
            r.variant === "full" ? teal : grey,
          ])
          .sort((a, b) => b[1] - a[1]),
        f === "fnr" ? 0.15 : f === "auprc" ? 0.1416 : 1.18,
      );
    }
  }
  controls.onchange = (e) => {
    if (e.target.name === "analysis")
      $("settings").innerHTML = [
        "",
        sel("group", "Group by", Object.keys(groups)) +
          sel("measure", "Measure", [
            "AUROC",
            "Sensitivity",
            "False negative rate",
          ]),
        sel("abMetric", "Ablation metric", [
          "Partial AUC",
          "AUPRC",
          "False negative rate",
        ]),
      ][e.target.value];
    update();
  };
  update();
}
const views = [
  "Overview",
  "Model comparison",
  "Sample explorer",
  "Robustness & fairness",
];
nav.replaceChildren(
  ...views.map((label, i) => {
    const btn = document.createElement("button");
    btn.textContent = label;
    btn.onclick = () => {
      for (const b of nav.children)
        b.setAttribute("aria-pressed", String(b === btn));
      controls.onchange = null;
      controls.replaceChildren();
      [overview, compare, samples, audit][i]();
    };
    return btn;
  }),
);
nav.firstChild.click();
