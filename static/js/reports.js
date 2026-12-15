/* Reports page charts, ML evaluation metrics, and report tables */

let reportSplitChart = null;
let reportRiskChart = null;
let reportTrendChart = null;

document.addEventListener("DOMContentLoaded", function () {
    loadReportsData();
});

async function loadReportsData() {
    try {
        const res = await fetch("/api/reports");
        const data = await res.json();
        if (!res.ok) {
            showGlobalNotification(escapeHtml(data.error || "Failed to load reports."), "danger");
            return;
        }

        const s = data.summary;
        document.getElementById("repTotalCount").textContent = s.total_count;
        document.getElementById("repTotalAmount").textContent = formatCurrency(s.total_amount);
        document.getElementById("repAvgAmount").textContent = formatCurrency(s.avg_amount);

        document.getElementById("repFraudCount").textContent = s.fraud_count;
        document.getElementById("repFraudAmount").textContent = formatCurrency(s.fraud_amount);
        document.getElementById("repFraudRate").textContent = `${Number(s.fraud_rate).toFixed(2)}%`;

        document.getElementById("repGenuineCount").textContent = s.genuine_count;
        document.getElementById("repGenuineAmount").textContent = formatCurrency(s.genuine_amount);

        renderReportCharts(s, data.risk_counts || {}, data.daily_stats || []);
        renderModelMetrics(data.model_metrics || {});
        renderFraudReportTable(data.fraud_transactions || []);
        renderGenuineReportTable(data.genuine_transactions || []);
    } catch (err) {
        showGlobalNotification("Unable to load reports data.", "danger");
    }
}

function renderReportCharts(summary, riskCounts, dailyStats) {
    const splitCtx = document.getElementById("reportSplitChart");
    if (splitCtx) {
        if (reportSplitChart) reportSplitChart.destroy();
        reportSplitChart = new Chart(splitCtx, {
            type: "pie",
            data: {
                labels: ["Genuine", "Fraudulent"],
                datasets: [{
                    data: [summary.genuine_count, summary.fraud_count],
                    backgroundColor: ["#16a34a", "#dc3545"],
                    borderColor: "#0e1f18",
                    borderWidth: 2,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } },
            },
        });
    }

    const riskCtx = document.getElementById("reportRiskChart");
    if (riskCtx) {
        if (reportRiskChart) reportRiskChart.destroy();
        reportRiskChart = new Chart(riskCtx, {
            type: "bar",
            data: {
                labels: ["Low Risk", "Medium Risk", "High Risk"],
                datasets: [{
                    label: "Transactions",
                    data: [riskCounts.Low || 0, riskCounts.Medium || 0, riskCounts.High || 0],
                    backgroundColor: ["#16a34a", "#f59e0b", "#dc3545"],
                    borderRadius: 6,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: { y: { beginAtZero: true, ticks: { precision: 0 } } },
            },
        });
    }

    const trendCtx = document.getElementById("reportTrendChart");
    if (trendCtx) {
        if (reportTrendChart) reportTrendChart.destroy();
        reportTrendChart = new Chart(trendCtx, {
            type: "line",
            data: {
                labels: dailyStats.map((d) => d.tx_date),
                datasets: [
                    {
                        label: "Genuine",
                        data: dailyStats.map((d) => d.genuine_count),
                        borderColor: "#1d63dc",
                        backgroundColor: "rgba(29, 99, 220, 0.12)",
                        tension: 0.25,
                        fill: true,
                    },
                    {
                        label: "Fraudulent",
                        data: dailyStats.map((d) => d.fraud_count),
                        borderColor: "#dc3545",
                        backgroundColor: "rgba(220, 53, 69, 0.12)",
                        tension: 0.25,
                        fill: true,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } },
                scales: { y: { beginAtZero: true, ticks: { precision: 0 } } },
            },
        });
    }
}

function renderModelMetrics(metrics) {
    const selected = metrics.selected_model;
    const modelStats = selected && metrics.models ? metrics.models[selected] : null;
    if (!modelStats) return;

    document.getElementById("selectedModelBadge").textContent = `Active Model: ${selected}`;
    document.getElementById("modelDatasetInfo").textContent =
        `Dataset: ${metrics.dataset_source} (${metrics.total_rows} rows, ${metrics.test_rows} test samples)`;

    document.getElementById("metricPrecision").textContent = `${(modelStats.precision * 100).toFixed(1)}%`;
    document.getElementById("metricRecall").textContent = `${(modelStats.recall * 100).toFixed(1)}%`;
    document.getElementById("metricF1").textContent = `${(modelStats.f1_score * 100).toFixed(1)}%`;
    document.getElementById("metricAuc").textContent = `${(modelStats.roc_auc * 100).toFixed(1)}%`;

    const cm = modelStats.confusion_matrix || [[0, 0], [0, 0]];
    document.getElementById("cmTN").textContent = cm[0][0];
    document.getElementById("cmFP").textContent = cm[0][1];
    document.getElementById("cmFN").textContent = cm[1][0];
    document.getElementById("cmTP").textContent = cm[1][1];

    renderModelComparison(metrics);
}

function renderModelComparison(metrics) {
    const cv = metrics.cross_validation;
    if (!cv) return;
    const cell = (v) => `<td>${(v.mean * 100).toFixed(1)}% &plusmn; ${(v.std * 100).toFixed(1)}</td>`;
    document.getElementById("cvFolds").textContent = cv.folds;
    document.getElementById("cvBody").innerHTML = Object.entries(cv.models).map(([name, m]) => `
        <tr class="${name === metrics.selected_model ? "fw-bold" : ""}">
            <th>${escapeHtml(name)}${name === metrics.selected_model ? " (selected)" : ""}</th>
            ${cell(m.precision)}${cell(m.recall)}${cell(m.f1_score)}${cell(m.pr_auc)}
        </tr>
    `).join("");

    const t = metrics.thresholds;
    const c = metrics.cost_analysis;
    if (t && c) {
        document.getElementById("costInfo").textContent =
            `Risk levels: Medium from ${(t.medium * 100).toFixed(1)}%, High from ${(t.high * 100).toFixed(1)}%. ` +
            `Based on assumed costs of ${c.review_cost} per review and ${c.false_block_cost} per wrongly blocked customer, ` +
            `and an average fraud loss of ${c.fraud_loss}.`;
    }
    document.getElementById("cvSection").classList.remove("d-none");
}

function renderFraudReportTable(rows) {
    const tbody = document.getElementById("fraudReportBody");
    if (!tbody) return;
    if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="6" class="text-center py-4 text-muted">No fraudulent transactions recorded.</td></tr>';
        return;
    }
    tbody.innerHTML = rows.map((row) => `
        <tr>
            <td class="fw-semibold">${escapeHtml(row.transaction_id)}</td>
            <td>${formatCurrency(row.amount)}</td>
            <td class="small text-muted">${escapeHtml(row.created_at)}</td>
            <td>${renderRiskBadge(row.risk_level)}</td>
            <td class="fw-semibold text-danger">${Number(row.fraud_probability).toFixed(2)}%</td>
            <td>${renderAlertStatusBadge(row.alert_status)}</td>
        </tr>
    `).join("");
}

function renderGenuineReportTable(rows) {
    const tbody = document.getElementById("genuineReportBody");
    if (!tbody) return;
    if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="6" class="text-center py-4 text-muted">No genuine transactions recorded.</td></tr>';
        return;
    }
    tbody.innerHTML = rows.map((row) => `
        <tr>
            <td class="fw-semibold">${escapeHtml(row.transaction_id)}</td>
            <td>${formatCurrency(row.amount)}</td>
            <td class="small text-muted">${escapeHtml(row.created_at)}</td>
            <td>${renderRiskBadge(row.risk_level)}</td>
            <td class="fw-semibold text-success">${Number(row.confidence).toFixed(2)}%</td>
            <td>${renderPredictionBadge(row.prediction)}</td>
        </tr>
    `).join("");
}

