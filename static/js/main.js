/* Common UI helpers shared across all Credit Card Fraud Detection pages */

/* Dark theme defaults for Chart.js (charts are drawn on canvas, so colours must be set here) */
if (window.Chart) {
    Chart.defaults.color = "#8fa89c";
    Chart.defaults.borderColor = "rgba(143, 168, 156, 0.12)";
    Chart.defaults.font.family = "Segoe UI, -apple-system, Roboto, Arial, sans-serif";
}

document.addEventListener("DOMContentLoaded", function () {
    const sidebar = document.getElementById("appSidebar");
    const backdrop = document.getElementById("sidebarBackdrop");
    const toggleBtn = document.getElementById("sidebarToggleBtn");

    if (toggleBtn && sidebar && backdrop) {
        toggleBtn.addEventListener("click", function () {
            sidebar.classList.toggle("open");
            backdrop.classList.toggle("show");
        });

        backdrop.addEventListener("click", function () {
            sidebar.classList.remove("open");
            backdrop.classList.remove("show");
        });
    }
});

function escapeHtml(value) {
    return String(value ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function formatCurrency(amount) {
    const num = Number(amount || 0);
    return "$" + num.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function renderPredictionBadge(prediction) {
    if (prediction === "Fraudulent") {
        return '<span class="status-pill pill-fraud"><i class="bi bi-shield-exclamation"></i> Fraudulent</span>';
    }
    return '<span class="status-pill pill-genuine"><i class="bi bi-check-circle"></i> Genuine</span>';
}

function renderRiskBadge(riskLevel) {
    if (riskLevel === "High") {
        return '<span class="status-pill pill-high">High Risk</span>';
    }
    if (riskLevel === "Medium") {
        return '<span class="status-pill pill-medium">Medium Risk</span>';
    }
    return '<span class="status-pill pill-low">Low Risk</span>';
}

function renderAlertStatusBadge(status) {
    if (status === "Pending Review") {
        return '<span class="status-pill pill-pending"><i class="bi bi-hourglass-split"></i> Pending Review</span>';
    }
    if (status === "Reviewed") {
        return '<span class="status-pill pill-reviewed"><i class="bi bi-check2-circle"></i> Reviewed</span>';
    }
    return '<span class="status-pill pill-none">None</span>';
}

function updateAlertBadges(pendingCount) {
    const sidebarBadge = document.getElementById("sidebarAlertBadge");
    const topbarCount = document.getElementById("topbarAlertCount");
    if (sidebarBadge) {
        sidebarBadge.textContent = pendingCount;
        sidebarBadge.className = "badge rounded-pill " + (pendingCount > 0 ? "bg-danger" : "bg-secondary");
    }
    if (topbarCount) {
        topbarCount.textContent = pendingCount;
    }
}

function showGlobalNotification(message, type = "danger") {
    const container = document.getElementById("globalNotificationArea");
    if (!container) return;

    const icon = type === "danger" ? "bi-exclamation-triangle-fill" : "bi-info-circle-fill";
    container.innerHTML = `
        <div class="alert alert-${type} alert-dismissible fade show d-flex align-items-center gap-2 shadow-sm mb-4" role="alert">
            <i class="bi ${icon} fs-5"></i>
            <div class="flex-grow-1">${message}</div>
            <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
        </div>
    `;
}

async function openTransactionDetail(txnPk) {
    const modalEl = document.getElementById("txnDetailModal");
    const bodyEl = document.getElementById("txnDetailBody");
    if (!modalEl || !bodyEl) return;

    const modal = bootstrap.Modal.getOrCreateInstance(modalEl);
    bodyEl.innerHTML = '<div class="text-center py-4 text-muted">Loading transaction details...</div>';
    modal.show();

    try {
        const res = await fetch(`/api/transactions/${txnPk}`);
        const data = await res.json();
        if (!res.ok) {
            bodyEl.innerHTML = `<div class="alert alert-danger mb-0">${escapeHtml(data.error || "Failed to load details.")}</div>`;
            return;
        }

        const features = data.features || {};
        const featureEntries = Object.entries(features)
            .map(([k, v]) => `
                <div class="col-4 col-sm-3 col-md-2">
                    <div class="p-2 rounded border bg-light text-center">
                        <div class="text-muted" style="font-size: 0.72rem;">${escapeHtml(k)}</div>
                        <div class="fw-semibold small">${Number(v).toFixed(3)}</div>
                    </div>
                </div>
            `)
            .join("");

        bodyEl.innerHTML = `
            <div class="row g-3 mb-3">
                <div class="col-md-6">
                    <div class="p-3 rounded border bg-light">
                        <div class="small text-muted">Transaction ID</div>
                        <div class="fw-bold">${escapeHtml(data.transaction_id)}</div>
                        <div class="small text-muted mt-2">Recorded At</div>
                        <div class="small fw-semibold">${escapeHtml(data.created_at)}</div>
                    </div>
                </div>
                <div class="col-md-6">
                    <div class="p-3 rounded border bg-light">
                        <div class="d-flex justify-content-between align-items-center mb-2">
                            <span class="small text-muted">Prediction</span>
                            ${renderPredictionBadge(data.prediction)}
                        </div>
                        <div class="d-flex justify-content-between align-items-center mb-2">
                            <span class="small text-muted">Risk Level</span>
                            ${renderRiskBadge(data.risk_level)}
                        </div>
                        <div class="d-flex justify-content-between align-items-center">
                            <span class="small text-muted">Fraud Probability</span>
                            <strong>${Number(data.fraud_probability).toFixed(2)}%</strong>
                        </div>
                    </div>
                </div>
            </div>
            <div class="mb-3 small">
                <strong>Amount:</strong> ${formatCurrency(data.amount)} &nbsp;|&nbsp;
                <strong>Time:</strong> ${Number(data.transaction_time).toFixed(1)}s &nbsp;|&nbsp;
                <strong>Alert Status:</strong> ${renderAlertStatusBadge(data.alert_status)}
            </div>
            ${data.reviewed_by ? `<div class="alert alert-info py-2 small">Reviewed by <strong>${escapeHtml(data.reviewed_by)}</strong> at ${escapeHtml(data.reviewed_at)}: ${escapeHtml(data.review_note || "")}</div>` : ""}
            <h6 class="fw-bold small text-uppercase text-muted mb-2"><i class="bi bi-lightbulb me-1"></i>Explainable AI &mdash; Why this prediction?</h6>
            <div class="mb-4">${renderShapExplanation(data.explanation)}</div>
            <h6 class="fw-bold small text-uppercase text-muted mb-2">Input Feature Vector</h6>
            <div class="row g-2">${featureEntries}</div>
        `;
    } catch (err) {
        bodyEl.innerHTML = `<div class="alert alert-danger mb-0">Error loading transaction: ${escapeHtml(err.message)}</div>`;
    }
}


/* Explainable AI (SHAP): render per-feature contributions as diverging bars.
   Red bars push the prediction towards Fraud, green bars towards Genuine. */
function renderShapExplanation(explanation) {
    const feats = (explanation && explanation.top_features) || [];
    if (!feats.length) {
        return '<div class="text-muted small">No explanation available for this transaction.</div>';
    }
    const maxAbs = Math.max(...feats.map((f) => Math.abs(Number(f.shap_value)))) || 1;

    const rows = feats.map((f) => {
        const sv = Number(f.shap_value);
        const width = Math.max(2, (Math.abs(sv) / maxAbs) * 100);
        const isFraud = sv > 0;
        return `
            <div class="shap-row">
                <div class="shap-label" title="Value: ${escapeHtml(f.value)}">
                    <strong>${escapeHtml(f.feature)}</strong>
                    <span class="text-muted">= ${Number(f.value).toFixed(2)}</span>
                </div>
                <div class="shap-track">
                    <div class="shap-half shap-neg">${!isFraud ? `<div class="shap-bar bg-success" style="width:${width}%"></div>` : ""}</div>
                    <div class="shap-half shap-pos">${isFraud ? `<div class="shap-bar bg-danger" style="width:${width}%"></div>` : ""}</div>
                </div>
                <div class="shap-val ${isFraud ? "text-danger" : "text-success"}">${sv > 0 ? "+" : ""}${sv.toFixed(3)}</div>
            </div>`;
    }).join("");

    return `
        <div class="d-flex justify-content-between small text-muted mb-1">
            <span><i class="bi bi-arrow-left"></i> Towards Genuine</span>
            <span class="badge text-bg-light border">${escapeHtml(explanation.method || "SHAP")}</span>
            <span>Towards Fraud <i class="bi bi-arrow-right"></i></span>
        </div>
        ${rows}
        <div class="small mt-2 p-2 rounded bg-light border">${escapeHtml(explanation.summary_text || "")}</div>`;
}
