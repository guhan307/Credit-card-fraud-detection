/* Fraud Alerts queue and Mark as Reviewed workflow */

document.addEventListener("DOMContentLoaded", function () {
    loadFraudAlerts();

    document.getElementById("alertStatusFilter")?.addEventListener("change", loadFraudAlerts);
    document.getElementById("alertRiskFilter")?.addEventListener("change", loadFraudAlerts);
    document.getElementById("refreshAlertsBtn")?.addEventListener("click", loadFraudAlerts);
    document.getElementById("reviewAlertForm")?.addEventListener("submit", submitAlertReview);
});

async function loadFraudAlerts() {
    const statusFilter = document.getElementById("alertStatusFilter")?.value || "all";
    const riskFilter = document.getElementById("alertRiskFilter")?.value || "all";
    const tbody = document.getElementById("alertsTableBody");
    if (!tbody) return;

    const params = new URLSearchParams();
    params.set("alert_status", statusFilter);
    params.set("risk_level", riskFilter);

    try {
        const res = await fetch(`/api/alerts?${params.toString()}`);
        const data = await res.json();
        if (!res.ok) {
            showGlobalNotification(escapeHtml(data.error || "Failed to load alerts."), "danger");
            return;
        }

        document.getElementById("alertsPendingCount").textContent = data.pending_count ?? 0;
        document.getElementById("alertsReviewedCount").textContent = data.reviewed_count ?? 0;
        updateAlertBadges(data.pending_count ?? 0);

        const rows = data.alerts || [];
        if (!rows.length) {
            tbody.innerHTML = '<tr><td colspan="8" class="text-center py-4 text-muted">No suspicious transactions found for this filter.</td></tr>';
            return;
        }

        tbody.innerHTML = rows.map((row) => {
            const actionBtn = row.alert_status === "Pending Review"
                ? `<button type="button" class="btn btn-sm btn-primary-blue" onclick="openReviewModal(${row.id}, '${escapeHtml(row.transaction_id)}')">
                       <i class="bi bi-check2-circle me-1"></i> Mark as Reviewed
                   </button>`
                : `<span class="text-muted small">By ${escapeHtml(row.reviewed_by || "Analyst")}</span>`;

            return `
                <tr>
                    <td class="fw-semibold">${escapeHtml(row.transaction_id)}</td>
                    <td>${formatCurrency(row.amount)}</td>
                    <td class="small text-muted">${escapeHtml(row.created_at)}</td>
                    <td>${renderPredictionBadge(row.prediction)}</td>
                    <td>${renderRiskBadge(row.risk_level)}</td>
                    <td class="fw-semibold">${Number(row.fraud_probability).toFixed(2)}%</td>
                    <td>${renderAlertStatusBadge(row.alert_status)}</td>
                    <td>
                        <div class="d-flex flex-wrap gap-1 align-items-center">
                            <button type="button" class="btn btn-sm btn-soft-blue" onclick="openTransactionDetail(${row.id})">
                                Details
                            </button>
                            ${actionBtn}
                        </div>
                    </td>
                </tr>
            `;
        }).join("");
    } catch (err) {
        showGlobalNotification("Unable to load fraud alerts.", "danger");
    }
}

function openReviewModal(txnPk, txnId) {
    document.getElementById("reviewAlertId").value = txnPk;
    document.getElementById("reviewAlertTxnId").textContent = txnId;
    document.getElementById("reviewNoteInput").value = "";
    const modal = bootstrap.Modal.getOrCreateInstance(document.getElementById("reviewAlertModal"));
    modal.show();
}

async function submitAlertReview(event) {
    event.preventDefault();
    const txnPk = document.getElementById("reviewAlertId").value;
    const reviewNote = document.getElementById("reviewNoteInput").value.trim();
    const btn = document.getElementById("confirmReviewBtn");

    btn.disabled = true;
    try {
        const res = await fetch(`/api/alerts/${txnPk}/review`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ review_note: reviewNote }),
        });
        const data = await res.json();
        if (!res.ok) {
            showGlobalNotification(escapeHtml(data.error || "Could not update alert."), "danger");
            return;
        }

        bootstrap.Modal.getInstance(document.getElementById("reviewAlertModal"))?.hide();
        showGlobalNotification(`Alert for <strong>${escapeHtml(data.alert.transaction_id)}</strong> marked as <strong>Reviewed</strong>.`, "success");
        await loadFraudAlerts();
    } catch (err) {
        showGlobalNotification("Network error while updating alert status.", "danger");
    } finally {
        btn.disabled = false;
    }
}

