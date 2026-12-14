/* Transaction History search, filtering, and CSV export */

document.addEventListener("DOMContentLoaded", function () {
    loadTransactionHistory();

    document.getElementById("historyFilterForm")?.addEventListener("submit", function (e) {
        e.preventDefault();
        loadTransactionHistory();
    });

    ["filterStatus", "filterRisk", "filterStartDate", "filterEndDate"].forEach((id) => {
        document.getElementById(id)?.addEventListener("change", loadTransactionHistory);
    });

    document.getElementById("resetHistoryFilters")?.addEventListener("click", function () {
        document.getElementById("historyFilterForm").reset();
        loadTransactionHistory();
    });

    document.getElementById("exportFilteredCsv")?.addEventListener("click", function () {
        const params = buildFilterQueryParams();
        window.location.href = `/api/reports/export?${params.toString()}`;
    });

    document.getElementById("exportFilteredPdf")?.addEventListener("click", function () {
        const params = buildFilterQueryParams();
        window.location.href = `/api/reports/export-pdf?${params.toString()}`;
    });
});

function buildFilterQueryParams() {
    const params = new URLSearchParams();
    const search = document.getElementById("filterSearch")?.value.trim();
    const status = document.getElementById("filterStatus")?.value;
    const risk = document.getElementById("filterRisk")?.value;
    const startDate = document.getElementById("filterStartDate")?.value;
    const endDate = document.getElementById("filterEndDate")?.value;
    const minAmount = document.getElementById("filterMinAmount")?.value;
    const maxAmount = document.getElementById("filterMaxAmount")?.value;

    if (search) params.set("search", search);
    if (status && status !== "all") params.set("status", status);
    if (risk && risk !== "all") params.set("risk_level", risk);
    if (startDate) params.set("start_date", startDate);
    if (endDate) params.set("end_date", endDate);
    if (minAmount !== "" && minAmount !== undefined) params.set("min_amount", minAmount);
    if (maxAmount !== "" && maxAmount !== undefined) params.set("max_amount", maxAmount);
    return params;
}

async function loadTransactionHistory() {
    const tbody = document.getElementById("historyTableBody");
    const countEl = document.getElementById("historyCount");
    if (!tbody) return;

    const params = buildFilterQueryParams();
    try {
        const res = await fetch(`/api/transactions?${params.toString()}`);
        const data = await res.json();

        if (!res.ok) {
            showGlobalNotification(escapeHtml(data.error || "Failed to load transaction history."), "danger");
            return;
        }

        const rows = data.transactions || [];
        if (countEl) countEl.textContent = rows.length;

        if (!rows.length) {
            tbody.innerHTML = '<tr><td colspan="8" class="text-center py-4 text-muted">No transactions match your search or filter criteria.</td></tr>';
            return;
        }

        tbody.innerHTML = rows.map((row) => `
            <tr>
                <td class="fw-semibold">${escapeHtml(row.transaction_id)}</td>
                <td>${formatCurrency(row.amount)}</td>
                <td class="small text-muted">${escapeHtml(row.created_at)}</td>
                <td>${renderPredictionBadge(row.prediction)}</td>
                <td>${renderRiskBadge(row.risk_level)}</td>
                <td>${Number(row.fraud_probability).toFixed(2)}%</td>
                <td>${renderAlertStatusBadge(row.alert_status)}</td>
                <td>
                    <button type="button" class="btn btn-sm btn-soft-blue" onclick="openTransactionDetail(${row.id})">
                        Details
                    </button>
                </td>
            </tr>
        `).join("");
    } catch (err) {
        showGlobalNotification("Unable to load transaction history.", "danger");
    }
}

