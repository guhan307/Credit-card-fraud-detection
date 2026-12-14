/* Dashboard charts and live KPI loading */

let dailyStatsChartInstance = null;
let fraudRatioChartInstance = null;

document.addEventListener("DOMContentLoaded", function () {
    loadDashboardData();
});

async function loadDashboardData() {
    try {
        const res = await fetch("/api/dashboard");
        const data = await res.json();
        if (!res.ok) {
            showGlobalNotification(escapeHtml(data.error || "Failed to load dashboard data."), "danger");
            return;
        }

        const s = data.summary;
        document.getElementById("kpiTotal").textContent = s.total_transactions;
        document.getElementById("kpiGenuine").textContent = s.genuine_transactions;
        document.getElementById("kpiFraud").textContent = s.fraud_transactions;
        document.getElementById("kpiFraudPct").textContent = s.fraud_percentage.toFixed(1) + "%";
        document.getElementById("kpiTotalAmount").textContent = `${formatCurrency(s.total_amount)} total volume`;
        document.getElementById("kpiFraudAmount").textContent = `${formatCurrency(s.fraud_amount)} flagged`;
        document.getElementById("kpiPendingAlerts").textContent = s.pending_alerts;

        updateAlertBadges(s.pending_alerts);

        const bannerEl = document.getElementById("dashboardAlertBanner");
        if (bannerEl) {
            if (s.pending_alerts > 0) {
                bannerEl.className = "alert alert-danger d-flex flex-wrap align-items-center justify-content-between gap-2 mb-4 shadow-sm";
                bannerEl.innerHTML = `
                    <div>
                        <i class="bi bi-exclamation-triangle-fill me-2"></i>
                        <strong>Fraud Alert Notification:</strong> ${s.pending_alerts} suspicious transaction(s) require analyst review.
                    </div>
                    <a href="/alerts" class="btn btn-sm btn-danger">Review Alerts</a>
                `;
            } else {
                bannerEl.className = "d-none";
            }
        }

        renderRecentTransactions(data.recent_transactions || []);
        renderDailyStatsChart(data.daily_stats || []);
        renderFraudRatioChart(s.genuine_transactions, s.fraud_transactions);
    } catch (err) {
        showGlobalNotification("Unable to fetch dashboard metrics.", "danger");
    }
}

function renderRecentTransactions(rows) {
    const tbody = document.getElementById("recentTransactionsBody");
    if (!tbody) return;

    if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="text-center py-4 text-muted">No transactions recorded yet.</td></tr>';
        return;
    }

    tbody.innerHTML = rows.map((row) => `
        <tr>
            <td class="fw-semibold">${escapeHtml(row.transaction_id)}</td>
            <td>${formatCurrency(row.amount)}</td>
            <td class="text-muted small">${escapeHtml(row.created_at)}</td>
            <td>${renderPredictionBadge(row.prediction)}</td>
            <td>${renderRiskBadge(row.risk_level)}</td>
            <td>${Number(row.confidence).toFixed(1)}%</td>
            <td>
                <button type="button" class="btn btn-sm btn-soft-blue" onclick="openTransactionDetail(${row.id})">
                    View
                </button>
            </td>
        </tr>
    `).join("");
}

function renderDailyStatsChart(dailyStats) {
    const ctx = document.getElementById("dailyStatsChart");
    if (!ctx) return;

    if (dailyStatsChartInstance) {
        dailyStatsChartInstance.destroy();
    }

    const labels = dailyStats.map((d) => d.tx_date);
    const genuineData = dailyStats.map((d) => d.genuine_count);
    const fraudData = dailyStats.map((d) => d.fraud_count);

    dailyStatsChartInstance = new Chart(ctx, {
        type: "bar",
        data: {
            labels: labels.length ? labels : ["No Data"],
            datasets: [
                {
                    label: "Genuine",
                    data: genuineData.length ? genuineData : [0],
                    backgroundColor: "#1d63dc",
                    borderRadius: 6,
                },
                {
                    label: "Fraudulent",
                    data: fraudData.length ? fraudData : [0],
                    backgroundColor: "#dc3545",
                    borderRadius: 6,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: { precision: 0 },
                },
            },
        },
    });
}

function renderFraudRatioChart(genuineCount, fraudCount) {
    const ctx = document.getElementById("fraudRatioChart");
    if (!ctx) return;

    if (fraudRatioChartInstance) {
        fraudRatioChartInstance.destroy();
    }

    fraudRatioChartInstance = new Chart(ctx, {
        type: "doughnut",
        data: {
            labels: ["Genuine", "Fraudulent"],
            datasets: [
                {
                    data: [genuineCount, fraudCount],
                    backgroundColor: ["#16a34a", "#dc3545"],
                    borderWidth: 2,
                    borderColor: "#0e1f18",
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: "65%",
            plugins: {
                legend: { position: "bottom" },
            },
        },
    });
}

