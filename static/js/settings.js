/* Settings page: dataset integration / retraining and admin email notification config */

document.addEventListener("DOMContentLoaded", function () {
    loadDatasetStatus();
    loadEmailSettings();

    document.getElementById("datasetUploadForm")?.addEventListener("submit", handleDatasetUpload);
    document.getElementById("retrainBtn")?.addEventListener("click", handleRetrain);
    document.getElementById("emailSettingsForm")?.addEventListener("submit", handleSaveEmailSettings);
    document.getElementById("testEmailBtn")?.addEventListener("click", handleTestEmail);
});

function showBoxMessage(id, text, type) {
    const box = document.getElementById(id);
    if (!box) return;
    box.className = `small mt-3 mb-0 alert alert-${type}`;
    box.textContent = text;
}

function setBusy(btn, busy, busyText) {
    if (!btn) return;
    if (busy) {
        btn.dataset.label = btn.innerHTML;
        btn.disabled = true;
        btn.innerHTML = `<span class="spinner-border spinner-border-sm me-2"></span>${busyText}`;
    } else {
        btn.disabled = false;
        if (btn.dataset.label) btn.innerHTML = btn.dataset.label;
    }
}

/* ---------------- Dataset ---------------- */

async function loadDatasetStatus() {
    try {
        const res = await fetch("/api/dataset/status");
        if (res.ok) renderDatasetStatus(await res.json());
    } catch (err) {
        showBoxMessage("datasetMessage", "Unable to load dataset status.", "danger");
    }
}

function renderDatasetStatus(status) {
    const m = status.metrics || {};
    const stats = (m.models || {})[m.selected_model] || {};
    const pct = (v) => (v === undefined ? "-" : `${(v * 100).toFixed(1)}%`);
    const item = (label, value) => `
        <li class="list-group-item d-flex justify-content-between px-0">
            <span class="text-muted">${label}</span><span class="fw-semibold text-end">${value}</span>
        </li>`;

    const sourceBadge = status.is_kaggle_active
        ? '<span class="status-pill pill-genuine">Real Kaggle data</span>'
        : '<span class="status-pill pill-medium">Generated sample data</span>';

    document.getElementById("datasetStatusList").innerHTML = [
        item("Active Dataset", `${escapeHtml(status.active_dataset_name)} ${sourceBadge}`),
        item("File", `<code>${escapeHtml(status.active_dataset_path)}</code> (${status.file_size_mb} MB)`),
        item("Rows (genuine / fraud)", m.total_rows !== undefined
            ? `${Number(m.total_rows).toLocaleString()} (${Number(m.genuine_rows).toLocaleString()} / ${Number(m.fraud_rows).toLocaleString()})`
            : "-"),
        item("Model Trained On", escapeHtml(m.dataset_source || "-")),
        item("Active Model", escapeHtml(m.selected_model || "-")),
        item("Precision / Recall / F1", `${pct(stats.precision)} / ${pct(stats.recall)} / ${pct(stats.f1_score)}`),
        item("ROC-AUC / PR-AUC", `${pct(stats.roc_auc)} / ${pct(stats.pr_auc)}`),
        item("Medium / High risk from", m.thresholds ? `${pct(m.thresholds.medium)} / ${pct(m.thresholds.high)}` : "-"),
        item("Last Trained", escapeHtml((m.trained_at || "-").replace("T", " ").slice(0, 19))),
        item("Explainable AI", status.shap_available
            ? '<span class="status-pill pill-genuine">SHAP enabled</span>'
            : '<span class="status-pill pill-medium">SHAP not installed (fallback)</span>'),
    ].join("");

    if (status.is_kaggle_active && !status.model_trained_on_real_data) {
        showBoxMessage("datasetMessage", "A real dataset is available but the current model was trained on sample data. Click Retrain to use it.", "warning");
    }
}

async function handleDatasetUpload(event) {
    event.preventDefault();
    const fileInput = document.getElementById("datasetFile");
    if (!fileInput.files.length) {
        showBoxMessage("datasetMessage", "Please choose a dataset CSV file.", "warning");
        return;
    }
    const btn = document.getElementById("datasetUploadBtn");
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    setBusy(btn, true, "Uploading & retraining...");
    showBoxMessage("datasetMessage", "Uploading and retraining the model. Please keep this page open.", "info");
    try {
        const res = await fetch("/api/dataset/upload", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) {
            showBoxMessage("datasetMessage", data.error || "Dataset upload failed.", "danger");
            return;
        }
        renderDatasetStatus(data.status);
        showBoxMessage("datasetMessage", data.message, data.saved ? "success" : "warning");
        fileInput.value = "";
    } catch (err) {
        showBoxMessage("datasetMessage", "Network error while uploading the dataset.", "danger");
    } finally {
        setBusy(btn, false);
    }
}

async function handleRetrain() {
    const btn = document.getElementById("retrainBtn");
    setBusy(btn, true, "Retraining...");
    showBoxMessage("datasetMessage", "Retraining the model. This can take 10 minutes or more on the full dataset.", "info");
    try {
        const res = await fetch("/api/dataset/retrain", { method: "POST" });
        const data = await res.json();
        if (!res.ok) {
            showBoxMessage("datasetMessage", data.error || "Retraining failed.", "danger");
            return;
        }
        renderDatasetStatus(data.status);
        showBoxMessage("datasetMessage", data.message, data.saved ? "success" : "warning");
    } catch (err) {
        showBoxMessage("datasetMessage", "Network error while retraining.", "danger");
    } finally {
        setBusy(btn, false);
    }
}

/* ---------------- Email notifications ---------------- */

async function loadEmailSettings() {
    try {
        const res = await fetch("/api/notifications/settings");
        const data = await res.json();
        if (!res.ok) return;
        fillEmailForm(data.settings);
        renderEmailLogs(data.logs || []);
    } catch (err) {
        showBoxMessage("emailMessage", "Unable to load email settings.", "danger");
    }
}

function fillEmailForm(s) {
    document.getElementById("emailEnabled").checked = !!s.enabled;
    document.getElementById("adminEmail").value = s.admin_email || "";
    document.getElementById("smtpHost").value = s.smtp_host || "";
    document.getElementById("smtpPort").value = s.smtp_port || 587;
    document.getElementById("smtpUser").value = s.smtp_user || "";
    document.getElementById("smtpPassword").value = "";
    document.getElementById("smtpPassword").placeholder = s.has_password ? "•••••••• (saved; leave blank to keep)" : "";
    document.getElementById("smtpTls").checked = !!s.use_tls;
}

async function handleSaveEmailSettings(event) {
    event.preventDefault();
    const adminEmail = document.getElementById("adminEmail").value.trim();
    if (!adminEmail || !adminEmail.includes("@")) {
        showBoxMessage("emailMessage", "Please enter a valid admin email address.", "warning");
        return;
    }
    const payload = {
        enabled: document.getElementById("emailEnabled").checked,
        admin_email: adminEmail,
        smtp_host: document.getElementById("smtpHost").value.trim(),
        smtp_port: document.getElementById("smtpPort").value,
        smtp_user: document.getElementById("smtpUser").value.trim(),
        smtp_password: document.getElementById("smtpPassword").value,
        use_tls: document.getElementById("smtpTls").checked,
    };

    const btn = document.getElementById("saveEmailBtn");
    setBusy(btn, true, "Saving...");
    try {
        const res = await fetch("/api/notifications/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
            showBoxMessage("emailMessage", data.error || "Could not save settings.", "danger");
            return;
        }
        fillEmailForm(data.settings);
        renderEmailLogs(data.logs || []);
        showBoxMessage("emailMessage", data.message, "success");
    } catch (err) {
        showBoxMessage("emailMessage", "Network error while saving settings.", "danger");
    } finally {
        setBusy(btn, false);
    }
}

async function handleTestEmail() {
    const btn = document.getElementById("testEmailBtn");
    setBusy(btn, true, "Sending...");
    try {
        const res = await fetch("/api/notifications/test", { method: "POST" });
        const data = await res.json();
        const r = data.result || {};
        const type = r.status === "Sent" ? "success" : r.status === "Failed" ? "danger" : "secondary";
        showBoxMessage("emailMessage", `${r.status}: ${r.detail || ""}`, type);
        renderEmailLogs(data.logs || []);
    } catch (err) {
        showBoxMessage("emailMessage", "Network error while sending test email.", "danger");
    } finally {
        setBusy(btn, false);
    }
}

function renderEmailLogs(logs) {
    const tbody = document.getElementById("emailLogBody");
    if (!logs.length) {
        tbody.innerHTML = '<tr><td colspan="5" class="text-center py-4 text-muted">No email notifications yet.</td></tr>';
        return;
    }
    const pill = (status) => {
        const cls = status === "Sent" ? "pill-genuine" : status === "Failed" ? "pill-fraud" : "pill-none";
        return `<span class="status-pill ${cls}">${escapeHtml(status)}</span>`;
    };
    tbody.innerHTML = logs.map((log) => `
        <tr>
            <td class="small text-muted text-nowrap">${escapeHtml(log.created_at)}</td>
            <td class="small">${escapeHtml(log.recipient)}</td>
            <td class="small">${escapeHtml(log.subject)}</td>
            <td>${pill(log.status)}</td>
            <td class="small text-muted">${escapeHtml(log.detail || "")}</td>
        </tr>
    `).join("");
}
