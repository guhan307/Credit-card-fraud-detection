/* New Transaction form handling, sample presets, and ML prediction API */

let sampleCases = {};

document.addEventListener("DOMContentLoaded", function () {
    loadSampleCases();

    const form = document.getElementById("predictionForm");
    if (form) {
        form.addEventListener("submit", handlePredictionSubmit);
    }

    document.getElementById("loadGenuineBtn")?.addEventListener("click", () => applySamplePreset("genuine"));
    document.getElementById("loadMediumBtn")?.addEventListener("click", () => applySamplePreset("medium"));
    document.getElementById("loadFraudBtn")?.addEventListener("click", () => applySamplePreset("fraud"));
    document.getElementById("resetFormBtn")?.addEventListener("click", resetTransactionForm);
    document.getElementById("newTxnIdBtn")?.addEventListener("click", function () {
        document.getElementById("transaction_id").value = generateUniqueTxnId();
        document.getElementById("transaction_id").classList.remove("is-invalid");
        hideFormError();
    });
});

async function loadSampleCases() {
    try {
        const res = await fetch("/api/samples");
        if (res.ok) {
            sampleCases = await res.json();
        }
    } catch (err) {
        console.error("Could not load sample presets:", err);
    }
}

function generateUniqueTxnId() {
    const now = new Date();
    const datePart = now.toISOString().slice(0, 10).replace(/-/g, "");
    const randPart = Math.random().toString(16).substring(2, 8).toUpperCase();
    return `TXN-${datePart}-${randPart}`;
}

function applySamplePreset(key) {
    const preset = sampleCases[key];
    if (!preset || !preset.features) {
        showGlobalNotification("Sample test case is unavailable.", "warning");
        return;
    }

    document.getElementById("transaction_id").value = generateUniqueTxnId();
    for (const [col, val] of Object.entries(preset.features)) {
        const input = document.querySelector(`[name="${col}"]`);
        if (input) {
            input.value = Number(val).toFixed(4);
        }
    }
    hideFormError();
}

function resetTransactionForm() {
    document.getElementById("transaction_id").value = generateUniqueTxnId();
    document.getElementById("Amount").value = "85.50";
    document.getElementById("Time").value = "43200";
    document.querySelectorAll(".feature-input").forEach((el) => {
        el.value = "0.0";
    });
    hideFormError();
}

function showFormError(msg) {
    const box = document.getElementById("formErrorBox");
    if (box) {
        box.textContent = msg;
        box.classList.remove("d-none");
    }
}

function hideFormError() {
    const box = document.getElementById("formErrorBox");
    if (box) {
        box.classList.add("d-none");
        box.textContent = "";
    }
}

async function handlePredictionSubmit(event) {
    event.preventDefault();
    hideFormError();

    const txnId = document.getElementById("transaction_id").value.trim();
    const amountVal = document.getElementById("Amount").value;
    const timeVal = document.getElementById("Time").value;

    if (!txnId) {
        showFormError("Please enter a Transaction ID.");
        return;
    }
    if (amountVal === "" || Number(amountVal) < 0 || Number.isNaN(Number(amountVal))) {
        showFormError("Transaction Amount must be a valid non-negative number.");
        return;
    }
    if (timeVal === "" || Number(timeVal) < 0 || Number.isNaN(Number(timeVal))) {
        showFormError("Transaction Time must be a valid non-negative number.");
        return;
    }

    const payload = {
        transaction_id: txnId,
        Amount: Number(amountVal),
        Time: Number(timeVal),
    };

    const featureInputs = document.querySelectorAll(".feature-input");
    for (const input of featureInputs) {
        const val = input.value;
        if (val === "" || Number.isNaN(Number(val))) {
            showFormError(`Feature ${input.name} must be a valid number.`);
            return;
        }
        payload[input.name] = Number(val);
    }

    const predictBtn = document.getElementById("predictBtn");
    predictBtn.disabled = true;
    predictBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Analyzing...';

    try {
        const res = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await res.json();

        if (!res.ok) {
            const msg = data.error || "Prediction failed.";
            if (msg.includes("already exists")) {
                // Duplicate ID: highlight the field and tell the user how to fix it
                document.getElementById("transaction_id").classList.add("is-invalid");
                showFormError(msg + " Click the \u21BB button next to Transaction ID to generate a new one, or type a different ID.");
            } else {
                showFormError(msg);
            }
            return;
        }

        document.getElementById("transaction_id").classList.remove("is-invalid");
        renderPredictionResult(data);
        // Generate a fresh Transaction ID so the user can test another immediately
        document.getElementById("transaction_id").value = generateUniqueTxnId();

        if (data.is_fraud) {
            showGlobalNotification(
                `<strong>Fraud Alert!</strong> Transaction <strong>${escapeHtml(data.transaction_id)}</strong> (${formatCurrency(data.amount)}) was flagged as <strong>Fraudulent</strong> with ${data.fraud_probability.toFixed(1)}% risk. An alert has been added to Fraud Alerts.`,
                "danger"
            );
        } else if (data.is_suspicious) {
            showGlobalNotification(
                `<strong>Suspicious Activity Notice:</strong> Transaction <strong>${escapeHtml(data.transaction_id)}</strong> has <strong>${escapeHtml(data.risk_level)} Risk</strong> (${data.fraud_probability.toFixed(1)}%) and was queued for review.`,
                "warning"
            );
        }

        // Refresh global pending alert count badge
        const dashRes = await fetch("/api/dashboard");
        if (dashRes.ok) {
            const dashData = await dashRes.json();
            updateAlertBadges(dashData.summary.pending_alerts);
        }
    } catch (err) {
        showFormError("Network error while contacting prediction service.");
    } finally {
        predictBtn.disabled = false;
        predictBtn.innerHTML = '<i class="bi bi-cpu me-1"></i> Predict Transaction Status';
    }
}

function renderPredictionResult(data) {
    document.getElementById("resultPlaceholder").classList.add("d-none");
    document.getElementById("resultPanel").classList.remove("d-none");

    const banner = document.getElementById("resultStatusBanner");
    const labelEl = document.getElementById("resPredictionLabel");
    const iconEl = document.getElementById("resStatusIcon");

    if (data.is_fraud) {
        banner.className = "rounded-3 p-3 mb-3 border border-danger bg-danger-subtle text-danger";
        labelEl.textContent = "Fraudulent Transaction";
        iconEl.innerHTML = '<i class="bi bi-shield-exclamation"></i>';
    } else {
        banner.className = "rounded-3 p-3 mb-3 border border-success bg-success-subtle text-success";
        labelEl.textContent = "Genuine Transaction";
        iconEl.innerHTML = '<i class="bi bi-shield-check"></i>';
    }

    document.getElementById("resFraudProb").textContent = `${Number(data.fraud_probability).toFixed(2)}%`;
    document.getElementById("resConfidence").textContent = `${Number(data.confidence).toFixed(2)}%`;

    document.getElementById("resRiskBadge").outerHTML = `<span id="resRiskBadge" class="status-pill ${
        data.risk_level === "High" ? "pill-high" : data.risk_level === "Medium" ? "pill-medium" : "pill-low"
    }">${escapeHtml(data.risk_level)} Risk</span>`;

    const riskBar = document.getElementById("resRiskBar");
    const pct = Math.max(4, Math.min(100, Number(data.fraud_probability)));
    riskBar.style.width = `${pct}%`;
    riskBar.className = "progress-bar " + (
        data.risk_level === "High" ? "bg-danger" : data.risk_level === "Medium" ? "bg-warning" : "bg-success"
    );

    document.getElementById("sumTxnId").textContent = data.transaction_id;
    document.getElementById("sumAmount").textContent = formatCurrency(data.amount);
    document.getElementById("sumTime").textContent = `${Number(data.transaction_time).toFixed(1)}s`;
    document.getElementById("sumAlertStatus").innerHTML = renderAlertStatusBadge(data.alert_status);
    document.getElementById("sumModelName").textContent = data.model_name || "Random Forest";

    document.getElementById("resShapExplanation").innerHTML = renderShapExplanation(data.explanation);

    const emailBox = document.getElementById("resEmailNotice");
    const email = data.email_notification;
    if (email) {
        emailBox.className = "small mb-3 alert py-2 " + (
            email.status === "Sent" ? "alert-success" : email.status === "Failed" ? "alert-danger" : "alert-secondary"
        );
        emailBox.innerHTML = `<i class="bi bi-envelope me-1"></i><strong>Admin email ${escapeHtml(email.status)}</strong>`
            + (email.recipient ? ` &rarr; ${escapeHtml(email.recipient)}` : "")
            + `<div class="text-muted">${escapeHtml(email.detail || "")}</div>`;
    } else {
        emailBox.className = "d-none";
    }
}

/* ---------------- Batch CSV transaction upload ---------------- */

document.addEventListener("DOMContentLoaded", function () {
    document.getElementById("batchUploadForm")?.addEventListener("submit", handleBatchUpload);
});

async function handleBatchUpload(event) {
    event.preventDefault();
    const fileInput = document.getElementById("batchCsvFile");
    const btn = document.getElementById("batchUploadBtn");
    const errBox = document.getElementById("batchErrorBox");
    errBox.classList.add("d-none");

    if (!fileInput.files.length) {
        errBox.textContent = "Please choose a CSV file first.";
        errBox.classList.remove("d-none");
        return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    btn.disabled = true;
    btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Scoring transactions...';

    try {
        const res = await fetch("/api/transactions/batch-upload", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) {
            errBox.textContent = data.error || "Batch upload failed.";
            errBox.classList.remove("d-none");
            return;
        }
        renderBatchResults(data);
        fileInput.value = "";

        const dashRes = await fetch("/api/dashboard");
        if (dashRes.ok) {
            updateAlertBadges((await dashRes.json()).summary.pending_alerts);
        }
    } catch (err) {
        errBox.textContent = "Network error while uploading the CSV file.";
        errBox.classList.remove("d-none");
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="bi bi-upload me-1"></i> Upload &amp; Predict';
    }
}

function renderBatchResults(data) {
    document.getElementById("batchResults").classList.remove("d-none");
    document.getElementById("batchTotal").textContent = data.total_processed;
    document.getElementById("batchGenuine").textContent = data.genuine_count;
    document.getElementById("batchFraud").textContent = data.fraud_count;
    document.getElementById("batchSuspicious").textContent = data.suspicious_count;

    const email = data.email_notification;
    const emailEl = document.getElementById("batchEmailNotice");
    emailEl.innerHTML = email
        ? `<i class="bi bi-envelope me-1"></i>Admin alert email: <strong>${escapeHtml(email.status)}</strong> &mdash; ${escapeHtml(email.detail || "")}`
        : "";

    document.getElementById("batchResultsBody").innerHTML = (data.transactions || []).map((row) => `
        <tr>
            <td class="fw-semibold">${escapeHtml(row.transaction_id)}</td>
            <td>${formatCurrency(row.amount)}</td>
            <td>${renderPredictionBadge(row.prediction)}</td>
            <td>${renderRiskBadge(row.risk_level)}</td>
            <td>${Number(row.fraud_probability).toFixed(2)}%</td>
            <td><button type="button" class="btn btn-sm btn-soft-blue" onclick="openTransactionDetail(${row.id})">Explain</button></td>
        </tr>
    `).join("");

    if (data.fraud_count > 0) {
        showGlobalNotification(
            `<strong>Batch Fraud Alert:</strong> ${data.fraud_count} of ${data.total_processed} uploaded transactions were flagged as Fraudulent.`,
            "danger"
        );
    }
}

