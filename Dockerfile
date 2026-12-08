FROM python:3.11-slim

# System deps for OCR + PDF rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-fra \
    poppler-utils \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY privacy_launcher.py test_privacy_launcher.py entreprise_privacy.py entreprise_design.py entreprise_preflight.py app.py entreprise_identity.py entreprise_schema.py entreprise_catalogue.py entreprise.py entreprise_subscription.py entreprise_promo.py entreprise_billing.py report_pdf.py reduction_2026.py test_regression_semantics.py test_reduction_2026.py test_entreprise_subscription.py test_entreprise_identity.py test_entreprise_billing.py test_entreprise_report.py test_entreprise_design.py test_entreprise_privacy.py ./
RUN python -m compileall -q entreprise_privacy.py entreprise_design.py entreprise_preflight.py app.py entreprise_identity.py entreprise_schema.py entreprise_catalogue.py entreprise.py entreprise_subscription.py entreprise_promo.py entreprise_billing.py report_pdf.py reduction_2026.py && python -m unittest test_regression_semantics test_reduction_2026 test_entreprise_subscription test_entreprise_identity test_entreprise_billing test_entreprise_report test_entreprise_design test_entreprise_privacy test_privacy_launcher
EXPOSE 10000

CMD ["bash", "-lc", "if [ \"$ENTREPRISE_PREFLIGHT_READONLY\" = 1 ]; then timeout 25s python -u entreprise_preflight.py || echo preflight-incomplete; fi; exec python privacy_launcher.py run app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true --server.disconnectedSessionTTL=0 --server.fileWatcherType=none --browser.gatherUsageStats=false --theme.base=light --theme.primaryColor=#117a75 --theme.backgroundColor=#f6f9fa --theme.secondaryBackgroundColor=#edf6f5 --theme.textColor=#15354a"]

ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
