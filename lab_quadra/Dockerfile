FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends poppler-utils tesseract-ocr tesseract-ocr-fra && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY lab_quadra/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY lab_quadra/app.py /app/lab_quadra/app.py
COPY lab_quadra/silae.py /app/lab_quadra/silae.py
COPY lab_quadra/report_pdf.py /app/lab_quadra/report_pdf.py
COPY lab_quadra/reduction_2026.py /app/lab_quadra/reduction_2026.py
COPY lab_quadra/test_regression_semantics.py /app/lab_quadra/test_regression_semantics.py
COPY lab_quadra/test_reduction_2026.py /app/lab_quadra/test_reduction_2026.py
COPY lab_quadra/quadra_validation.py lab_quadra/entreprise_design.py lab_quadra/report_pdf_validation.py lab_quadra/reduction_validation.py /app/lab_quadra/
RUN python -m compileall -q lab_quadra && python -c 'from lab_quadra.silae import parse_text; assert callable(parse_text)' && python -m unittest lab_quadra.test_regression_semantics lab_quadra.test_reduction_2026
CMD ["sh","-c","streamlit run lab_quadra/app.py --server.address 0.0.0.0 --server.port ${PORT:-10000} --server.headless true --server.disconnectedSessionTTL 0 --browser.gatherUsageStats false"]
