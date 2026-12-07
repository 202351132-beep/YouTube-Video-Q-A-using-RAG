FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ytqa ./ytqa
COPY web ./web

# Optional: YTQA_BACKEND=ollama, hf (needs HF_TOKEN), groq, openai. Default needs no key.
ENV YTQA_BACKEND=extractive
EXPOSE 8000
CMD ["uvicorn", "ytqa.web:app", "--host", "0.0.0.0", "--port", "8000"]
