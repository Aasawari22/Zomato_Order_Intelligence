(.venv) PS E:\Capstone Project AIML IIT Patna\Zomato_Order_Intelligence> git diff -- .dockerignore Dockerfile requirements.txt
diff --git a/.dockerignore b/.dockerignore
index e69de29..0549c04 100644
--- a/.dockerignore
+++ b/.dockerignore
@@ -0,0 +1,27 @@
+
+# Git history
+.git/
+
+# Python environments and caches
+.venv/
+venv/
+env/
+__pycache__/
+*.py[cod]
+.pytest_cache/
+.mypy_cache/
+.ruff_cache/
+
+# Secrets and local configuration
+.env
+.env.*
+
+# Generated runtime data
+logs/
+chroma_store/
+
+# Local editor and OS files
+.vscode/
+.ipynb_checkpoints/
+.DS_Store
+Thumbs.db
diff --git a/Dockerfile b/Dockerfile
index e69de29..b92835e 100644
--- a/Dockerfile
+++ b/Dockerfile
@@ -0,0 +1,22 @@
+
+FROM python:3.12-slim
+
+WORKDIR /app
+
+# Python runtime settings
+ENV PYTHONDONTWRITEBYTECODE=1
+ENV PYTHONUNBUFFERED=1
+
+# Install dependencies first for better Docker layer caching
+COPY requirements.txt .
+
+RUN pip install --no-cache-dir -r requirements.txt
+
+# Copy project files
+COPY . .
+
+# FastAPI application port
+EXPOSE 8000
+
+# Start the API server
+CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
diff --git a/requirements.txt b/requirements.txt
index a1c5335..0930dc8 100644
--- a/requirements.txt
+++ b/requirements.txt
@@ -1,10 +1,29 @@
-sentence-transformers==5.1.2
-chromadb==1.3.5
-langchain-text-splitters==1.0.0
-rank-bm25==0.2.2
-transformers==4.57.6
+# Core data processing
+numpy==2.5.5
+pandas==3.1.2
+scipy==1.18.1
+
+# Machine learning
+scikit-learn==1.9.1
+imbalanced-learn==0.14.2
+xgboost==3.4.1
+shap==0.54.1
+joblib==1.6.0
+
+# CPU-only PyTorch
+--extra-index-url https://download.pytorch.org/whl/cpu
+torch==2.15.0+cpu
+
+# API and validation
 fastapi==0.115.14
 uvicorn==0.56.0
+pydantic==2.14.4
 httpx==0.29.0
-pydantic==2.14.4
\ No newline at end of file
+
+# Retrieval and language models
+chromadb==1.3.5
+sentence-transformers==5.1.2
+transformers==4.57.6
+rank-bm25==0.2.2
+langchain-text-splitters==1.0.0
(.venv) PS E:\Capstone Project AIML IIT Patna\Zomato_Order_Intelligence> FROM python:3.12-slim

WORKDIR /app

# Python runtime settings
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install dependencies first for better Docker layer caching
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# FastAPI application port
EXPOSE 8000

# Start the API server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
