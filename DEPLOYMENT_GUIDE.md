# Deployment Guide

## Option 1: Streamlit Cloud (Recommended)

### Steps:
1. **Push to GitHub**: Ensure your code is on GitHub (public repository)
2. **Go to Streamlit Cloud**: Visit [share.streamlit.io](https://share.streamlit.io)
3. **Sign in**: Use your GitHub account
4. **Deploy App**:
   - Repository: `YOUR_USERNAME/urdu-roman-nmt`
   - Branch: `main`
   - Main file path: `app/streamlit_app.py`
5. **Configure**:
   - Add secrets for any API keys (if needed)
   - Set Python version: 3.8
6. **Deploy**: Click "Deploy!"

### Requirements:
- Your `requirements.txt` must include all dependencies
- App must work with the free tier (limited resources)

## Option 2: Hugging Face Spaces

### Steps:
1. **Create Space**: Go to [huggingface.co/spaces](https://huggingface.co/spaces)
2. **Choose**: Streamlit template
3. **Upload Files**:
   - Upload your `app/streamlit_app.py`
   - Upload `requirements.txt`
   - Upload model files (or use Git LFS for large files)
4. **Configure**: Set up the space settings
5. **Deploy**: Push to the space

## Option 3: Google Colab (For Demo)

### Steps:
1. **Create Colab Notebook**: [colab.research.google.com](https://colab.research.google.com)
2. **Add Code**:
```python
# Install dependencies
!pip install streamlit

# Clone your repo
!git clone https://github.com/YOUR_USERNAME/urdu-roman-nmt.git
!cd urdu-roman-nmt

# Run Streamlit
!streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0
```
3. **Share**: Use Colab's sharing features

## Model File Considerations

### For Cloud Deployment:
- **Option A**: Include model files in repository (if < 100MB)
- **Option B**: Use cloud storage (AWS S3, Google Drive) and download in app
- **Option C**: Use Hugging Face Hub for model storage

### Example for downloading model:
```python
import requests
import os

def download_model_if_needed():
    if not os.path.exists("runs/baseline/best.ckpt"):
        # Download from cloud storage
        url = "YOUR_MODEL_URL"
        response = requests.get(url)
        with open("runs/baseline/best.ckpt", "wb") as f:
            f.write(response.content)
```

## Performance Optimization

### For Production:
1. **Model Optimization**:
   - Use model quantization
   - Implement caching for repeated translations
   - Add batch processing for multiple inputs

2. **UI Improvements**:
   - Add loading indicators
   - Implement error handling
   - Add input validation

3. **Monitoring**:
   - Add usage analytics
   - Implement error logging
   - Set up health checks

## Cost Considerations

### Free Tiers:
- **Streamlit Cloud**: Free for public repos, limited resources
- **Hugging Face Spaces**: Free tier available
- **Google Colab**: Free with usage limits

### Paid Options:
- **AWS/GCP/Azure**: For high-traffic applications
- **Streamlit Cloud Pro**: For private repos and more resources
