# Deploying to Streamlit Cloud

Your Personal Finance Categorizer is now ready for one-click deployment!

## 1. Prepare Repository
We have already:
- ✅ Updated `src/frontend/app.py` to work without the backend API (Standalone Mode).
- ✅ Updated `.gitignore` to include the trained model (`models/model_natural.joblib`).
- ✅ Updated `requirements.txt` with all dependencies.

## 2. Push to GitHub
Run these commands in your terminal to push your changes:

```bash
git add .
git commit -m "Prepare for Streamlit deployment"
git push origin main
```

*(If you haven't set up a remote repo yet, create one on GitHub and follow their instructions to push).*

## 3. Deploy on Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/).
2. Click **"New app"**.
3. Select your GitHub repository.
4. **Main file path**: Enter `src/frontend/app.py`
5. Click **"Deploy!"**.

## 4. How it Works in the Cloud
- The app will detect that the API server is not running.
- It will automatically switch to **Standalone Mode**.
- It will load `models/model_natural.joblib` directly from the repository.
- You can upload your CSV files and categorize them instantly!

## Troubleshooting
- **Model not found?** Make sure `models/` folder is in your GitHub repo. We updated `.gitignore` to allow this.
- **Dependencies?** Streamlit Cloud automatically installs everything from `requirements.txt`.
