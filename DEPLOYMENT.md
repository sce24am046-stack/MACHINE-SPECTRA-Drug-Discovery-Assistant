# Deployment checklist

## Before GitHub

- [ ] Install Python 3.12
- [ ] Install `requirements.txt`
- [ ] Run `python train_model.py`
- [ ] Confirm `models/solubility_model.joblib` exists
- [ ] Run `streamlit run app.py`
- [ ] Test `CCO`
- [ ] Commit the generated model artifact

## GitHub

```bash
git init
git add .
git commit -m "Initial Drug Discovery Assistant"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/MACHINE-SPECTRA-Drug-Discovery-Assistant.git
git push -u origin main
```

## Streamlit Community Cloud

- Connect GitHub
- Create app
- Select the repository
- Branch: `main`
- Entrypoint: `app.py`
- Deploy
- Open the generated `streamlit.app` URL
