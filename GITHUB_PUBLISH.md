# Publish SprintVision HPC to GitHub

1. Create a new empty repository on https://github.com/new named `sprintvision-hpc`.
2. Do not initialize it with a README, .gitignore, or license because this folder already contains project files.
3. In PowerShell, change directory to this extracted folder, then run:

```powershell
git init -b main
git add .
git status
git commit -m "Initial SprintVision HPC release"
git remote add origin https://github.com/YOUR-USERNAME/sprintvision-hpc.git
git push -u origin main
```

4. Replace `YOUR-USERNAME` with your GitHub username. Git Credential Manager may open a browser to sign in.
5. Copy the repository URL into the report's Code Availability section.

## Before pushing

- Check `git status` before committing.
- Do not upload sprint videos, exported videos, model weights, `.env` files, secrets, or virtual environments.
- The `.gitignore` excludes common generated files and local secrets.
- The benchmark has not been run on the target PC; do not add invented performance results.
