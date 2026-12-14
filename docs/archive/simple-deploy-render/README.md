# Archived: simple-deploy design for Supabase + Render

These two files are kept unchanged, for the record. They describe the first deployment design of the
simple-deploy branch (Flask on Render, Postgres on Supabase). That design was replaced by Oracle Cloud
(migration plan v3): one VM with Docker Compose, Caddy, gunicorn and Postgres in a container.

- `render.yaml`: Render Blueprint (gunicorn parameters reused in the `Dockerfile`).
- `DEPLOY_SIMPLE.md`: Render and Supabase runbook. Its relative links point to the old locations.

Do not use them to deploy. Current deployment: `.github/workflows/deploy.yml` and `README.md`.
