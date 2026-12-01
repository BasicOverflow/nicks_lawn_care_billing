# Nick's Lawn Care Billing

FastAPI + static UI for OCR sheet ingest and monthly PDF invoices. Sheet OCR uses **gpt-5.4-mini** via the OpenAI Responses API. Data lives in homelab **Postgres Fast** and **MinIO Fast**. Email uses SMTP (Gmail app password or self-hosted docker-mailserver).

## Layout

```
app/                 # FastAPI (db, storage, emailer, routes, billing)
ocr/                 # OpenAI Responses OCR (extract_sheet)
static/              # data.html, billing.html, css, js
deploy/
  Dockerfile
  docker-compose.yml
  install.sh              # Proxmox paste-install (home-media LXC)
  bootstrap-ct.sh
  defaults.env
  nicks-billing.service
  mailserver/             # compose profile + DNS notes
ground_truth/        # sample sheets (optional, gitignored)
run.py
requirements.txt
.env.example
```

## Pages

- **Data** (`/data`) — type mow/hedge prices and contacts.
- **Billing / Work** (`/billing`) — photograph work-completed sheets → review → **Send to datastore** → generate PDFs → download / email.
- Header: global progress bar for OCR / bills / email.

## Environment

Copy `.env.example` → `.env` and fill secrets:

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | OpenAI key for sheet OCR |
| `OPENAI_OCR_MODEL` | Default `gpt-5.4-mini` |
| `DATABASE_URL` | Postgres Fast, DB `nicks_billing` |
| `S3_*` | MinIO Fast endpoint + keys + bucket `nicks-lawn-billing` |
| `SMTP_*` | Submission host / user / app password |

## Local (Windows)

```powershell
py -3 -m pip install -r requirements.txt
py -3 scripts\ensure_infra.py   # create DB + schema + S3 bucket
py -3 -m pytest                 # offline unit tests (no Postgres/OCR/SMTP)
py -3 run.py                    # http://127.0.0.1:8787
```

1. Open **Work** → pick the billing month (month the work was done) → upload sheet photos → review → **Send to datastore**.
2. **Generate PDFs** → Download mail PDF / tax Excel. Email when SMTP is configured.

## Docker Compose

From the repo root (or `deploy/`):

```bash
cp .env.example .env   # edit
docker compose -f deploy/docker-compose.yml up -d --build
```

App listens on **8787**. The container must reach Postgres `:5433`, MinIO `:9000`, and the public OpenAI API.

## LXC on home-media

Same pattern as Lexis Markets CT **117**: root on **home-media** (`10.0.0.20`) runs `deploy/install.sh`, which `pct create`s an unprivileged Debian 12 CT and starts systemd inside it. No Docker in the guest. Defaults: CT **118**, hostname `nicks-billing`, `10.0.0.60:8787`.

Put secrets on the Proxmox host first (not in git):

```bash
# /root/nicks-billing.env  — copy from .env.example and fill S3 / SMTP / OPENAI_API_KEY
```

Redeploy replaces the whole app in CT 118 and restarts the service. It does not copy files one by one. Re-running skips `pct create`.

From a tree already on the Proxmox host:

```bash
SRC_DIR=/root/nicks-billing-src bash /root/nicks-billing-src/deploy/install.sh
```

From the Gitea mirror of [BasicOverflow/nicks_lawn_care_billing](https://github.com/BasicOverflow/nicks_lawn_care_billing):

```bash
bash -c "$(curl -fsSL http://10.0.0.52:3000/admin/nicks_lawn_care_billing/raw/branch/main/deploy/install.sh)"
```

The guest keeps `/etc/nicks-billing.env`. Sheet photos, gold labels, and `.env` are not copied in.

```bash
pct exec 118 -- systemctl status nicks-billing
pct exec 118 -- journalctl -u nicks-billing -f
```

## OCR package

Photos are work-completed sheets only. Mowing prices, hedge prices, and contact
details are typed on the Data page. OCR sends each photo to OpenAI with
`detail=original`, high verbosity, and structured JSON for the review table.
An optional gap pass asks again for known roster names still missing a work row.

Defaults from ablation on `IMG_4196` (fair score = gold rows that have work days):
`gpt-5.4-mini` + long-edge **5600** + full-page strategy ≈ **100% client / 96% day** in ~50s.
`gpt-5.4` full page hit **100%/100%** but ~4 minutes. Half-page crops hurt day recall.

```powershell
py -3 scripts\bench_ocr_ablation.py
```

```python
import ocr
sheet = ocr.extract_sheet("photo.jpg", sheet_kind="work")
```

Model default: `gpt-5.4-mini` (`OPENAI_OCR_MODEL`). Image edge: `NINI_IMAGE_EDGE=5600`.
