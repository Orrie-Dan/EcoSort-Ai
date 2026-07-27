# EcoSort AI — Frontend

React + TypeScript ML operations dashboard for EcoSort AI.

## Stack

- Vite
- React 19 + TypeScript
- Tailwind CSS 4
- React Router
- Axios
- Recharts
- Lucide icons

## Setup

```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

The app runs on [http://localhost:3000](http://localhost:3000) by default.

Ensure the FastAPI backend is running (typically `http://127.0.0.1:8000`) and that `VITE_API_URL` matches it. Backend CORS should allow the frontend origin.

## Scripts

| Command | Description |
| --- | --- |
| `npm run dev` | Start Vite dev server |
| `npm run build` | Typecheck and production build |
| `npm run preview` | Preview production build |

## Pages

- **Dashboard** — model health, runtime metrics, charts
- **Prediction** — image upload and classification
- **Training** — dataset upload and retraining controls
- **Model Info** — architecture, classes, evaluation metrics
