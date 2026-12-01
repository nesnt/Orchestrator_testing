# Catatan Progress Pengembangan `be_orchetrator`

**Tanggal:** 30 November 2026  
**Proyek:** Backend AI Agent Orchestrator UMKM (`be_orchetrator`)  
**Database Terhubung:** Supabase `THREEPROJECTKM` (`https://ztcnhzzcnskfausihjwm.supabase.co`)

---

## 1. Keputusan Produk & Arsitektur (Hasil *Requirement Alignment*)

- **Tujuan Utama:** Menyediakan "otak" pengatur kerja AI Agent untuk ekosistem bisnis UMKM yang terhubung secara *real-time* dengan visualisasi dunia & karakter 3D untuk kebutuhan demo juri.
- **Pola Orkestrasi:** Satu pintu masuk utama (**Manager / Planner Agent**) berbasis **LangGraph (`StateGraph`)** yang menerima perintah teks maupun foto nota, memecah tugas secara berantai (maksimal 5 langkah), meneruskan konteks antar-agent, dan merangkum hasilnya lewat node **Synthesizer**.
- **Ruang Lingkup Katalog Agent (7 Agent Aktif di 4 Divisi):**
  *(Role Penagih dan Penjadwal dihapus agar fokus pada skema inti `THREEPROJECTKM`)*
  1. **Keuangan:**
     - `kasir_agent` (*Agen Kasir* — `Room_Finance`): Ekstraksi transaksi pemasukan/pengeluaran dari chat atau foto nota (*Gemini Vision*), mencatat ke `transactions` & `transaction_items` (otomatis mengurangi stok via trigger DB `trg_items_adjust_stock`).
     - `akuntan_agent` (*Agen Akuntan* — `Room_Finance`): Menyusun laporan arus kas & rekap keuangan harian serta 7 hari terakhir ke `generated_content`.
  2. **Operasional:**
     - `gudang_agent` (*Agen Gudang* — `Room_Stock`): Memantau produk di bawah batas minimum (`is_low_stock`) dan menyiapkan draf PO restock ke supplier.
  3. **Pemasaran:**
     - `copywriter_agent` (*Agen Copywriter* — `Room_Marketing`): Menulis caption Instagram, pesan broadcast WhatsApp, dan merender desain poster (`Imagen` dengan *fallback* otomatis ke SVG Studio agar bebas *error* saat demo).
     - `promo_agent` (*Agen Promo* — `Room_Marketing`): Merancang diskon/bundling dengan kalkulasi margin aman (`promo_price > cost_price`).
     - `balas_chat_agent` (*Agen Balas Chat* — `Room_Service`): Menjawab pertanyaan umum pelanggan berdasarkan data produk & ketersediaan stok nyata.
  4. **Analisis:**
     - `analis_agent` (*Agen Analis* — `Room_HR`): Menganalisis tren omzet mingguan, produk potensial, risiko kehabisan stok, dan saran strategi bisnis.
- **Human-in-the-Loop (HITL):** Mendukung `autonomy_mode` (`ask_first` vs `allow_all`) pada tabel `agent_preferences`. Aksi sensitif (pencatatan kas di mode `ask_first` dan PO restock supplier) berhenti di status `awaiting_approval` sampai disetujui pemilik bisnis.

---

## 2. Daftar Pekerjaan yang Sudah Selesai (`[x] Done`)

### A. Inisialisasi Proyek & Dependency
- [x] Setup proyek Python 3.14 menggunakan `uv` (`pyproject.toml` & `uv.lock`).
- [x] Instalasi & konfigurasi paket utama: `fastapi`, `uvicorn[standard]`, `langgraph`, `langchain-core`, `langchain-google-genai`, `google-genai`, `supabase==2.34.1` (pinned), `pydantic-settings`, `python-multipart`, dan `pytest`.
- [x] Pembuatan template konfigurasi `.env.example` dan pengamanan `.gitignore`.

### B. Sinkronisasi Database Supabase (`THREEPROJECTKM`)
- [x] Audit penuh skema existing `THREEPROJECTKM` (`businesses`, `agent_preferences`, `agents`, `business_agents`, `agent_live_status`, `agent_tasks`, `products`, `transactions`, `transaction_items`, `generated_content`, `chat_sessions`, `chat_messages`).
- [x] Update `public.agent_categories` menjadi 4 divisi (`Keuangan`, `Operasional`, `Pemasaran`, `Analisis`) dan sinkronisasi 7 baris agent pada `public.agents` beserta `agent_skills`.
- [x] Backfill otomatis `public.business_agents` dan `public.agent_live_status` (`idle`) untuk seluruh bisnis yang sudah ada (termasuk `Toko Demo 3UMKM` & `Kopi & Roti Senja`).
- [x] Penyimpanan skrip SQL referensi di `sql/01_seed_7_catalog_agents.sql`.

### C. Engine LangGraph, Specialist Agents, & 3D Event Bus
- [x] Implementasi repository Supabase (`src/be_orchestrator/db/supabase_client.py`) dengan dukungan ganda: `SUPABASE_SERVICE_ROLE_KEY` maupun forwarding `Bearer JWT` user.
- [x] Implementasi **Dual 3D Sync** (`src/be_orchestrator/ws/event_bus.py`):
  - Sinkronisasi otomatis ke tabel `public.agent_live_status` & `public.agent_tasks` (**Supabase Realtime**).
  - Broadcast event koreografi 3D granular (`run.started`, `agent.handoff` antar `room_node`, `agent.state_changed`, `approval.required`, `approval.resolved`, `artifact.created`, `run.completed`) via WebSocket `WS /ws/3d-events/{business_id}`.
- [x] Implementasi ke-7 node specialist agent & eksekutor persetujuan HITL (`src/be_orchestrator/agents/specialists.py` & `src/be_orchestrator/agents/llm.py`).
- [x] Implementasi `StateGraph` LangGraph (`src/be_orchestrator/orchestrator/graph.py`).

### D. REST API, Demo Utilities, & Pengujian
- [x] Pembuatan endpoint lengkap di `src/be_orchestrator/api/routes.py`:
  - `POST /api/v1/orchestrate` (JSON + base64 nota)
  - `POST /api/v1/orchestrate/upload` (Multipart upload file foto nota)
  - `GET /api/v1/businesses` & `GET /api/v1/businesses/{business_id}/context`
  - `PATCH /api/v1/businesses/{business_id}/agents/{agent_code}` (Toggle aktif/nonaktif agent)
  - `PATCH /api/v1/businesses/{business_id}/preferences` (Ubah `autonomy_mode` & `tone`)
  - `GET /api/v1/businesses/{business_id}/tasks` & `POST /api/v1/tasks/{task_id}/decide` (Approve / Reject HITL)
  - `POST /api/v1/businesses/{business_id}/demo/simulate-3d` (Tes pergerakan 3D tanpa kuota LLM)
  - `POST /api/v1/businesses/{business_id}/demo/reset-status` (Reset semua karakter ke `idle`)
- [x] Pembuatan & eksekusi *automated test suite* (`tests/test_orchestrator.py`) — **3/3 test passed**.
- [x] **Pengujian Live End-to-End (Gemini + Supabase `THREEPROJECTKM` + WebSocket 3D):**
  - Dukungan `SUPABASE_SECRET_KEY` (`sb_secret_...`) modern.
  - Mekanisme **Multi-Model Auto-Fallback** (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-3.8-flash`) agar tahan terhadap lonjakan `503 UNAVAILABLE` saat demo.
  - Kompatibilitas penuh constraint Postgres `agent_tasks_check` (`requires_approval = true` saat `awaiting_approval`) dan relasi metadata `agents`.
  - Teruji sukses `200 OK` pada 3 alur kolaborasi multi-agent nyata:
    1. `kasir_agent` → `gudang_agent` (+ antrean *approval* HITL & resolusi `/decide`)
    2. `promo_agent` → `copywriter_agent` (+ render aset poster `/assets/poster_*.svg` `HTTP 200`)
    3. `akuntan_agent` → `analis_agent` (+ penyimpanan laporan di `public.generated_content`)

---

## 3. Struktur File Proyek Saat Ini

```text
be_orchetrator/
├── .env.example
├── pyproject.toml
├── README.md
├── PROGRESS.md
├── sql/
│   └── 01_seed_7_catalog_agents.sql
├── src/
│   └── be_orchestrator/
│       ├── __init__.py
│       ├── config.py
│       ├── main.py
│       ├── schemas.py
│       ├── agents/
│       │   ├── llm.py
│       │   └── specialists.py
│       ├── api/
│       │   ├── deps.py
│       │   └── routes.py
│       ├── db/
│       │   └── supabase_client.py
│       ├── orchestrator/
│       │   ├── state.py
│       │   └── graph.py
│       └── ws/
│           └── event_bus.py
└── tests/
    └── test_orchestrator.py
```

---

## 4. Langkah Selanjutnya (To-Do Sebelum Demo Juri)

- [ ] Mengisi `SUPABASE_SERVICE_ROLE_KEY` dan `GEMINI_API_KEY` pada file `.env` lokal.
- [ ] Menjalankan `uv run be-orchestrator` dan menguji alur *live* dengan akun `Toko Demo 3UMKM` (`dda7f77a-e926-47a8-ae30-18de86412633`) melalui `http://localhost:8000/docs`.
- [ ] Menghubungkan UI chat & tombol *Approve/Reject* di project frontend 3D ke `POST /api/v1/orchestrate` serta `WS /ws/3d-events/{business_id}`.
