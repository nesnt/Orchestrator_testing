# UMKM 3D AI Agent Orchestrator (`be_orchetrator`)

Backend Orchestrator berbasis **LangGraph (`StateGraph`) + FastAPI + Supabase (`THREEPROJECTKM`) + Google Gemini** untuk mengatur ekosistem kerja **7 AI Agent UMKM** dan menggerakkan karakter di dunia 3D secara *real-time*.

---

## 1. Katalog 7 AI Agent (Sinkron dengan Supabase `public.agents`)

| ID | Agent Code | Nama | Kategori | Node Ruangan 3D | Tugas Nyata |
|---|---|---|---|---|---|
| `1` | `kasir_agent` | Agen Kasir | Keuangan | `Room_Finance` | Membaca teks / foto nota (*vision*) & mencatat ke `transactions` + `transaction_items` (otomatis potong stok via trigger DB). |
| `5` | `akuntan_agent` | Agen Akuntan | Keuangan | `Room_Finance` | Rekap pemasukan, pengeluaran, dan arus kas bersih harian & 7 hari terakhir ke `generated_content`. |
| `3` | `gudang_agent` | Agen Gudang | Operasional | `Room_Stock` | Audit produk di bawah stok minimum (`is_low_stock`) & membuat draf PO ke supplier (dengan *approval*). |
| `2` | `copywriter_agent` | Agen Copywriter | Pemasaran | `Room_Marketing` | Membuat caption Instagram, pesan broadcast WhatsApp, dan desain poster (`Imagen` / SVG Studio). |
| `6` | `promo_agent` | Agen Promo | Pemasaran | `Room_Marketing` | Menghitung skema diskon aman (`promo_price > cost_price`) agar margin selalu positif. |
| `4` | `balas_chat_agent` | Agen Balas Chat | Pemasaran | `Room_Service` | Menjawab pertanyaan pelanggan berdasarkan harga & ketersediaan stok nyata. |
| `7` | `analis_agent` | Agen Analis | Analisis | `Room_HR` | Menganalisis tren omzet mingguan, produk potensial, dan rekomendasi taktis bisnis. |

---

## 2. Cara Menjalankan

1. Salin `.env.example` menjadi `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Isi kredensial di `.env`:
   - `SUPABASE_SERVICE_ROLE_KEY`: Ambil dari **Supabase Dashboard (`THREEPROJECTKM`) -> Settings -> API -> Secret / `service_role` key** *(atau kirimkan header `Authorization: Bearer <supabase_user_jwt>` dari frontend)*.
   - `GEMINI_API_KEY`: API key dari Google AI Studio.
3. Jalankan server FastAPI:
   ```powershell
   uv run be-orchestrator
   ```
   - **Swagger UI (Testing Interaktif):** http://localhost:8000/docs
   - **Health Check:** http://localhost:8000/health

---

## 3. Integrasi ke Project Visual 3D (Dual Real-Time Sync)

Backend ini menyinkronkan animasi & status karakter 3D melalui **2 jalur sekaligus**:

1. **Supabase Realtime (Otomatis tanpa ubah kode 3D lama):**
   Setiap perpindahan kerja agent langsung meng-update tabel `public.agent_live_status` (`idle` | `working` | `waiting_approval` | `resting`) dan `public.agent_tasks` yang sudah terdaftar di publikasi `supabase_realtime`.
2. **WebSocket Granular Stream (`WS /ws/3d-events/{business_id}`):**
   Mengirimkan koreografi detail antar-ruangan seperti `run.started`, `agent.handoff` (`from room_node` → `target_room_node`), `agent.state_changed` (`walking_to`, `working`, `talking`, `waiting_approval`), `approval.required`, `artifact.created`, dan `run.completed`.

### Contoh Skenario Demo Juri (`Toko Demo 3UMKM`: `dda7f77a-e926-47a8-ae30-18de86412633`)
- **Kolaborasi Kasir → Gudang (+ Approval):**
  `POST /api/v1/orchestrate` dengan pesan: *"Catat penjualan 10 botol Kopi Susu Gula Aren hari ini, lalu cek apakah ada stok bahan baku di gudang yang menipis."*
- **Kolaborasi Analis → Promo → Copywriter:**
  `POST /api/v1/orchestrate` dengan pesan: *"Analisis performa penjualan minggu ini, usulkan diskon yang aman secara margin untuk stok berlebih, lalu buatkan caption dan posternya."*
- **Tes Koreografi 3D Tanpa Kuota LLM:**
  `POST /api/v1/businesses/dda7f77a-e926-47a8-ae30-18de86412633/demo/simulate-3d`
- **Reset Semua Karakter ke Idle Sebelum Giliran Juri Berikutnya:**
  `POST /api/v1/businesses/dda7f77a-e926-47a8-ae30-18de86412633/demo/reset-status`
