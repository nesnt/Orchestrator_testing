# Rencana Implementasi: Bot WhatsApp Terpusat & Halaman Settings

Dokumen ini merangkum rancangan arsitektur, skema database, implementasi backend (`be_orchestrator`), dan implementasi frontend (`3umkm/frontend`) untuk menghadirkan **Bot WhatsApp sebagai akses alternatif Command Center** dengan model **1 Nomor Bot Admin Platform**.

---

## 1. Konsep & Arsitektur Utama

Alih-alih mewajibkan setiap pelaku UMKM membeli/mengatur API WhatsApp dan webhook masing-masing, platform menyediakan **1 Nomor Bot Admin terpusat** yang dikelola oleh backend:

1. **Input Nomor di Web**: User menginput nomor WhatsApp pribadinya di halaman **Setup** (`/setup`) atau **Settings** (`/dashboard/settings`).
2. **Bot Menyapa Duluan**: Backend menyimpan nomor ke database (dinormalisasi ke `628xxx`), lalu **Nomor Admin** langsung mengirim pesan sapaan pertama ke nomor WA user tersebut.
3. **Akses Alternatif Command Center via WA**: User membalas/mengirim perintah teks, foto nota, maupun konfirmasi persetujuan (`SETUJU` / `TOLAK`) langsung lewat chat WhatsApp.
4. **Sinkronisasi Kantor 3D Real-Time**: Karena webhook WA memanggil `run_orchestration()` yang sama dengan website, seluruh event 3D tetap terpancar ke WebSocket (`/ws/3d-events/{business_id}`) dan Supabase Realtime (`agent_live_status`).

```text
[User di Web (/setup atau /dashboard/settings)]
   │  Input nomor WA (0812xxx -> normalisasi 62812xxx)
   ▼
[Backend: POST /api/v1/businesses/{business_id}/whatsapp/connect]
   │  1. Simpan ke Supabase `whatsapp_connections`
   │  2. Kirim pesan sapaan dari 1 Nomor Admin (via Gateway WA)
   ▼
[HP User menerima chat WA dari Nomor Admin]
   │  User balas pesan teks / foto nota / "SETUJU" / "TOLAK"
   ▼
[Gateway WA (Fonnte / WAHA / Meta Cloud)] ──(Webhook POST)──▶ [POST /api/v1/webhooks/whatsapp]
                                                                 │
                                                                 ├─ Lookup `sender` -> `business_id`
                                                                 ├─ Cek pending HITL ("SETUJU" / "TOLAK")
                                                                 ├─ Download foto nota -> base64 (jika ada)
                                                                 └─ Panggil `run_orchestration(..., channel="whatsapp")`
                                                                      │
                                                                      ├─ Emit Event3D ke WebSocket & Supabase Realtime
                                                                      └─ Kirim balasan teks / gambar poster ke WA User
```

---

## 2. Desain Database (Supabase `THREEPROJECTKM`)

Tabel yang sudah tersedia di skema saat ini:
- `whatsapp_connections`: `business_id` (unique), `provider` (`fonnte` | `meta_cloud` | `twilio`), `phone_number`, `status` (`pending` | `connected` | `disconnected` | `error`), `connected_at`, `last_checked_at`.
- `chat_sessions`: memiliki kolom `channel` dengan enum `"web" | "whatsapp"`.
- `agent_preferences`: `autonomy_mode` (`ask_first` | `allow_all`), `tone` (`friendly` | `casual` | `formal`), `work_start`, `work_end`.
- `report_schedules`: `is_active`, `send_time`.
- `business_problems`: daftar kendala prioritas UMKM.

### Penyesuaian Skema yang Disarankan
1. **Unique constraint pada `whatsapp_connections.phone_number`**:
   - Memastikan 1 nomor WA hanya terhubung ke 1 bisnis aktif agar lookup `sender_phone -> business_id` di webhook tidak ambigu.
   - Catatan: Jika suatu bisnis memutus koneksi (`disconnected`) atau mengganti nomor, nomor lama dapat dilepas agar bisa dipakai ulang bila diperlukan.
2. **Opsional verifikasi (jika tidak langsung `connected` saat sapaan terkirim)**:
   - Tambahkan kolom `verification_code` (`text`, nullable) & `verified_at` (`timestamptz`, nullable) apabila ingin user membalas kata kunci konfirmasi / OTP sebelum status berubah dari `pending` ke `connected`.

---

## 3. Rencana Implementasi Backend (`be_orchetrator`)

### A. Konfigurasi Environment (`src/be_orchestrator/config.py`)
Tambahkan konfigurasi terpusat untuk 1 Nomor Bot Admin di `Settings`:

```env
WA_PROVIDER=fonnte                  # fonnte | waha | meta_cloud
WA_API_TOKEN=...                    # Token API dari gateway WA
WA_API_BASE_URL=https://api.fonnte.com
WA_BOT_NUMBER=628xxxxxxxxxx         # Nomor Bot Admin pengirim
WA_WEBHOOK_SECRET=...               # Secret token untuk verifikasi webhook masuk
BACKEND_PUBLIC_URL=https://...      # URL publik backend (untuk lampiran gambar poster)
```

### B. Modul Adapter WhatsApp (`src/be_orchestrator/integrations/whatsapp.py`)
Memisahkan logika komunikasi gateway WA dari engine LangGraph:
1. `normalize_phone_number(raw: str) -> str`
   - Membersihkan spasi/tanda baca (`-`, `+`, `(`), mengubah awalan `08...` menjadi `628...`.
2. `parse_incoming_webhook(provider: str, payload: dict) -> IncomingWaMessage`
   - Menyeragamkan payload dari provider menjadi struktur tunggal:
     - `sender_phone: str`
     - `text: str`
     - `media_url: str | None`
     - `mime_type: str | None`
     - `is_from_me: bool`
     - `is_group: bool`
   - **Guard wajib**: Abaikan pesan jika `is_from_me == True` (cegah infinite loop) atau `is_group == True`.
3. `send_wa_text(to_phone: str, text: str) -> dict`
   - Mengirim pesan teks dari Nomor Bot Admin ke nomor WA user.
4. `send_wa_image(to_phone: str, image_url: str, caption: str) -> dict`
   - Mengirim aset gambar poster yang dihasilkan `copywriter_agent` dari `generated_assets/`.
5. `download_media_as_base64(media_url: str) -> tuple[str, str]`
   - Mengunduh foto nota dari gateway WA dan mengonversinya menjadi `(base64_str, mime_type)` untuk `kasir_agent`.

### C. Penambahan Method Repository (`src/be_orchestrator/db/supabase_client.py`)
Tambahkan method pada `BusinessRepository`:
1. `upsert_whatsapp_connection(business_id: str, phone_number: str, provider: str, status: str) -> dict`
   - Memastikan nomor tidak sedang dipakai `business_id` lain yang berstatus `connected`.
2. `get_business_by_wa_phone(phone_number: str) -> dict | None`
   - Lookup bisnis berdasarkan `phone_number` (status `connected` / `pending`) beserta info nama bisnis & pemilik.
3. `disconnect_whatsapp(business_id: str) -> dict`
   - Mengubah `status = "disconnected"`.
4. `get_or_create_whatsapp_session(business_id: str) -> str`
   - Mengambil `chat_sessions` terbaru dengan `channel="whatsapp"` atau membuat baru agar riwayat percakapan WA tetap berkesinambungan.
5. `update_preferences_full(...)` & `update_report_schedule(...)`
   - Mendukung pembaruan `work_start`, `work_end`, dan `report_schedules` dari halaman Settings.

### D. Endpoint REST & Webhook (`src/be_orchestrator/api/routes.py`)

| Method & Path | Fungsi | Alur Eksekusi |
| :--- | :--- | :--- |
| `POST /api/v1/businesses/{business_id}/whatsapp/connect` | Menautkan nomor WA user & menyapa duluan | Validasi & normalisasi nomor $\rightarrow$ simpan ke `whatsapp_connections` $\rightarrow$ kirim pesan sapaan dari Nomor Admin via `send_wa_text()` $\rightarrow$ update `status = "connected"` & `connected_at`. |
| `POST /api/v1/businesses/{business_id}/whatsapp/test` | Kirim pesan uji coba | Mengambil nomor terdaftar $\rightarrow$ kirim pesan tes dari Nomor Admin. |
| `DELETE /api/v1/businesses/{business_id}/whatsapp/disconnect` | Putus koneksi WA | Update `status = "disconnected"` di `whatsapp_connections`. |
| `POST /api/v1/webhooks/whatsapp` | Menerima balasan/perintah dari WA | 1. Validasi `WA_WEBHOOK_SECRET` (jika diatur).<br>2. Parse payload; abaikan `is_from_me` / `is_group`.<br>3. Jalankan pemrosesan di `BackgroundTasks` agar webhook langsung return `200 OK` dan bebas timeout. |

#### Detail Alur Pemrosesan Webhook (`process_incoming_whatsapp_message`)
1. **Lookup Bisnis**: Normalisasi `sender_phone` $\rightarrow$ panggil `get_business_by_wa_phone()`.
   - Jika belum terdaftar: kirim balasan standar agar user mendaftarkan nomornya terlebih dahulu di menu Settings website.
2. **Cek Persetujuan Cepat (HITL Approval)**:
   - Ambil task berstatus `awaiting_approval` untuk `business_id` tersebut.
   - Jika ada dan pesan user cocok dengan kata kunci `SETUJU` / `YA` / `APPROVE` (atau `TOLAK` / `BATAL` / `REJECT`):
     - Panggil `resolve_task_approval(task_id, decision, note, repo)`.
     - Kirim balasan konfirmasi hasil eksekusi ke WA user.
3. **Orkestrasi Multi-Agent**:
   - Jika ada lampiran gambar (`media_url`), unduh dan konversi ke base64.
   - Ambil `session_id` via `get_or_create_whatsapp_session(business_id)`.
   - Panggil `run_orchestration(business_id=..., message=..., repo=..., session_id=..., channel="whatsapp", receipt_image_b64=..., receipt_mime_type=...)`.
4. **Kirim Balasan ke WA**:
   - Format `final_reply` agar rapi di WhatsApp (konversi markdown standar ke format `*bold*` WA).
   - Jika `pending_approvals` tidak kosong, tambahkan footer instruksi:
     > `Balas *SETUJU* untuk menjalankan atau *TOLAK* untuk membatalkan.`
   - Jika ada output poster dari `copywriter_agent`, kirim gambar menggunakan `send_wa_image()` dengan URL `${BACKEND_PUBLIC_URL}/assets/...`.

---

## 4. Rencana Implementasi Frontend (`3umkm/frontend`)

### A. Halaman Settings (`components/dashboard/SettingsContent.tsx`)
Mengisi halaman `/dashboard/settings` dengan 3 panel pengaturan utama:
1. **Panel Bot WhatsApp (Akses Alternatif)**:
   - Input **Nomor WhatsApp Pemilik** (`08xxx` / `628xxx`) + tombol **"Hubungkan & Sapa Sekarang"**.
   - Indikator status koneksi (`Connected`, `Pending`, `Disconnected`) & timestamp terakhir terhubung.
   - Tombol **"Kirim Pesan Tes"** dan **"Putuskan Koneksi"**.
   - Ringkasan contoh perintah yang bisa dikirim lewat WA (catat transaksi/foto nota, cek/ubah stok, minta laporan, buat poster, balas `SETUJU`/`TOLAK`).
2. **Panel Cara Kerja AI Agent**:
   - Ubah `autonomy_mode` (`ask_first` / `allow_all`), `tone` (`friendly` / `casual` / `formal`), dan jam kerja (`work_start`–`work_end`).
3. **Panel Jadwal Laporan Harian**:
   - Toggle `is_active` dan input `send_time` pada tabel `report_schedules`.

### B. Sinkronisasi Setup Wizard (`components/auth/SetupWizard.tsx`)
- Pada Step 5 (`Hubungkan WhatsApp`), perjelas label bahwa user memasukkan **nomor WA pribadi/pemilik** yang akan langsung disapa oleh Bot Admin Nova.
- Setelah `/api/setup` sukses menyimpan data, panggil endpoint `POST /api/v1/businesses/{business_id}/whatsapp/connect` agar pesan sapaan langsung terkirim saat user masuk ke dashboard.

---

## 5. Tahapan Eksekusi & Verifikasi

1. **Fase 1 — Backend Gateway Adapter & Outbound Greeting**
   - Tambah env config di `config.py`, buat `whatsapp.py`, dan tambahkan endpoint `/whatsapp/connect`, `/test`, `/disconnect`.
   - *Verifikasi*: Uji via `/docs` (Swagger), pastikan pesan sapaan dari Nomor Admin masuk ke WA tujuan.
2. **Fase 2 — Backend Webhook, Media Nota & HITL via WA**
   - Implementasi `POST /api/v1/webhooks/whatsapp`, routing `sender_phone -> business_id`, parsing gambar nota, dan balasan `SETUJU`/`TOLAK`.
   - *Verifikasi*: Balas chat dari HP, pastikan balasan diterima di WA sekaligus animasi di Kantor 3D Web bergerak secara real-time.
3. **Fase 3 — Frontend Settings & Integrasi Setup**
   - Implementasi `SettingsContent.tsx` dan sambungkan ke endpoint backend + Supabase.
   - *Verifikasi*: Uji alur lengkap dari halaman `/dashboard/settings` $\rightarrow$ terima chat sapaan di WA $\rightarrow$ kirim perintah $\rightarrow$ cek perubahan data di Keuangan/Stok/Arsip.
