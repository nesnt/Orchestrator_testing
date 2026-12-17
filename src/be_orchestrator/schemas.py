from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


# ============================================================================
# Katalog 8 Agent Codes (sinkron dengan public.agents di THREEPROJECTKM)
# ============================================================================
AgentCode = Literal[
    "kasir_agent",
    "akuntan_agent",
    "gudang_agent",
    "penjadwal_agent",
    "copywriter_agent",
    "promo_agent",
    "balas_chat_agent",
    "analis_agent",
]

# State di public.agent_live_status (Supabase enum: agent_state)
DbAgentState = Literal["idle", "working", "waiting_approval", "resting"]

# State lebih kaya untuk animasi 3D di WebSocket
Visual3DState = Literal[
    "idle",
    "listening",
    "thinking",
    "walking_to",
    "working",
    "talking",
    "waiting_approval",
    "done",
    "error",
]

EventType3D = Literal[
    "connection.ready",
    "run.started",
    "agent.state_changed",
    "agent.handoff",
    "approval.required",
    "approval.resolved",
    "artifact.created",
    "run.completed",
    "run.failed",
]


class Event3D(BaseModel):
    event_id: str = Field(default_factory=lambda: f"evt_{uuid4().hex[:12]}")
    run_id: str
    business_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    type: EventType3D
    agent_code: str | None = None
    agent_id: int | None = None
    room_node: str | None = None
    state: Visual3DState | None = None
    target_agent_code: str | None = None
    target_room_node: str | None = None
    message: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


# ============================================================================
# Structured Outputs untuk Manager (Planner) & Specialist Agents
# ============================================================================
class PlannedStep(BaseModel):
    step_number: int = Field(description="Nomor urut eksekusi mulai dari 1")
    agent_code: AgentCode = Field(description="Kode agent spesialis yang ditugaskan")
    task_title: str = Field(description="Judul singkat tugas untuk ditampilkan di 3D")
    instruction: str = Field(description="Instruksi spesifik untuk agent tersebut")
    reason: str = Field(description="Alasan pendelegasian ke agent ini")


class ExecutionPlan(BaseModel):
    goal_summary: str = Field(description="Ringkasan tujuan utama dari perintah user")
    direct_reply_if_no_agent: str | None = Field(
        default=None,
        description="Diisi hanya jika sapaan ringan dan tidak butuh agent spesialis",
    )
    steps: list[PlannedStep] = Field(
        default_factory=list,
        description="Daftar langkah berurutan yang akan dieksekusi oleh agent aktif",
    )


class ExtractedReceiptItem(BaseModel):
    product_name: str
    quantity: float = Field(description="Jumlah unit (> 0)")
    unit_price: float = Field(description="Harga satuan dalam Rupiah (>= 0)")


class KasirExtraction(BaseModel):
    transaction_type: Literal["income", "expense"] = Field(
        description="income untuk penjualan/pemasukan, expense untuk belanja/pengeluaran"
    )
    category_name: str = Field(
        description="Contoh: Penjualan, Bahan Baku, Operasional, Sewa, Gaji, Pendapatan Lain"
    )
    total_amount: float = Field(description="Total nominal dalam Rupiah (> 0)")
    description: str = Field(description="Deskripsi jelas transaksi")
    transaction_date: str | None = Field(
        default=None, description="Format YYYY-MM-DD jika disebutkan, atau null"
    )
    items: list[ExtractedReceiptItem] = Field(
        default_factory=list,
        description="Daftar item spesifik jika merupakan penjualan produk toko",
    )
    uses_estimated_amount: bool = Field(
        default=False,
        description=(
            "Set True jika total_amount bukan angka pasti dari user/nota melainkan perkiraan atau hitungan sendiri oleh AI."
        ),
    )
    confidence_note: str = Field(default="")


class RestockItemDraft(BaseModel):
    product_name: str
    sku: str | None = None
    current_stock: float
    min_stock: float
    suggested_order_qty: float
    estimated_unit_cost: float


StockMutationAction = Literal[
    "create_product",
    "add_stock",
    "reduce_stock",
    "update_product",
    "delete_product",
]


class StockMutationItem(BaseModel):
    action: StockMutationAction = Field(
        description=(
            "create_product: tambah menu/barang baru; "
            "add_stock: tambah jumlah stok barang (+qty); "
            "reduce_stock: kurangi jumlah stok barang (-qty); "
            "update_product: ubah stok eksak, harga jual, harga modal/HPP, min_stock, atau satuan; "
            "delete_product: hapus menu/barang dari stok"
        )
    )
    product_name: str = Field(
        description="Nama menu atau barang yang dituju (atau nama menu baru untuk create_product)"
    )
    new_name: str | None = Field(
        default=None, description="Diisi hanya jika user meminta mengganti nama produk"
    )
    quantity_delta: float | None = Field(
        default=None,
        description="Jumlah penambahan atau pengurangan stok (> 0) untuk add_stock / reduce_stock",
    )
    stock_qty: float | None = Field(
        default=None,
        description="Stok awal untuk create_product, atau angka stok baru eksak untuk update_product",
    )
    min_stock: float | None = Field(
        default=None,
        description="Batas minimum stok (>= 0) bila disebutkan user",
    )
    price: float | None = Field(
        default=None,
        description="Harga jual satuan dalam Rupiah (>= 0) bila disebutkan user",
    )
    cost_price: float | None = Field(
        default=None,
        description="Harga modal / HPP satuan dalam Rupiah (>= 0) bila disebutkan user",
    )
    unit: str | None = Field(
        default=None,
        description="Satuan barang seperti pcs, cup, porsi, bungkus, pack, pouch, botol, box, gram, kg, liter, ml, paket",
    )
    sku: str | None = Field(default=None, description="Kode SKU opsional bila disebutkan")


class GudangOutput(BaseModel):
    intent: Literal["direct_mutation", "audit_po", "info_only"] = Field(
        description=(
            "direct_mutation: user memerintahkan tambah menu/produk baru, tambah/kurangi/ubah stok, ubah harga, atau hapus produk "
            "(WAJIB pilih ini meskipun detail harga/stok/satuan belum lengkap); "
            "audit_po: user meminta cek/audit stok menipis atau menyiapkan draf PO pemesanan ke supplier; "
            "info_only: user hanya bertanya info stok (atau perintah ambigu tanpa nama produk saat produk > 1)"
        )
    )
    summary: str
    mutations: list[StockMutationItem] = Field(
        default_factory=list,
        description="Daftar aksi perubahan langsung ke tabel products saat intent == direct_mutation",
    )
    uses_estimated_values: bool = Field(
        default=False,
        description=(
            "Set True jika ada angka harga jual, harga modal, stok awal, perubahan stok, atau batas minimum "
            "yang diperkirakan/dihitung sendiri oleh AI karena user meminta AI memperkirakan (misal 'sesuai perhitungan kamu')."
        ),
    )
    needs_restock: bool = False
    supplier_message_draft: str = Field(
        default="",
        description="Draf pesan pemesanan ke supplier (hanya diisi saat intent == audit_po dan needs_restock == True)",
    )
    restock_items: list[RestockItemDraft] = Field(default_factory=list)


class PromoSuggestion(BaseModel):
    product_name: str
    normal_price: float
    cost_price: float
    discount_percent: float = Field(description="Persentase diskon antara 0 sampai 80")
    promo_price: float
    net_margin_per_unit: float
    net_margin_percent: float
    rationale: str


class PromoOutput(BaseModel):
    campaign_title: str
    summary: str
    requires_price_update_approval: bool = True
    suggestions: list[PromoSuggestion] = Field(default_factory=list)


class CopywriterOutput(BaseModel):
    title: str
    instagram_caption: str
    whatsapp_broadcast: str
    poster_headline: str
    poster_subheadline: str
    poster_visual_prompt: str = Field(
        description="Prompt deskriptif dalam bahasa Inggris untuk membuat gambar poster produk"
    )


class ScheduleEntryDraft(BaseModel):
    customer_or_topic: str = Field(
        description="Nama pelanggan, agenda pesanan, shift, atau topik pengingat"
    )
    service_or_item: str = Field(
        default="",
        description="Layanan, menu/pesanan, atau aktivitas operasional yang dijadwalkan",
    )
    scheduled_date: str = Field(
        default="",
        description="Tanggal jadwal dalam format YYYY-MM-DD (atau label hari jika tanggal spesifik tidak disebut)",
    )
    scheduled_time: str = Field(
        default="",
        description="Jam jadwal dalam format HH:MM (mis. '14:00' atau '09:00-11:00')",
    )
    notes: str = Field(default="", description="Catatan tambahan atau pengingat khusus")


class PenjadwalOutput(BaseModel):
    intent: Literal[
        "create_booking_or_schedule",
        "update_report_schedule",
        "update_work_hours",
        "info_only",
    ] = Field(
        description=(
            "create_booking_or_schedule: mencatat/menyusun jadwal booking pelanggan, antrean pesanan, shift, atau pengingat tugas rutin; "
            "update_report_schedule: mengatur/mengubah jadwal pengiriman laporan harian otomatis (jam kirim atau aktif/nonaktif); "
            "update_work_hours: mengubah jam kerja/operasional harian usaha (jam buka & tutup); "
            "info_only: menjawab pertanyaan seputar jadwal booking/antrean, jam operasional, atau jadwal laporan harian saat ini"
        )
    )
    title: str = Field(description="Judul ringkas jadwal atau agenda (mis. 'Jadwal Booking Pelanggan')")
    summary: str = Field(description="Ringkasan jelas hasil pengaturan jadwal untuk disampaikan ke pemilik")
    schedule_entries: list[ScheduleEntryDraft] = Field(
        default_factory=list,
        description="Daftar slot booking, antrean pesanan, atau agenda pengingat yang disusun",
    )
    report_is_active: bool | None = Field(
        default=None,
        description="Diisi True/False hanya saat intent == update_report_schedule",
    )
    report_send_time: str | None = Field(
        default=None,
        description="Format HH:MM (mis. '20:00') saat intent == update_report_schedule",
    )
    work_start: str | None = Field(
        default=None,
        description="Format HH:MM jam mulai operasional saat intent == update_work_hours",
    )
    work_end: str | None = Field(
        default=None,
        description="Format HH:MM jam selesai operasional saat intent == update_work_hours",
    )


# ============================================================================
# API Request / Response Models
# ============================================================================
class OrchestrateRequest(BaseModel):
    business_id: str = Field(description="UUID dari public.businesses")
    message: str = Field(min_length=1, description="Perintah atau chat dari pemilik bisnis / pelanggan")
    session_id: str | None = Field(
        default=None, description="UUID chat_sessions jika melanjutkan percakapan"
    )
    channel: Literal["web", "whatsapp"] = "web"
    receipt_image_base64: str | None = Field(
        default=None, description="Opsional foto nota dalam base64 (tanpa prefix data URI atau dengan prefix)"
    )
    receipt_mime_type: str = "image/jpeg"


class AgentStepResult(BaseModel):
    step_number: int
    agent_code: str
    agent_name: str
    room_node: str
    task_id: str | None = None
    status: str
    requires_approval: bool = False
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)


class OrchestrateResponse(BaseModel):
    run_id: str
    business_id: str
    session_id: str | None = None
    goal_summary: str
    final_reply: str
    steps: list[AgentStepResult]
    pending_approvals: list[dict[str, Any]] = Field(default_factory=list)


class ToggleAgentRequest(BaseModel):
    is_active: bool


_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


class UpdatePreferencesRequest(BaseModel):
    autonomy_mode: Literal["ask_first", "allow_all"] | None = None
    tone: Literal["casual", "formal", "friendly"] | None = None
    work_start: str | None = None
    work_end: str | None = None

    @model_validator(mode="after")
    def validate_work_hours(self) -> "UpdatePreferencesRequest":
        ws = self.work_start[:5] if self.work_start else None
        we = self.work_end[:5] if self.work_end else None
        if ws is not None and not _HHMM_RE.match(ws):
            raise ValueError("Format jam mulai operasional harus HH:MM (contoh 08:00).")
        if we is not None and not _HHMM_RE.match(we):
            raise ValueError("Format jam selesai operasional harus HH:MM (contoh 17:00).")
        if ws is not None and we is not None and ws >= we:
            raise ValueError("Jam mulai operasional harus lebih awal dari jam selesai.")
        self.work_start = ws
        self.work_end = we
        return self


class TaskDecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    note: str | None = None


class WhatsAppConnectRequest(BaseModel):
    phone_number: str = Field(min_length=8, max_length=20)
    provider: Literal["fonnte", "meta_cloud", "twilio", "waha"] | None = None


class WhatsAppTestRequest(BaseModel):
    message: str | None = None


class ReportScheduleRequest(BaseModel):
    is_active: bool
    send_time: str | None = None


class UpdateProblemsRequest(BaseModel):
    problems: list[str] = Field(min_length=1)
    other_note: str | None = None
