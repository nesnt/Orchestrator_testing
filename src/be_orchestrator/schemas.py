from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


# ============================================================================
# Katalog 7 Agent Codes (sinkron dengan public.agents di THREEPROJECTKM)
# ============================================================================
AgentCode = Literal[
    "kasir_agent",
    "akuntan_agent",
    "gudang_agent",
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
    confidence_note: str = Field(default="")


class RestockItemDraft(BaseModel):
    product_name: str
    sku: str | None = None
    current_stock: float
    min_stock: float
    suggested_order_qty: float
    estimated_unit_cost: float


class GudangOutput(BaseModel):
    summary: str
    needs_restock: bool
    supplier_message_draft: str = Field(
        description="Draf pesan pemesanan ke supplier yang siap dikirim setelah disetujui"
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


class UpdatePreferencesRequest(BaseModel):
    autonomy_mode: Literal["ask_first", "allow_all"] | None = None
    tone: Literal["casual", "formal", "friendly"] | None = None


class TaskDecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    note: str | None = None
