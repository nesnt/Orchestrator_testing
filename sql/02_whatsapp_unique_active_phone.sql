-- Pastikan 1 nomor WhatsApp aktif hanya terhubung ke 1 bisnis agar routing webhook tidak ambigu
CREATE UNIQUE INDEX IF NOT EXISTS idx_whatsapp_connections_active_phone
ON public.whatsapp_connections (phone_number)
WHERE status IN ('connected', 'pending');

-- Tambahkan nilai 'waha' pada enum wa_provider bila suatu saat memakai gateway WAHA
ALTER TYPE public.wa_provider ADD VALUE IF NOT EXISTS 'waha';
