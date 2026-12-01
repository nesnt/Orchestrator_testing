-- Sinkronisasi 4 Kategori & 7 Katalog Agent UMKM pada Supabase (THREEPROJECTKM)
-- Mempertahankan ID 1..5 agar relasi foreign key existing aman, dan menambah ID 6..7.

BEGIN;

-- 1. Update 4 kategori utama sesuai katalog
UPDATE public.agent_categories SET code = 'finance',    name = 'Keuangan',    sort_order = 1 WHERE id = 1;
UPDATE public.agent_categories SET code = 'operations', name = 'Operasional', sort_order = 2 WHERE id = 3;
UPDATE public.agent_categories SET code = 'marketing',  name = 'Pemasaran',   sort_order = 3 WHERE id = 2;
UPDATE public.agent_categories SET code = 'analytics',  name = 'Analisis',    sort_order = 4 WHERE id = 4;

-- 2. Update 5 baris agent existing (ID 1..5)
UPDATE public.agents SET
  code = 'kasir_agent',
  category_id = 1,
  name = 'Agen Kasir',
  description = 'Mencatat transaksi pemasukan dan pengeluaran dari chat atau foto nota.',
  is_available = true,
  room_node = 'Room_Finance',
  character_color = '#3B82F6',
  character_accessory = 'glasses',
  sort_order = 1
WHERE id = 1;

UPDATE public.agents SET
  code = 'copywriter_agent',
  category_id = 2,
  name = 'Agen Copywriter',
  description = 'Membuat caption media sosial dan desain poster promosi produk.',
  is_available = true,
  room_node = 'Room_Marketing',
  character_color = '#EC4899',
  character_accessory = 'headphone',
  sort_order = 4
WHERE id = 2;

UPDATE public.agents SET
  code = 'gudang_agent',
  category_id = 3,
  name = 'Agen Gudang',
  description = 'Memantau stok menipis dan membuat draf pesanan restock ke supplier.',
  is_available = true,
  room_node = 'Room_Stock',
  character_color = '#F59E0B',
  character_accessory = 'helmet',
  sort_order = 3
WHERE id = 3;

UPDATE public.agents SET
  code = 'balas_chat_agent',
  category_id = 2,
  name = 'Agen Balas Chat',
  description = 'Menjawab pertanyaan umum pelanggan berdasarkan data produk dan stok nyata.',
  is_available = true,
  room_node = 'Room_Service',
  character_color = '#10B981',
  character_accessory = 'headset',
  sort_order = 6
WHERE id = 4;

UPDATE public.agents SET
  code = 'akuntan_agent',
  category_id = 1,
  name = 'Agen Akuntan',
  description = 'Menyusun laporan keuangan harian dan mingguan serta rekap arus kas.',
  is_available = true,
  room_node = 'Room_Finance',
  character_color = '#6366F1',
  character_accessory = 'tie',
  sort_order = 2
WHERE id = 5;

-- 3. Upsert 2 agent baru (ID 6: Promo, ID 7: Analis)
INSERT INTO public.agents (
  id, code, category_id, name, description, is_available, room_node, character_color, character_accessory, sort_order
) OVERRIDING SYSTEM VALUE VALUES
  (6, 'promo_agent',  2, 'Agen Promo',  'Mengusulkan strategi diskon dan paket promo dengan hitungan margin aman.', true, 'Room_Marketing', '#F43F5E', 'glasses', 5),
  (7, 'analis_agent', 4, 'Agen Analis', 'Menganalisis tren penjualan naik/turun, produk terlaris, dan saran strategi bisnis.', true, 'Room_HR', '#8B5CF6', 'tie', 7)
ON CONFLICT (id) DO UPDATE SET
  code = EXCLUDED.code,
  category_id = EXCLUDED.category_id,
  name = EXCLUDED.name,
  description = EXCLUDED.description,
  is_available = EXCLUDED.is_available,
  room_node = EXCLUDED.room_node,
  character_color = EXCLUDED.character_color,
  character_accessory = EXCLUDED.character_accessory,
  sort_order = EXCLUDED.sort_order;

SELECT setval(pg_get_serial_sequence('public.agents', 'id'), (SELECT max(id) FROM public.agents));

-- 4. Sinkronisasi keyword skill tiap agent
INSERT INTO public.agent_skills (agent_id, keyword) VALUES
  (1, 'kasir'), (1, 'nota'), (1, 'struk'), (1, 'catat transaksi'),
  (5, 'akuntan'), (5, 'laporan keuangan'), (5, 'arus kas'), (5, 'rekap mingguan'),
  (3, 'gudang'), (3, 'stok'), (3, 'restock'), (3, 'supplier'),
  (2, 'copywriter'), (2, 'caption'), (2, 'poster'), (2, 'konten'),
  (6, 'promo'), (6, 'diskon'), (6, 'margin'), (6, 'bundling'),
  (4, 'balas chat'), (4, 'pelanggan'), (4, 'faq'), (4, 'customer service'),
  (7, 'analis'), (7, 'penjualan turun'), (7, 'produk laris'), (7, 'strategi')
ON CONFLICT (agent_id, keyword) DO NOTHING;

-- 5. Backfill business_agents & agent_live_status untuk semua business yang sudah ada
INSERT INTO public.business_agents (business_id, agent_id, is_active)
SELECT b.id, a.id, true
FROM public.businesses b
CROSS JOIN public.agents a
WHERE a.is_available = true
ON CONFLICT (business_id, agent_id) DO NOTHING;

INSERT INTO public.agent_live_status (business_id, agent_id, state, status_text)
SELECT ba.business_id, ba.agent_id, 'idle', 'Siap menerima tugas'
FROM public.business_agents ba
ON CONFLICT (business_id, agent_id) DO NOTHING;

COMMIT;
