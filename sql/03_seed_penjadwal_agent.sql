-- Tambahkan Agen Penjadwal (ID 8) ke katalog public.agents di Supabase (THREEPROJECTKM)
-- dan sinkronkan business_agents + agent_live_status untuk seluruh bisnis yang sudah ada.

BEGIN;

INSERT INTO public.agents (
  id, code, category_id, name, description, is_available, room_node, character_color, character_accessory, sort_order
) OVERRIDING SYSTEM VALUE VALUES
  (8, 'penjadwal_agent', 3, 'Agen Penjadwal', 'Mengatur jadwal booking pelanggan, antrean pesanan, jam operasional, serta jadwal laporan harian.', true, 'Room_Stock', '#0EA5A4', 'headband', 4)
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

INSERT INTO public.agent_skills (agent_id, keyword) VALUES
  (8, 'jadwal'),
  (8, 'booking'),
  (8, 'antrean pesanan'),
  (8, 'pengingat'),
  (8, 'jam kerja')
ON CONFLICT (agent_id, keyword) DO NOTHING;

INSERT INTO public.business_agents (business_id, agent_id, is_active)
SELECT b.id, 8, true
FROM public.businesses b
ON CONFLICT (business_id, agent_id) DO NOTHING;

INSERT INTO public.agent_live_status (business_id, agent_id, state, status_text)
SELECT ba.business_id, ba.agent_id, 'idle', 'Siap menerima tugas'
FROM public.business_agents ba
WHERE ba.agent_id = 8
ON CONFLICT (business_id, agent_id) DO NOTHING;

COMMIT;
