-- Migrasi: Hapus referensi agent Penagih (`penagih_agent`) jika masih ada di data lama.
-- Aman dijalankan berulang kali (idempotent) dan tidak error bila baris sudah tidak ada.

BEGIN;

DELETE FROM public.agent_live_status
WHERE agent_id IN (
  SELECT id FROM public.agents WHERE code = 'penagih_agent'
);

DELETE FROM public.business_agents
WHERE agent_id IN (
  SELECT id FROM public.agents WHERE code = 'penagih_agent'
);

DELETE FROM public.agent_skills
WHERE agent_id IN (
  SELECT id FROM public.agents WHERE code = 'penagih_agent'
);

DELETE FROM public.agents
WHERE code = 'penagih_agent';

COMMIT;
