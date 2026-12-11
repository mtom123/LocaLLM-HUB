# Modello attivo — Qwen4-35B-A3B (aggiornato 11 dicembre 2026)

Dopo la sessione di dicembre su RTX 3060 12 GB + 16 GB RAM, **Qwen4-35B-A3B** sostituisce K2-Horizon-7B (che ora va in crash CUDA `nvlddmkm 153` su questa scheda) come riferimento della macchina Windows.

## Campione attuale (qualità/equilibrio): `Qwen4-35B-A3B UD-IQ1_M` (`llama.cpp b13001`)
- **Duro (88 domande):** **76,1%** greedy (67/88) → **85,2% con thinking ON** (75/88 — code 90,0 · math 86,7 · mmlu 78,6)
- **Agente (12 compiti):** **91,7%** (11/12) a 7,2 s/compito (vs 83,3% / 65,7 s di Flash-Next)
- **Velocità (`core-speed`):** **35,4–36,4 t/s** (pesi in VRAM, tabella Engram su SSD)
- **Contesto lungo:** 64K verificato (2/2 aghi, prefill 711 t/s, decode 13,3 t/s); limite VRAM oltre ~100K su `llama.cpp`
- **Dettagli completi:** [docs/TROVATE-2026-12-05-QWEN4.md](TROVATE-2026-12-05-QWEN4.md)

## Alternativa velocità massima (misurata finora): `Qwen4-35B-A3B UD-IQ1_S` (`NInfer 2026-12-04.4`)
- **Velocità:** **39,2–39,8 t/s** (host experts + cache GPU 6144–8192 MiB + KV `rk8v4`)
- **Duro (88 domande, greedy):** **72,7%** (64/88)

## Candidati in coda (dicembre 2026)
- **ISTA-DASLab `GSQ-RCO-IQ3_XXS`** (3,25 bpw, 100,2% BF16, nuovo MTP 7/12): su `llama.cpp b13001 --cpu-moe + MTP3` fa 24,2 t/s (`b13070` regredisce a 18 t/s), vedi [docs/ISTA-GSQ-RCO-2026-12-08.md](ISTA-GSQ-RCO-2026-12-08.md). Da testare su **PolyStrata**, **Strata 0.2.29 (engine 0.1.77)**, **NInfer aggiornato** e **Magnitude** per superare i 50 t/s con qualità 3-bit.

## Lezioni confermate (non ripetere)
- **Disco SSD obbligatorio per Engram/PLE:** su HDD meccanico (D:) il server non diventa pronto.
- **No `--cpu-moe` su `llama.cpp` con 16 GB RAM:** dimezza la velocità (~18–21 t/s) per paging.
- **MAI due server LLM insieme su 16 GB RAM → OOM.**
- **`llama.cpp b13070` regredisce su Qwen4:** restare su `b13001` finché non verificato un fix.
- **Stabilità GPU:** K2-Horizon-7B, DeepSeek-V4.1-distill-9B, Bonsai-2.5-27B e AtomicChat AD-IQ2_XXS hanno generato crash `nvlddmkm 153` ([docs/DIAGNOSI-GPU-2026-12-05.md](DIAGNOSI-GPU-2026-12-05.md)); Qwen4 è risultato 100% stabile.
