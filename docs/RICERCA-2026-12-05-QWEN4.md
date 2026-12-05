# Qwen4-35B-A3B — ricerca del 5 dicembre 2026 (lato Windows)

Modello uscito il 4/12/2026, Apache 2.0. MoE 35B totali / 3B attivi (256 expert, 8 routed + 1 shared), 40 layer, contesto nativo 1.048.576 token, visione, MTP da 2B integrato. La novità architetturale è una **tabella n-gram / Engram da 20B parami** che si può tenere su SSD e leggere on demand: per questo un GGUF da 21–36 GB può girare su 12–16 GB di memoria.

Fonti: [model card Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [guida Unsloth](https://unsloth.ai/docs/models/qwen4), [docs NInfer](https://github.com/iamwavecut/ninfer-all/blob/2026-12-04.4/docs/qwen4-35b-a3b.md), [README Strata](https://github.com/Niko1221/Strata), [benchmark 12 GB di xinhi6716](https://github.com/xinhi6716/strata-qwen4-12gb-tuning).

## Cosa conta per la nostra macchina (RTX 3060 12 GB, 16 GB RAM)

- I GGUF Unsloth sono in 2 shard: il secondo è sempre la tabella Engram IQ4_NL da 11,5 GB, identica per tutti i quant fino a Q4_K_XL. I "pesi veri" (shard 1) vanno da 9,8 GB (IQ1_S) a 21,6 GB (Q4_K_XL). Con engram su SSD, IQ1_S / IQ2_XXS / IQ2_XS stanno interamente in VRAM; IQ3_XXS e Q2_K_XL richiedono cache/offload.
- Comando llama.cpp documentato: `-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`. MTP: `--spec-type draft-mtp --spec-draft-n-max 2` (1,3× decode, accettazione ~0,89 a profondità 1, 0,68 a 2).
- Quant consigliati da Unsloth per 16 GB totali: 2-bit o 3-bit. Attenzione: IQ1_S/IQ1_M/IQ2_XXS tendono a loopare; usare `min_p=0.01` e `presence_penalty=1.5`.
- Qualità (Unsloth, 300 domande, thinking): IQ1_S 89,6%, IQ2_XS 93,8%, IQ3_XXS 94,8%, IQ4_XS 95,2%, Q4_K_XL 95,0% (BF16 95,3%). La perdita grande è già a 1–2 bit; 3-bit è il punto di flesso.

## Motori da provare

1. **llama.cpp b13001** (4/12): primo mainline con supporto Qwen4 (PR ggml-org#33626). Baseline onesta, MTP incluso, flag engram noti. Binario Windows CUDA 12.4.
2. **NInfer 2026-12-04.4** (iamwavecut/ninfer-all): supporto dedicato `qwen4_exp`; artifact WaveCut già convertiti (UD-IQ1_S 10,1 GiB, UD-IQ4_XS 20,2 GiB) + tabella n-gram separata (IQ4_NL 10,7 GiB). Flag chiave: `--expert-residency host|disk`, `--expert-cache-mib`, `--ngram-table`, `--ngram-residency disk`, `--kv-dtype int8|rk8v4`, `--spec mtp --draft-tokens 2`, `--max-context`. Reporta `/health`. Storicamente il motore più veloce per MoE con expert parziali su consumer GPU.
3. **Strata 0.2.27 / engine q4-lite 0.1.74** (Niko1221/Strata): pack Qwen4 dedicati. **Compact 11,49 GB** è fatto per schede 12 GB; Balanced 22,64 GB per 24 GB; serve comunque la lookup table PLE-Q4 da 11,52 GB (su SSD/RAM, non VRAM) e opzionalmente MTP da 0,38 GB. Compact perde più qualità (89,3% next-word vs BF16) ma è quello che sta tutto in VRAM.
4. **Speedy** (DevDock-AI/Speedy) e **momoe** (aflin/momoe): fork di Strata ottimizzati; Speedy dichiara day-one Qwen4 in lavorazione. Da tenere d'occhio, non ancora testati.

## Trappola documentata dalla community (12 GB)

Il repo [xinhi6716/strata-qwen4-12gb-tuning](https://github.com/xinhi6716/strata-qwen4-12gb-tuning) misura UD-IQ4_XS su RTX 3080 Ti 12 GB: baseline 66 t/s; con `STRATA_ROUTE_RESIDENT_RANKS=1-7` (rank-0 sempre esatto), `STRATA_MTP_DROP_TAIL=2` e KV q4_0 arriva a 225–240 t/s con `ast.parse()` valido. Il setup "600+ t/s" con `RANKS=0-7` e salti di layer è una trappola: ripetizioni e codice rotto. **Regola: non sposare la velocità che distrugge la qualità**; rank-0 esatto è il pavimento.

## Piano di test notturno

- `core-speed` (4 prompt, 300 token, T=0, seed 1–2) per ogni configurazione, con e senza MTP.
- confronto: llama.cpp IQ1_S / IQ2_XS / IQ3_XXS; NInfer IQ1_S con tabella su SSD e con cache expert 2/4 GB; Strata Compact con/senza MTP.
- solo sui migliori: `duro` (44 domande, campione piccolo, ±3 punti) per verificare che la velocità non sia pagata in intelligenza.

Nessun numero di questa pagina è stato ancora riprodotto sulla nostra macchina: è ricerca, non risultato.
