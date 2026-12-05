# Modello attivo — K2-Horizon-7B Q8_0 (unico campione)

Aggiornato 19 novembre 2026. Dopo 300+ esperimenti, il lab è stato consolidato su UN solo modello.

## Campione: IFM/K2-Horizon-7B Q8_0
- File: `C:\Users\motti\llm\fabbrica\modelli\k2-horizon\K2-Horizon-7B-Q8_0.gguf` (8,92 GB)
- Duro: **81,8%** (36/44) — math 86,7 · code 86,7 · mmlu 71,4
- Velocità: **34,9 t/s**, 11,1 s/domanda (vs 20,9 t/s e 40 s del vecchio Qwen27B)
- Caricato con: `-ngl 99 -fa on -c 8192 -np 1`
- Perché: miglior compromesso qualità/velocità; a −2,3 pp dal migliore in qualità è 1,7× più veloce e 3,6× più reattivo per domanda.

## Vecchi campioni (CANCELLATI il 19/11 per liberare spazio)
Qwen3.8-35B-A3B empero IQ2_M (77,3% @72 t/s) · Qwen3.8-27B UD-IQ2_XS + LoRA pi (84,1% @21 t/s) · Mellum 2.1 (61,4% @100 t/s) · AREX-Turbo (72,7% @71 t/s) · Ternary-Bonsai-2 · ThinkPRM · SenseNova-Loop + fork · GSQ-RCO · IQ3_M.

## Lezioni che restano (non ripetere)
- Greedy T=0 vince sul duro a risposta chiusa (EMNLP 2026); i preset "no greedy" valgono per generazioni lunghe.
- LoRA pi-adapted: addestrato per tool-use con thinking off; degrada su QA chiusa e con base 2-bit. I +25 pp sono reali solo su SWE-bench/Terminal-Bench con container.
- Mai due server LLM insieme su 16 GB RAM → OOM.
- n=15 è direzionale; differenze <3 pp = rumore. Drift gate: 3 run identici danno lo stesso risultato.
- b12141 è l'engine pinned; b12244 regredisce del 80%.
- MTP/KV-q4/self-consistency/IQ3_M/Flash-Next/router-gate: tutti flop documentati.
