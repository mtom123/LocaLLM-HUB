# ISTA-DASLab GSQ-RCO IQ3_XXS sulla macchina Windows — 8 dicembre 2026

## Cos'è (e perché "lossless")

Non è un quant uniforme: GSQ (Gumbel-Softmax Quantization) quantizza ogni tensore, RCO
(Riemannian Constrained Optimization) sceglie il tipo di quantizzazione per ogni tensore sotto
un budget esatto di bit. Risultato: **3,25 bpw, 100,2% del task average del modello BF16**
(76,08 vs 75,91 su AIME25, GPQA-D, LiveCodeBench v6, Terminal-Bench 2.1, DeepSWE 1.1).
I pesi occupano 15,54 GB, di cui **14,03 GB in VRAM** con `-ngl 99`; la tabella n-gram è un
file separato (Q8_0 21,76 GB) che resta su SSD e non occupa VRAM.

I file sono stati scaricati e verificati per hash SHA-256 contro HuggingFace (entrambi esatti).

## Cosa CHANGE rispetto ai test del 5/12

Il **7 dicembre Qwen ha aggiornato solo il modulo MTP** (2B parametri): i pesi principali
sono identici, la qualità non cambia, ma la generazione è più veloce. Sia Unsloth sia
ISTA-DASLab hanno ricaricato i GGUF lo stesso giorno. I test del 5/12 su Unsloth UD-IQ1_M
usavano il **MTP vecchio**: non sono confrontabili con il nuovo per la velocità speculativa.

## Risultati misurati qui (RTX 3060 12GB, 16GB RAM, core-speed)

| Configurazione | t/s | Note |
|---|---:|---|
| `-ngl 99` (tutto in VRAM) | **fallito OOM** | 14 GB di pesi non entrano in 12 GB (errore `CUDA out of memory`, non il fault `nvlddmkm`) |
| `-ngl 30` | 17,7 | 30 layer in VRAM, 10 in RAM |
| `-ngl 35` + cache 2048 | 15,0 | peggiore: la cache ruba VRAM al KV |
| `--cpu-moe` (esperti in RAM) | 21,0 | config consigliata dalla community |
| **`--cpu-moe` + MTP depth 3 (nuovo)** | **24,2** | accettazione drafter 60,2% |

Confronto engine, stesso modello e stessa configurazione:

| Engine | cpu-moe | cpu-moe + MTP3 | ngl30 |
|---|---:|---:|---:|
| llama.cpp b13001 (5/12) | **21,0** | **24,2** | 17,7 |
| llama.cpp b13070 (8/12, latest) | 18,0 | fallito | 20,0 |

**Il "latest" regressiona**: per questo modello e questa scheda b13001 resta il migliore.

## I 47 t/s a 262K e 33 t/s a 1M della community

**Non riprodotti.** Il setup "esperti in system RAM" è `--cpu-moe`, che qui dà 21 t/s (24 con
il nuovo MTP). Quei numeri non sono nella model card ufficiale di ISTA, quindi vanno trattati
come riportati da un'altra configurazione (engine Strata o altra scheda), non come riferimento.
Il tentativo di misurare il contesto a 262144 token con cpu-moe + MTP3 è **fallito** (nessun
output: RAM insufficiente per KV + esperti in RAM a quella finestra).

## Cosa resta da provare

- **Strata 0.2.29 / engine 0.1.77**: supporto built-in ai build GSQ-RCO e nuovi kernel CUDA;
  è il candidato più serio per il contesto lungo e per avvicinarsi ai numeri della community.
- **NInfer 2026-12-08.1**: build aggiornato, confronto sul solito artifact IQ1_S.
