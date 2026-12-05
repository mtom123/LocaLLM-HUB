# Trovate del 5 dicembre 2026 — Qwen4-35B-A3B sulla macchina Windows

Notte di test sul nuovo Qwen4-35B-A3B (Apache 2.0, uscito il 4/12/2026). Tutti i numeri qui sono
**misurati su questa macchina** (RTX 3060 12 GB, 16 GB RAM) e stanno nei file di
`results/windows/`. La ricerca e il materiale di partenza stanno in `docs/RICERCA-2026-12-05-QWEN4.md`.

## 1. Risposta breve: qual e il modello piu forte in locale

**Qwen4-35B-A3B UD-IQ1_M e il nuovo modello di riferimento della macchina Windows**, ed e anche
il piu veloce di quelli provati finora:

| Misura (stessa macchina, stessa notte) | Qwen4 UD-IQ1_M | Qwen4 UD-IQ1_S | NInfer UD-IQ1_S | Riferimenti storici |
|---|---:|---:|---:|---|
| core-speed decode t/s | 35,4–36,3 | 32,0 | **39,2–39,8** (cache 6144/7168) | K2-Horizon 34,9 · DeepSeek 9B 51 |
| duro (greedy, no think) | **76,1%** (67/88) | 73,9% (65/88) | 72,7% (64/88) | K2 81,8% (su 44 domande, **set diverso**) |
| duro con thinking on | **85,2%** (75/88) | n.m. | n.m. | n.m. |
| agente (12 compiti) | **91,7%** (11/12) | n.m. | n.m. | Flash-Next 83,3% |

Il pensiero on vale **+9,1 punti** sul greedy (code 83,3→90,0, mmlu 60,7→78,6): il modello e
nato per lavori agentici e la modalita pensante va lasciata attiva quando la velocita non e
l'unico obiettivo. Costa tempo: 10,5 s/domanda greedy → 21,1 s/domanda con thinking.

Attenzione al confronto con K2-Horizon: e misurato su un set di 44 domande, non 88. Non e
confrontabile riga per riga, ed e il motivo per cui non scriviamo "Qwen4 batte K2".

## 2. Cosa fa andare veloce (e cosa no) — misurato

| Configurazione | t/s | Nota |
|---|---:|---|
| IQ1_M, pesi tutti in VRAM, engram su SSD | **35,4** | configurazione scelta |
| IQ1_S stessa configurazione | 32,0 | |
| IQ1_S + MTP depth 1 (p-min 0,75) | 34,4 | accettazione 82% |
| IQ1_S + esperti CPU (`--cpu-moe`) + cache 2 GB | 18,0 | la RAM da 16 GB non regge: circa meta |
| IQ1_S + esperti CPU + cache 3,8 GB + MTP + 32K | 21,3 | |
| IQ1_M + MTP depth 1 | 31,2 | su questo quant il drafter non paga |
| IQ1_S + MTP depth 2 | 33,8 | accettazione 64%, peggio di depth 1 |

Regole che ne derivano (per questa macchina):

1. **Il disco conta piu della quantizzazione.** Con la tabella engram su D: (HDD, 34 MB/s) il
   server non diventava pronto in 6 minuti; su C: (SSD, 277 MB/s) carica in 5-6 minuti e poi
   tiene 35 t/s. Se un modello Qwen4 sembra rotto, controllare prima su quale disco sta.
2. **`--cpu-moe` e una trappola qui**: con 16 GB di RAM gli esperti in RAM fanno paging e la
   velocita si dimezza. Il three-tier funziona sui banchi da 26 GB di RAM, non su questo.
3. **MTP depth 1 e il massimo utile**, depth 2 e piu lento, depth 3+ peggio (issue note).
4. **`--load-mode none` non parte**: la tabella engram da 10,7 GB dovrebbe stare tutta in RAM.
5. **Il motore conta quanto la quantizzazione**: NInfer con esperti in RAM e cache GPU 6144 MiB
   arriva a **39,2 t/s** sullo stesso IQ1_S (llama.cpp: 32), a scapito di ~1 punto di duro
   (72,7 vs 73,9, dentro il rumore). La cache 2048 (27 t/s) e 4096 (37,2) mostrano che e la
   cache专用的 expert a fare la differenza. NInfer pero accetta solo i suoi `.ninfer`, quindi
   **non si puo** (senza conversione) abbinare la sua velocita alla qualita di IQ1_M.

## 3. Limiti reali della macchina (misurati)

- **Contesto**: 73728 token parte e sta in VRAM (a 64K: 2/2 aghi trovati, prefill **711 t/s**,
  decode dopo il prompt 13,3 t/s). A 131072 e a 262144 il server **non parte**: il KV a q8_0
  non entra nei 12 GB. Il "1M di contesto" nativo non e raggiungibile su questa scheda con
  questo engine.
- **VRAM**: engram 10,7 GB in RAM + pesi 10,8 GB in VRAM + KV: rimane ~1 GB di margine.
- **NInfer** con esperti tutti in device: 31-35 t/s (modello letto dall'HDD). Il confronto
  "host experts + cache GPU" e in coda.
- **Strata** con il pack Compact: richiede la preparazione del pack (`native_experts.txt`, CPU
  senza AVX-512): `strata.exe --pack` rifiuta l'avvio. Strada documentata in
  `docs/RICERCA-2026-12-05-QWEN4.md`, da sistemare con il percorso `strata launch`.

## 4. Problema da tenere d'occhio (GPU)

Durante la notte **tre modelli** (K2-Horizon-7B, DeepSeek-V4.1-distill-9B e Bonsai-2.5-27B)
hanno prodotto ripetuti `CUDA error: an illegal memory access`, confermati nel log di sistema
da eventi `nvlddmkm 153`. Qwen4 ha invece completato 80+ richieste lunghe e i benchmark interi
senza un errore. Il crash non dipende dalla build (succede anche su b12141) ne dalle flag: una
singola richiesta breve passa, il crash arriva dopo ~1.400-1.800 token generati. **Aprire gli
occhi**: potrebbe essere driver (reinstall con DDU) o un problema hardware che inizia a
manifestarsi. Conseguenza pratica: stasera non si possono rieseguire i modelli di riferimento
per un confronto di qualita testa a testa.

## 5. Come sono stati fatti i test

- Velocita: `core-speed` (4 prompt, 300 token, T=0, seed 1-2), `tools/speedtest.py`.
- Qualita: `duro` (88 domande: math, code, mmlu) con `--think` per la modalita pensante.
- Agente: `agente.py` (12 compiti con chiamate di funzione, punteggio sullo stato finale).
- Lungo contesto: `lungo.py` con aghi a profondita note.
- Configurazioni, comandi e ordine: `data/queue.json` e gli script in
  `<LAB>/scripts/` (`run_lab.py`, `run_duro.py`).

## 6. Prossimi passi (in ordine)

1. NInfer con esperti host + cache GPU 2/4 GB (modello spostato su SSD): e il principale
   concorrente di velocita che non abbiamo ancora misurato.
2. Provare la strada `strata launch` con il pack Compact preparato dal setup.
3. Verificare se il crash della GPU dipende dal driver.
4. Confronto onesto di qualita: rieseguire un modello di riferimento (es. Bonsai 2.5 o Inkling
   2 Mini, che non crashano) con lo stesso `duro` di oggi, cosi da poter dire chi vince.