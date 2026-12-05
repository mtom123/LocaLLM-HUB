# Diagnosi GPU RTX 3060 — 5 dicembre 2026

## Fatti misurati

- 18 eventi `nvlddmkm 153` nel log di sistema il 5/12, sempre **a coppie** (es. 03:10:22 e 03:10:30), tipico di un graphics exception + recupero del driver.
- Ogni coppia coincide **esattamente** con un crash dei miei benchmark su modelli non-Qwen4:
  - 03:10 / 03:15 / 03:29 / 03:34 → K2-Horizon-7B Q8_0 (4 tentativi, build b13001 e b12141, con e senza flash-attn)
  - 03:51 → DeepSeek-V4.1-Flash-1017-Distill-Qwen-9B Q4_K_M
  - 05:12 / 05:18 → Strata (contesto 262144 e 131072, KV troppo grande)
  - 06:54 → Bonsai-2.5-27B Q2_0
- **Nessun evento 153** invece durante le ore di test su Qwen4 (core-speed, duro 88 domande ×2, agente 12 compiti, lungo 64K, NInfer ×10): GPU al 95-100% per ore senza un errore.
- Nessun evento WHEA-Logger, nessun TDR/Display, nessun ECC o thermal slowdown. Driver 32.0.16.1060 del 9/6/2026. Stato attuale: 35 °C, 20% idle, 11,7 GB liberi.

## Ipotesi scartate

- **Clock del miner**: le note in `quantus/mining/QTC clock 1650.ps1` parlano di `SM Warp Exception: Misaligned Address` quando il miner spinge la GPU a 2242 MHz, ma i clock ora sono liberi (max 2100) e Qwen4 ha girato lo stesso senza errori. Quindi non è una condizione sufficiente. Resta un indizio sul fatto che la scheda sia sensibile a certi kernel.
- **Build di llama.cpp**: K2 crashato sia su b13001 sia su b12141 (quella "pinned" del lab).
- **Flag specifici**: crashato con `-fa on`, con `-fa off`, con KV q8_0 e con f16.
- **Memoria/VRAM**: i modelli che crashato sono piccoli (5-9 GB); Qwen4 usa 10-12 GB ed è stabile.
- **Surriscaldamento/power cap**: `HW Thermal Slowdown = Not Active`, `HW Power Brake = Not Active`.

## Interpretazione prudente

Il denominatore comune non è la dimensione né i flag, ma la **famiglia di architettura/kernel**: i modelli che crashato usano architetture con blocchi linear-attention/MTP diversi da quello di Qwen4. Poiché gli errori `nvlddmkm 153` sono lato driver, la causa più plausibile rimane un **difetto di stabilità della GPU/driver su certi kernel** (la nota del mining lo documenta per un carico diverso). Non è provato che sia hardware guasto: la scheda regge carichi molto pesanti per ore.

## Conseguenza operativa

- Qwen4 è affidabile su questa macchina e resta il modello di lavoro.
- I vecchi modelli non sono affidabili qui: se è necessario confrontarli, bloccare i clock a 1650 MHz come nello script del mining e ripetere il test.
- Se i crash ricompaiono **anche su Qwen4**, a quel punto vale la pena reinstallare il driver con DDU.
