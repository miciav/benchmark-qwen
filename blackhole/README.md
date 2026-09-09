# 🕳️ Buco Nero Interattivo

Applicazione browser (Three.js + raymarching GLSL) che simula un buco nero
Schwarzschild con:

- **Lensing gravitazionale reale**: ogni raggio di luce viene integrato
  lungo la geodetica con l'accelerazione ottica `-1.5·rs·h²·r⃗/r⁵`.
  Il "disco" che si vede sopra e sotto il buco, e l'anello di fotoni,
  emergono dalla fisica, non da texture.
- **Disco di accrescimento** tra ISCO (3 rs) e 9 rs:
  - temperatura kepleriana `T ∝ r^(-3/4)` → colore corpo caldo (bianco
    all'interno, arancio-rosso all'esterno),
  - **Doppler relativistico**: la parte del disco che si avvicina è più
    luminosa e più "blu", quella che si allontana più scura e rossa
    (effetto *Interstellar*),
  - rotazione differenziale (ω ∝ r^(-3/2)) e striature proceduruali.
- **Campo stellare** procedurale con parallasse di lensing e nebulosa debole.
- **Tone mapping esponenziale** e gamma.

## Esecuzione

Serve una pagina via HTTP (i moduli ES non partono da `file://`):

```bash
cd ~/benchmark-qwen/blackhole
python3 -m http.server 8811 --bind 127.0.0.1
# poi apri http://127.0.0.1:8811/
```

Three.js r160 si carica da jsDelivr (serve internet al primo avvio).

## Controlli

| Input | Azione |
|---|---|
| Trascina | Orbita |
| Rotella | Zoom |
| Tasto destro | Pan |
| `R` | Reimposta vista |
| `H` | Nascondi/mostra pannello |

Pannello: massa (dimensione ombra), temperatura, opacità, velocità di
rotazione, qualità (passi di integrazione), scala di risoluzione
(performance), esposizione, toggle Doppler/stelle/auto-orbita.

## Note fisiche

Le unità sono geometriche (G=c=1): il raggio di Schwarzschild `rs` è la
scala di lunghezza. La velocità orbitale usata è `v = sqrt(rs/(2r))`
(massimo ≈ 0.41c all'ISCO); il fattore Doppler è
`δ = 1/(γ(1−β·n̂))` con boosting dell'intensità `δ³`.
La traiettoria dei raggi è un'approssimazione visiva standard (termine
post-newtoniano dominante), non la geodetica esatta in coordinate
Schwarzschild — ma è sufficiente per lensing, anello di fotoni e multi-immagine
del disco.
