# Benchmark Qwen3.8 su GB10, uso singolo / Claude Code

Hardware rilevato: una NVIDIA GB10, aarch64, circa 121 GiB di RAM condivisa,
driver 580.173.02. Immagine locale: `vllm/vllm-openai:qwen38`.
I benchmark vLLM e SGLang usano Python 3 e Docker con accesso GPU.
Il setup nativo di Hibana è documentato sotto.

## Hibana e Flash-Next su DGX Spark

Hibana espone l'API OpenAI Chat Completions e Anthropic Messages su
`127.0.0.1:30004`. Entrambi i profili usano Qwen3.8-Flash-Next, MTP con
quattro draft, verifica esatta rispetto ai pesi in uso, contesto da 262.144
token e una richiesta alla volta.

### Installazione su un altro Spark

Serve un host Linux aarch64 con **un NVIDIA GB10 da 128 GB**, driver NVIDIA 580
o successivo e CUDA Toolkit 13 in `/usr/local/cuda`. DGX OS include driver e toolkit. Su Ubuntu/Debian, installa gli strumenti di sistema mancanti con
`sudo apt-get install git curl ca-certificates tmux util-linux build-essential`.

```bash
git clone https://github.com/miciav/benchmark-qwen.git
cd benchmark-qwen
./setup-hibana.sh
./run-hibana.sh start w3
```

Il setup installa uv se manca, clona Hibana alla revisione verificata
`d474b74`, sincronizza l'ambiente Python dal lockfile e scarica i checkpoint
fissati da Hibana. I pesi a 3 bit vengono verificati con SHA-256. Il setup è
rieseguibile e riusa la cache. Per preparare solo NVFP4 usa
`./setup-hibana.sh nvfp4`. Per aggiungere i 3 bit in seguito usa
`./setup-hibana.sh w3`.

Su un host vuoto, prevedi **circa 200 GiB liberi** per entrambi i profili.
Il checkpoint NVFP4 occupa circa 126 GiB e i pesi calibrati altri 48 GiB.
L'ambiente Python e le cache di compilazione richiedono ulteriore spazio.
Per usare un altro disco, imposta `HIBANA_HOME` per l'installazione e i pesi
calibrati e `HIBANA_HF_CACHE` per il checkpoint base. Usa gli stessi valori
nel setup e nel launcher. I default sono `~/hibana-flashnext-eval` e
`~/.cache/huggingface`.

### Avvio, cambio di profilo e arresto

```bash
./run-hibana.sh start nvfp4    # Pesi RadixArk originali
./run-hibana.sh start w3       # Copie calibrate a 3 bit
./run-hibana.sh status
./run-hibana.sh logs
./run-hibana.sh down          # Ferma il servizio e libera GPU e RAM
```

`start` riusa lo stesso profilo se è già pronto. Quando cambi profilo,
il riavvio svuota la cache KV e può richiedere qualche minuto. `down`
conserva checkpoint, ambiente e log su disco. La sessione del tunnel SSH si chiude dal client con Ctrl+C. Il launcher attende che
l'API risponda prima di dichiarare il servizio pronto. Se ci sono richieste
attive, il cambio e l'arresto ordinario si fermano. Usa
`./run-hibana.sh down --force` per interromperle esplicitamente.

### Tensor parallelism su due Spark

Collega le porte ConnectX delle due Spark, assegna un IPv4 statico a ciascun
lato del collegamento RoCE e usa la stessa MTU su entrambe. Nella coppia
`gx10-1b52` / `gx10-2ef0` gli indirizzi sul primo link sono `10.254.35.1/30`
e `10.254.35.2/30`. Il secondo link usa `10.254.36.1/30` e `10.254.36.2/30`.
Dalla prima Spark, `ssh -o BatchMode=yes 10.254.35.2 hostname` deve funzionare
con una chiave e la chiave host già verificata. Serve lo stesso utente sui due
nodi e `rsync`, CUDA 13 e `libibverbs-dev` su entrambi.

Prepara i pesi sulla prima Spark con `./setup-hibana.sh nvfp4` o
`./setup-hibana.sh w3`. Poi avvia dalla prima Spark:

```bash
./run-hibana.sh start nvfp4 --peer 10.254.35.2
# Dopo il setup dei pesi calibrati:
./run-hibana.sh start w3 --peer 10.254.35.2
./run-hibana.sh status
./run-hibana.sh down
```

Hibana sincronizza checkout, ambiente e modello sulla seconda Spark al primo
avvio. Prevedi spazio per il profilo su entrambi i dischi. Il percorso assoluto
di `HIBANA_HOME` deve coincidere sui due nodi. Sul secondo nodo, lascialo
assente o vuoto al primo avvio. Hibana mantiene quella directory come copia
del checkout principale e rimuove i file aggiunti solo sul secondo nodo.
L'API resta sulla prima Spark, quindi `run-claude-hibana.sh` va puntato lì.

### Claude Code su Hibana locale o remoto

Sul computer dove usi Claude Code, clona questo repo ed esegui il launcher
dalla directory del progetto su cui vuoi lavorare. Servono `claude`, `curl`
e `python3`, più `ssh` per il collegamento remoto.

```bash
~/benchmark-qwen/run-claude-hibana.sh
```

Il launcher verifica che Hibana serva Flash-Next sulla porta locale 30004.
Se non lo trova, chiede l'IP o l'host SSH, per esempio `michele@192.0.2.10`.
Apre un tunnel sulla porta locale 33004 e verifica il modello remoto prima
di avviare Claude Code. Il tunnel dura quanto la sessione Claude Code.
La configurazione del client è isolata in `~/.claude-qwen-hibana` e usa
la finestra di 262.144 token. Lo script si collega a un server già avviato.

Per indicare il server direttamente e passare argomenti a Claude Code:

```bash
~/benchmark-qwen/run-claude-hibana.sh --remote utente@server -- --continue
```

### Auto mode con classificatore locale

Con Claude Code 2.1.302 o successivo, il launcher configura le richieste di
classificazione di Auto mode per usare lo stesso modello su Hibana. Per
avviare dal Mac una sessione in Auto mode:

```bash
~/benchmark-qwen/run-claude-hibana.sh --remote michele@149.132.179.35 -- --permission-mode auto
```

Il controllo delle azioni resta attivo. Le richieste di classificazione
usano lo stesso endpoint delle richieste di coding e possono aggiungere
latenza prima dell'esecuzione di un comando. Le impostazioni del
classificatore non selezionano la modalità di permessi.
[Documentazione Claude Code](https://code.claude.com/docs/en/permission-modes#choose-the-classifier-model)

### Velocità di generazione in diretta

Dal Mac, apri un secondo Terminale mentre usi Claude Code:

```bash
~/benchmark-qwen/watch-hibana.sh --remote michele@149.132.179.35
```

Sulla Spark che espone l'API, puoi usare `./watch-hibana.sh` direttamente.
Il monitor indica la velocità di generazione del server circa ogni secondo,
inclusi i token di ragionamento. Durante il prefill o le pause può segnare
zero. Premi Ctrl+C per uscire.

## Avvio

Per usare direttamente la configurazione migliore con Claude Code:

```bash
cd ~/benchmark-qwen
./run-claude-qwen.sh
```

Lo script avvia `Qwen/Qwen3.8-27B-FP8` con KV cache FP8, MTP a 3 token,
modalità interattiva, `max-num-seqs=4`, `max-num-batched-tokens=8192`, contesto massimo 131072 e memoria GPU a 0,75. Attende che
vLLM risponda su `/health`, poi imposta `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`
e `ANTHROPIC_AUTH_TOKEN` locali e `ANTHROPIC_MODEL` e lancia Claude Code nella directory corrente. Imposta entrambi i metodi di autenticazione perché Claude Code dà precedenza a `ANTHROPIC_AUTH_TOKEN` se è già presente nell'ambiente. vLLM
fornisce l'Anthropic Messages API su `/v1/messages`; la chiave locale evita di
lasciare l'endpoint senza autenticazione, anche se è pubblicato solo su localhost.

Claude Code usa una directory di configurazione separata, `~/.claude-qwen-local`,
così non legge il login OAuth usato da altre sessioni Claude/DeepSeek. Le normali
funzioni del client restano disponibili; `--bare` rimane come opzione diagnostica.
Lo script dichiara un contesto di 131072 token, limita l'output a 8192 e compatta
automaticamente a 106496. Restano 24576 token fra la soglia e il limite: 8192
per l'output e 16384 per risultati dei tool e crescita del turno.

Quando Claude Code termina, il container resta attivo per default: riaprendo lo
script il modello viene riutilizzato senza un nuovo caricamento. Per rimuoverlo
automaticamente alla chiusura:

```bash
./run-claude-qwen.sh --cleanup
```

Con `--keep-server` ottieni esplicitamente il comportamento persistente, mantenuto
anche come alias compatibile.

Se Claude Code mostra ancora un conflitto di autenticazione, verifica che stia
usando la directory isolata. La modalità minimale resta disponibile:

```bash
./run-claude-qwen.sh --bare
```

`--bare` evita OAuth, keychain, plugin, hook e auto-memory per quella sessione;
usalo se vuoi solo verificare il collegamento al modello locale.

In quel caso il processo lanciato dallo script termina ma il server resta nel
container `qwen-claude-$USER`. Per cambiare contesto, memoria o porta:

```bash
QWEN_MAX_MODEL_LEN=131072 QWEN_MEMORY_UTILIZATION=0.75 ./run-claude-qwen.sh
QWEN_PORT=8001 ./run-claude-qwen.sh
QWEN_AUTO_COMPACT_WINDOW=100000 ./run-claude-qwen.sh
QWEN_MAX_OUTPUT_TOKENS=4096 ./run-claude-qwen.sh
```

Per passare opzioni a Claude Code, usa `--`:

```bash
./run-claude-qwen.sh -- --continue
```

Il primo avvio può richiedere diversi minuti per caricare i pesi e compilare i
kernel. Se vLLM termina durante l'avvio, lo script stampa i log del container.

Confronto breve a memoria ridotta, con contesto e impostazioni uguali fra precisioni:

```bash
python3 bench.py --run --gpu-memory-utilization 0.75 \
  --profiles quick-bf16,quick-fp8,quick-fp8-mtp,quick-nvfp4,quick-nvfp4-mtp \
  --context 65536 --inputs 2048 --output-tokens 256 \
  --cache-modes cold --requests 2 --repeats 1
```

Questi quattro profili usano interactivity, O2, batch 8192, max-num-seqs 4 e KV auto.
Il terzo aggiunge MTP 3 al secondo. Il primo mantiene i pesi originali, il quarto usa
Inferact NVFP4. È una prima selezione, non una classifica definitiva.
`--gpu-memory-utilization` è salvato nel piano; la ripresa delle vecchie sessioni
mantiene 0.90 e non cambia i risultati già raccolti.

```bash
cd ~/benchmark-qwen
# Visualizza il piano, senza avviare container o scaricare modelli:
python3 bench.py

# Primo confronto breve, comprende la configurazione FP8 proposta:
python3 bench.py --run --profiles baseline,single-8k,interactive,mtp-3,user-fp8-mtp \
  --inputs 2048 --cache-modes cold --requests 2 --repeats 1

# Confronto completo sui profili predefiniti:
python3 bench.py --run

# Approfondimento delle configurazioni finaliste, anche su contesti lunghi:
python3 bench.py --run --profiles single-8k,mtp-3,user-fp8-mtp \
  --context 131072 --inputs 16384,65536,120000 --repeats 3

# Quantizzazione dei pesi, opzionale (scarica checkpoint aggiuntivi):
python3 bench.py --run --profiles weights-fp8,weights-nvfp4,nvfp4-mtp-3
```

Lo sweep completo può richiedere ore: il piano indica il numero di prove.
Ogni configurazione ricarica il modello e può compilare kernel/CUDA graph.
I checkpoint mancanti vengono scaricati nella cache Hugging Face.
Non eseguire altri carichi GPU durante il confronto. La porta 8000 deve essere libera;
puoi cambiarla con `--port`. Lo script non ferma servizi preesistenti.
Ctrl+C rimuove il container del benchmark e conserva i risultati già raccolti.

## DFlash2: esecuzione operativa

Questa è una qualifica separata del percorso SGLang DFlash2 sulla GB10. Sul nodo host
servono Python 3 standard library, Docker e accesso alla GPU; il primo avvio scarica
immagini e checkpoint nella cache Hugging Face e può consumare circa 40–65 GB.
Prima di creare un container, `start` richiede almeno **70 GiB liberi** sia sul
filesystem di `HF_CACHE` sia su quello di `DockerRootDir`, rilevato da Docker.
La soglia conservativa supera il preflight di 70 GB previsto dal piano; si può
impostare esplicitamente con `MIN_FREE_GIB=...` (intero positivo). Il controllo
mostra percorso, spazio richiesto e disponibile e blocca pull/avvio se lo spazio
non basta o non è misurabile. Non elimina dati. Il riuso di un server già pronto
non richiede questo margine aggiuntivo.
L'immagine è fissata a
`lmsysorg/sglang@sha256:00205b89f74691f76a0ffbd6846376d9323971930a5d59bf63a65dadc7d67927`.
Il modello target è `RadixArk/Qwen3.8-27B-NVFP4` (revision
`319f741cce68d7914884900c138a1fbb70a42f30`) e il draft è
`maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal` (revision
`bd7a934213c47a9e7ef69eef36bb3325f47fd1f1`).

La prima esecuzione documentata usa memoria statica `MEM_FRACTION=0.80`:

```bash
cd ~/benchmark-qwen
./run-dflash2.sh start
./run-dflash2.sh test
./run-dflash2.sh status
./run-dflash2.sh stop
```

Per usare la stessa configurazione DFlash2 direttamente con Claude Code:

```bash
cd ~/benchmark-qwen
./run-claude-dflash2.sh

# Riprende una sessione Claude Code; il separatore -- passa gli argomenti al client.
./run-claude-dflash2.sh -- --continue
```

Il launcher avvia o riusa `run-dflash2.sh`, quindi collega Claude Code alla Messages
API SGLang locale. Dichiara la finestra nativa da **262144 token** tramite
`CLAUDE_CODE_MAX_CONTEXT_TOKENS` e lascia a Claude Code il calcolo della
auto-compaction. Non imposta `CLAUDE_CODE_MAX_OUTPUT_TOKENS`: per questo modello
personalizzato Claude Code 2.1.266 usa il proprio default di **32000 token**, già
conteggiato dentro la finestra complessiva. La configurazione del client è isolata in
`~/.claude-qwen-dflash2`.

L'effort predefinito è `medium`. È intenzionale: il default `high` di Claude Code non
è accettato dal chat template Qwen3.8, che supporta `low`, `medium` e `xhigh`. Si può
scegliere un altro valore supportato o limitare esplicitamente contesto/output:

```bash
QWEN_CLAUDE_EFFORT=xhigh ./run-claude-dflash2.sh
QWEN_CLAUDE_CONTEXT_TOKENS=200000 QWEN_CLAUDE_MAX_OUTPUT_TOKENS=16384 \
  ./run-claude-dflash2.sh
```

`QWEN_CLAUDE_CONTEXT_TOKENS` non può superare i 262144 token nativi. Il server resta
attivo alla chiusura; usare `--cleanup` per fermarlo oppure `--server-only` per caricare
soltanto il modello. `--bare` avvia Claude Code senza le personalizzazioni utente. Il
messaggio diagnostico `claude-code:unrecognized_model` è atteso per l'ID Qwen
personalizzato e non indica un errore della richiesta.

I comandi disponibili sono `start`, `test`, `status`, `logs` e `stop`. `start` avvia
il container nominato e attende health, modello servito e inizializzazione DFlash2;
`test` esegue il client benchmark e lascia il server residente (server remains resident after `test`); `status` ripete i
controlli; per mostrare la diagnostica usare `./run-dflash2.sh logs`; `stop` rimuove solo il container posseduto
dallo script. La porta predefinita è `8888` e si può cambiare con `PORT=...`; la cache,
il timeout, il numero di ripetizioni e il percorso risultati sono configurabili tramite
le variabili documentate in `run-dflash2.sh`. Per un esperimento controllato successivo,
solo dopo che `0.80` è stabile, si può usare deliberatamente `MEM_FRACTION=0.90`.
Non aumentare automaticamente la memoria e non eseguire altri carichi GPU durante la prova.
Lo script rifiuta container con nome o label/configurazione incompatibili e non applica
fallback silenziosi: se DFlash2 non è inizializzato, la qualifica fallisce con i log.

Il primo avvio può richiedere diversi minuti per il pull dei dati, il caricamento dei
pesi e la compilazione dei kernel. I risultati finiscono in
`results-dflash2/<timestamp>/`; il log di avvio viene conservato in
`.sglang-dflash2.log`. Verificare nei log i marker esatti
`'speculative_algorithm': 'DFLASH'` (formato dizionario dell'immagine fissata;
è accettato anche `speculative_algorithm='DFLASH'`) e `Initialized DFLASH draft runner` prima di interpretare
le metriche. Il target di qualifica è almeno **60 tok/s** in decode; leggere insieme
decode tok/s, TTFT, latenza e correttezza/qualità dell'output: la qualità del codice e
del risultato conta in aggiunta al throughput (code quality matters in addition to
throughput).

Gli errori di avvio/verifica conservano log correnti, `deployment.json` e motivo
con stato della cattura in `results-dflash2/failures/<timestamp>/` (ignorato da
Git; personalizzabile con `FAILURES_DIR`). Un log privo dei marker non sostituisce
il precedente log verificato. Le credenziali presenti nell'ambiente e i valori
di token/chiavi o header Bearer riconoscibili vengono oscurati prima di scrivere
i log; la configurazione contiene solo argomenti espliciti, senza dump dell'ambiente.

Il `config.json` di ogni nuova prova include `deployment`: digest immagine,
ID container, frazione memoria effettiva e argomenti Docker/SGLang con revision
target/draft. Il launcher lo passa tramite `--deployment-config`; usando il client
Python direttamente senza questa opzione, il campo è `null`. Solo un warm-up
fallito produce `warmup-error.json`, con risposta, eventi e tempi disponibili.
`REQUEST_TIMEOUT` limita l'intera richiesta, anche con stream lento o bloccato;
i byte parziali ricevuti restano negli artefatti di errore. Il client usa il timer
POSIX `SIGALRM` e va eseguito nel thread principale su Linux, come fa il launcher.

Come semplice evidenza di confronto raccolta in precedenza con il benchmark locale vLLM,
FP8+MTP ha misurato 18.67 tok/s e NVFP4+MTP 16.72 tok/s. Questi numeri sono confronti
vLLM esistenti, non risultati DFlash2 e non sostituiscono la qualifica descritta qui.

## Flash-Next: Qwen3.8-Flash-Next su SGLang

Configurazione del thread NVIDIA "Single DGX Spark: Qwen 3.8 Flash Next at
43tok/sec in coding" (setup di azampatti), portata alle convenzioni di questa
directory: porta solo su loopback, container etichettato, preflight prima
dell'avvio.

Un comando solo: scarica il checkpoint se manca, esegue l'installer upstream se
i patch mancano, avvia il server e apre Claude Code.

```bash
./run-claude-flashnext.sh          # tutto quanto sopra
./run-flashnext.sh start           # solo server (stessi passi, senza Claude)
./run-flashnext.sh download        # solo il checkpoint (~135 GB)
./run-flashnext.sh setup           # solo patch + tabella HashK
./run-flashnext.sh test            # benchmark tok/s con dflash_bench.py
./run-flashnext.sh status|logs|stop
```

`run-claude-flashnext.sh` riusa `run-claude-dflash2.sh` (config Claude isolata,
pulizia dell'ambiente, gestione dei segnali) cambiando solo launcher, porta
(8889), nome modello e directory di configurazione `~/.claude-qwen-flashnext`.
Server DFlash2 e Flash-Next possono quindi convivere su porte diverse.

### Prerequisiti, una tantum

Il checkpoint lo scarica `start` da solo quando manca o è incompleto (~135 GB,
206 safetensors). Il download gira dentro l'immagine SGLang, così l'host resta
con i soli prerequisiti dichiarati — Python 3 stdlib e Docker — ed è ripartibile:
se lo interrompi, il rilancio riprende da dove era. Per farlo prima e a parte:

```bash
./run-flashnext.sh download
```

`FLASHNEXT_DOWNLOAD=0` disattiva il download automatico e riporta `start` a
fallire con un messaggio. Prima di scaricare, il preflight pretende
`CHECKPOINT_FREE_GIB` (default 145) liberi sul filesystem della cache.

Il download gira con l'utente corrente e monta la cache su `/cache`, non su
`/root/.cache/huggingface`: nell'immagine `/root` è `drwx------`, quindi un
utente non root non riesce ad attraversarlo e fallirebbe con un
`PermissionError` su `.../token`, qualunque sia il proprietario della cache. Il
server invece gira da root e continua a usare `/root/.cache/huggingface`.

Perché funzioni, la cache deve appartenere all'utente: i container che hanno
scritto come root la lasciano di root. Rimetterla a posto non richiede
riscaricare nulla, è solo il proprietario:

```bash
docker run --rm -v ~/.cache/huggingface:/hf node:22-alpine chown -R $(id -u):$(id -g) /hf
```

Il preflight controlla `HF_CACHE`, `hub/` e `xet/` e stampa questo comando se
non sono scrivibili.

Anche i patch sm_121, il cast FP8 e la tabella HashK li fa `start` da solo,
eseguendo l'installer upstream quando mancano (`./run-flashnext.sh setup` per
farlo a parte, `FLASHNEXT_SETUP=0` per disattivarlo). Clona `flashnext-one-spark`
in `~/qwen38-flash-spark`, applica le patch e costruisce `ple_hashk_R4.pt` (~7
min su GPU); genera anche `~/launch-3.8flash.sh`, che qui non serve.

L'installer è di terzi e non è ricostruibile qui — sono ~500 righe che generano
patch Python e una tabella su GPU. Invece di `curl | bash` da `main`, lo script
lo prende a un **commit fissato** (`FLASHNEXT_INSTALLER_COMMIT`, default
`2dee9f3b`) e lo salva in `~/qwen38-flash-spark/install-3.8flash.sh` prima di
eseguirlo, così resta ispezionabile. Resta un limite: l'installer a sua volta
clona `deathbyorderfill/flashnext-one-spark` da `main`, che non possiamo fissare
senza forkarlo.

Spazio disco: checkpoint 135 GB + immagine 14 GB + tabella HashK ~13 GB, cioè
~162 GB. `MODE=2` evita la tabella. Nota: l'immagine SGLang di DFlash2 era
scaricata per digest e quindi risultava *dangling* — un `docker image prune`
generico la cancella; era protetta solo dal container fermo che la referenziava.

### Modalità e parametri

| Variabile | Default | Note |
| --- | --- | --- |
| `MODE` | `1` | 1 = tabella HashK R=4, contesto 200k (qualità migliore); 2 = PLE OFF, contesto 256k |
| `CTX` | 200000 / 256000 | contesto esplicito |
| `MEM_FRACTION` | `0.90` | ~91 GB di pesi in un budget statico di ~108 GB |
| `THINKING` | `medium` | `off`, `low`, `medium`, `xhigh`; impostato nel chat template lato server |
| `PORT` | `8889` | pubblicata solo su `127.0.0.1` |

Differenze volute rispetto allo script upstream: la porta è mappata su loopback
invece di `--network host`, il container porta l'etichetta
`com.michele.benchmark=qwen38-flashnext` e il modello è servito come
`qwen3.8-flash-next`. Restano upstream `--privileged`, `--ipc=host`,
`--shm-size 32g`, i quattro mount dei patch e `Q4X_FP8`.

La visione è disattivata (`--language-only`): solo testo. Su sm_121 il decoding
greedy non è bit-riproducibile, quindi una singola misura di tok/s va letta con
qualche punto di tolleranza.

I marker di log (`Q4X_FP8 ACTIVE`, `speculative_algorithm='NEXTN'`) sono
verificati come **avvisi**, non come errori: dipendono dalla versione
dell'immagine e non sono stati confermati su questa macchina. Health e
`/v1/models` restano invece bloccanti.

## Configurazioni

Tutte mantengono TP=1, utilizzo memoria 0.90 e i parser del comando originale.
La porta è pubblicata solo su localhost. I container conservano `--privileged --ipc=host`
del comando fornito. L'immagine viene fissata al suo ID per tutta la sessione.
Lo script aggiunge `-e VLLM_SERVER_DEV_MODE=1` per abilitare `/reset_prefix_cache`,
richiesto dal benchmark in questa versione di vLLM, e verifica `success: true`
nella risposta. Per il normale uso del server puoi omettere questa variabile.

| Profilo | Differenza dalla configurazione iniziale |
|---|---|
| baseline | Argomenti modello originali, incluso contesto automatico |
| single-2k / single-8k / single-16k | Contesto 65536 configurabile, max-num-seqs=4, prefix caching, chunked prefill, budget batch 2048/8192/16384 |
| interactive | single-8k + performance-mode interactivity, optimization-level 2 |
| mtp-1 / mtp-2 / mtp-3 | single-8k + MTP con 1/2/3 token speculativi |
| kv-fp8 | single-8k + cache KV FP8; pesi originali |
| user-fp8-mtp | Il secondo comando fornito: pesi Qwen FP8, contesto 131072 fisso, KV FP8, MTP 3, interactivity, O2 |
| weights-fp8 | single-8k con Qwen/Qwen3.8-27B-FP8 |
| weights-nvfp4 | single-8k con Inferact/Qwen3.8-27B-NVFP4 |
| nvfp4-mtp-3 | weights-nvfp4 + MTP 3 |

Sono candidati da misurare, non configurazioni già validate in inferenza su questa GPU.
Incompatibilità dei kernel, errori di avvio e OOM vengono salvati; lo sweep continua con
il profilo successivo. Non viene applicato un fallback silenzioso.
Non aumento automaticamente la memoria oltre 0.90 sulla GB10 con memoria condivisa.
`--max-num-seqs 4` lascia margine al server; il client genera sempre una richiesta alla volta.

## Metodo e risultati

Per riprendere una sessione interrotta:

```bash
python3 bench.py --resume results/<sessione>       # mostra prove complete e rimanenti
python3 bench.py --resume results/<sessione> --run # riprende
```

La ripresa rilegge parametri e ID immagine da `plan.json`: eventuali opzioni di workload
passate in CLI vengono sostituite dai valori originali. Le prove con stato `ok`, tutte
le richieste completate e metriche valide vengono saltate. I profili interamente completi
non vengono riavviati. Prima di riprovare un profilo parziale si archiviano i suoi file in
`attempts/`. Le prove interrotte o fallite vengono rifatte. La porta deve essere libera;
un eventuale container rimasto dalla precedente sessione va fermato dopo averne recuperato
i risultati. La ripresa non si collega al server esistente.

Si usa `vllm bench serve` della stessa immagine server, tramite `/v1/completions`.
Il client gira nello stesso container. Prompt sintetici, lunghezze fisse, temperatura 0,
EOS ignorato: ogni richiesta deve produrre lo stesso numero di token. Le ripetizioni
usano seed diversi ma identici fra configurazioni. I test non applicano il template chat.

- `cold`: prompt nuovi; cache azzerata prima di ogni prova, warmup con un prompt separato.
- `warm`: prefisso condiviso di lunghezza input meno 1024 token (metà input per input piccoli),
  una richiesta di warmup prima della misura. La prima richiesta misurata può riusare anche
  il suffisso del warmup; è una prova di riuso della cache, non una conversazione Claude Code esatta.
- 2048, 16384 e 32768 token in ingresso, 512 in uscita per default.
- 4 richieste per prova, 3 ripetizioni, concorrenza 1.

In `results/<sessione>/` trovi:

- `summary.csv`: misure e stato di ogni prova, incluse quelle fallite.
- `ranking.json`: classifica separata per lunghezza/cache, solo prove con tutte le
  ripetizioni complete e tutte le richieste riuscite.
- `<profilo>/launch.sh`: comando Docker riproducibile con immagine fissata.
  Dopo il benchmark lo puoi avviare con `bash results/<sessione>/<profilo>/launch.sh`.
- JSON nativi vLLM, log client/server, stato container e metriche Prometheus prima/dopo
  ogni prova, utili anche per verificare l'accettazione dei token MTP e il riuso cache.

La classifica ordina per **decode tok/s**, calcolati come 1000 / TPOT medio in millisecondi
di ciascuna prova e poi mediana delle ripetizioni. Sono una stima della velocità di decode
per richiesta, non il throughput complessivo. Con MTP il tempo inter-token può essere
irregolare perché arrivano più token insieme.
**Output tok/s** include anche il tempo di prefill; **TTFT** misura l'attesa del primo token.
Per Claude Code scegli il compromesso fra decode e TTFT sui contesti che usi davvero.
Non confrontare direttamente numeri ottenuti su lunghezze o modalità cache diverse.

```bash
python3 bench.py --summarize results/<sessione>
```

## Limiti per Claude Code

Questo misura il motore di inferenza, non l'integrazione Anthropic/Claude Code, la qualità
del coding, il reasoning o l'affidabilità delle chiamate ai tool. I parser restano abilitati,
ma non sono esercitati dall'endpoint completions. Prompt casuali possono cambiare molto
l'accettazione MTP rispetto a codice e conversazioni reali: prima di scegliere definitivamente,
confronta i finalisti sugli stessi task reali di Claude Code, con lo stesso reasoning effort.
FP8/NVFP4 e cache FP8 richiedono anche un controllo qualitativo. Più token/s non garantisce
che il task termini prima o correttamente. Il contesto dei profili ottimizzati è ridotto a 64K
per default; portalo a 128K se necessario prima del confronto finale.

## Fonti

- https://recipes.vllm.ai/Qwen/Qwen3.8-27B — checkpoint FP8/NVFP4 e MTP.
- https://docs.vllm.ai/en/stable/configuration/optimization/ — compromessi batch e latenza.
- https://docs.vllm.ai/en/stable/cli/bench/serve/ — benchmark e metriche.
- https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/ — cache quantizzata.
- https://forums.developer.nvidia.com/t/single-dgx-spark-qwen-3-8-flash-next-at-43tok-sec-in-coding/381859 — thread di riferimento Flash-Next.
- https://github.com/azampatti/GB10-3.8-Flash-Next — installer e flag SGLang Flash-Next.

Le opzioni CLI sono state confrontate anche con l'help dell'immagine locale.
