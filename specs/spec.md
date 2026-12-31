# Spec — Especificação Funcional, Contexto e Caso de Uso

## 1. Contexto do Projeto
Este projeto automatiza a conversão de filmes, vídeos e músicas com áudio estéreo (`2.0`) — como dublagens nacionais, faixas originais em 2 canais, `.mp3`, `.flac` ou `.wav` — para um arquivo com áudio **Surround Multicanal (`5.1` padrão ou `7.1` opcional)**, rodando de forma autônoma pelo agente **Antigravity** dentro de uma Máquina Virtual (fase inicial `UC-01`) e evoluindo para um serviço conteinerizado com **Laravel, RabbitMQ, `aria2c` e GPU NVIDIA** no host (`UC-02`).

Em vez de apenas duplicar canais (o que gera som artificial ou eco nos diálogos), o sistema utiliza **separação de fontes por Inteligência Artificial** (`BS-Roformer` ou `Demucs`) para isolar vozes de trilha sonora/efeitos, aplica limpeza vocal e distribui cada elemento nos canais físicos corretos via **FFmpeg**.

---

## 2. Caso de Uso Principal (`UC-01`)
- **Identificador:** `UC-01 — Upmix Automatizado de Mídia Estéreo (Vídeo e Áudio) para Surround`
- **Ator Principal:** Agente Autônomo Antigravity
- **Entrada de Referência:** Arquivo de vídeo (`.mp4`, `.mkv`, `.mov`, `.avi`) ou música/áudio puro (`.mp3`, `.flac`, `.wav`) localizado na raiz do projeto (`filme_original_stereo.*` ou faixa estéreo equivalente), contendo áudio `2.0`.
- **Saída Produzida:**
  - **Se entrada for Vídeo (`.mp4`, `.mkv`, `.mov`, `.avi`):** `filme_final_surround.mkv` na raiz do projeto, contendo faixa de vídeo original intacta (`-c:v copy`), nova faixa de áudio surround `5.1` (padrão) ou `7.1` (configurável) em `eac3`/`ac3`, legendas e capítulos preservados.
  - **Se entrada for Áudio Puro (`.mp3`, `.flac`, `.wav`):** `*_surround.flac` (lossless `5.1`/`7.1` a $48000\text{ Hz}$) ou `*_surround.m4a` (`eac3`/`ac3`), preservando metadados/tags originais (`-map_metadata 0`).

### Fluxo Principal (Sucesso)
1. O agente inspeciona o ambiente da VM (CPU/GPU, RAM, disco e `ffmpeg`).
2. O agente prepara o ambiente Python em `.venv` e baixa os pesos do modelo de separação (**BS-Roformer** como modelo primário de alta precisão; **Demucs `htdemucs`** como alternativa otimizada para CPU).
3. O agente extrai o áudio da mídia de referência em WAV PCM $48\text{ kHz}$ / 24-bit.
4. O modelo de IA separa o áudio estéreo em faixas (*stems*):
   - **4 *stems* (padrão `demucs` / `htdemucs`):** `vocals.wav`, `drums.wav`, `bass.wav` e `other.wav`;
   - **2 *stems* (fallback `bs-roformer`):** `vocals.wav` e `instrumental.wav`.
5. O módulo de restauração vocal (`DeepFilterNet` ou cadeia DSP) limpa ruídos e compressão apenas em `vocals.wav`.
6. O FFmpeg executa o roteamento espacial (`filter_complex`) e normalização EBU R128, gerando a trilha multicanal `5.1` ou `7.1` e remuxando com o vídeo original (quando houver) ou exportando o áudio surround com metadados preservados.
7. O validador audita o arquivo final e limpa os temporários.

### Fluxos Alternativos / Exceções
- **Exceção E1 (VM sem GPU NVIDIA):** O agente alterna automaticamente para inferência em CPU com *chunking* reduzido ou seleciona `demucs` (`htdemucs`) para evitar estouro de memória.
- **Exceção E2 (Áudio original com múltiplas faixas):** O agente seleciona a primeira faixa estéreo (`0:a:0`) ou a faixa marcada no idioma alvo, mantendo opcionalmente a faixa original como secundária se configurado.
- **Exceção E3 (Entrada de música / áudio puro sem vídeo):** O agente detecta `has_video == False` via `ffprobe`, ignora `-c:v copy` e aplica o smoke test adaptativo de duração curta (`-ss 00:00:30 -t 30` se duração $\ge 60\text{s}$, ou início `00:00:00` se faixa curta).

---

## 3. Especificação de Engenharia de Áudio (FFmpeg Matrix)

### 3.1. Layout Padrão: Surround 5.1 (`channel_layout=5.1`)
- **Codec de Saída:** `eac3` a `640 kbps` (ou `ac3` a `640 kbps`), $48000\text{ Hz}$ (ou `flac` multicanal em modo áudio puro quando solicitado).
- **Distribuição de Canais (modo 4 *stems* `htdemucs`):**
  - **FC (Front Center):** `vocals_clean.wav` em mono + `highpass=f=85` + realce de presença (`3 kHz`, `+1.5 dB`) + compressão leve.
  - **LFE (Subwoofer):** `bass.wav` em mono (`lowpass=f=100:poles=2`) somado a `0.35` de `drums.wav` (`lowpass=f=80:poles=2`) com ganho `1.05`.
  - **FL / FR (Front Left / Right):** `drums.wav` + `other.wav` em estéreo + `12%` de `vocals_clean.wav`.
  - **BL / BR (Back Left / Right):** `other.wav` via matriz **Mid/Side** (`0.80*L - 0.60*R` / `0.80*R - 0.60*L`), `highpass=f=140`, `lowpass=f=7000`, `allpass=f=800`, atraso assimétrico `adelay=14|21` e `volume=0.85`.
  - *(No fallback 2 *stems* `bs-roformer`, `instrumental.wav` alimenta `FL/FR`, `LFE` e o mesmo bloco Mid/Side traseiro.)*

### 3.2. Layout Opcional: Surround 7.1 (`channel_layout=7.1`)
- **Codec de Saída:** `eac3` a `768 kbps` (ou `flac` multicanal), $48000\text{ Hz}$.
- **Distribuição de Canais:**
  - Mantém **FL, FR, FC, LFE** idênticos ao `5.1`;
  - **SL / SR (Side Left / Right):** `other.wav` em Mid/Side (`0.85/0.55`), `highpass=f=120`, `lowpass=f=8500`, `adelay=10|14`, `volume=0.80`;
  - **BL / BR (Back Left / Right):** `other.wav` em Mid/Side (`0.70/0.70`), `highpass=f=160`, `lowpass=f=6000`, `allpass=f=600`, `adelay=22|28`, `volume=0.75`.

### 3.3. Normalização de Loudness
- Aplicação de normalização **EBU R128** (`loudnorm=I=-23:TP=-2.0:LRA=11`) garantindo volume cinematográfico equilibrado sem distorção.

---

## 4. Extensibilidade e Novos Argumentos (`UC-01` & `UC-02+`)
> **Instrução ao Operador / Agente:** Ao adicionar novos recursos ou flags CLI ao projeto, registre-os abaixo sem remover especificações anteriores:

| Versão / UC | Flag CLI (`src/upmix_pipeline.py`) | Valores Aceitos | Padrão | Descrição Funcional |
| :--- | :--- | :--- | :--- | :--- |
| `UC-01` | `--channels` | `5.1`, `7.1` | `5.1` | Define o layout multicanal de saída. |
| `UC-01` | `--model` | `auto`, `bs-roformer`, `demucs` | `auto` | Seleciona o motor de separação de stems. |
| `UC-01` | `--enhance` | `true`, `false` | `true` | Ativa restauração vocal via DeepFilterNet. |
| `UC-01` | `--smoke-test` | `true`, `false` | `false` | Executa corte piloto (120s em filmes a partir de 00:10:00; 30s iniciais em músicas/áudio puro). |
| `UC-01` | `--force` | `true`, `false` | `false` | Ignora cache de `EXECUTION_LOG.md` e força reprocessamento. |
| `UC-01` | `--codec` | `auto`, `eac3`, `ac3`, `flac` | `auto` | Codec de áudio final (`flac` permitido em áudio puro e `7.1`). |
| `UC-01` | `--media-type` | `auto`, `video`, `audio` | `auto` | Força modo vídeo ou áudio puro; `auto` detecta via `ffprobe`. |
| `UC-01` | `--audio-track` | inteiro (`0+`) | `0` | Índice da faixa de áudio de entrada. |
| `UC-01` | `--keep-original-audio` | `true`, `false` | `false` | Mantém a faixa estéreo original como secundária (quando aplicável). |
| `UC-01` | `--chunk-sec` | inteiro (`s`) | `120` | Tamanho dos blocos para chunking anti-OOM em CPU. |
| `UC-02` | `--job-id` | UUID / string | `None` | Identificador do job no Laravel para callbacks de telemetria. |
| `UC-02` | `--callback-url` | URL HTTP | `None` | Endpoint interno Laravel para envio de progresso e logs. |
| `UC-02` | `--internal-token` | string | `None` | Token de autenticação interna entre Python e API Laravel. |

---

## 5. Caso de Uso Secundário (`UC-02` — Orquestrador Web Laravel, RabbitMQ, Pipeline PHP/Python e GPU NVIDIA)
- **Identificador:** `UC-02 — Serviço Docker GPU com Laravel Pipeline, RabbitMQ, Health-Check e Retenção de 72h`
- **Pré-requisito:** `UC-01` concluído e validado no Gate 2 (`T00`–`T12`).
- **Stack do Serviço:**
  - **Backend & UX Web:** PHP 8.3+ / Laravel (API REST, UX Web, `Illuminate\Pipeline\Pipeline`, `Symfony\Component\Process\Process` com controle de PID e persistência de estado/logs).
  - **Broker de Filas:** RabbitMQ (`queue.ingest`, `queue.upmix`, `queue.audit`, `queue.cleanup` com plugin `rabbitmq_delayed_message_exchange` para retenção de 72h).
  - **Motor P2P / Torrent:** `aria2c` (`--enable-dht=true`, `--seed-time=0`, `--bt-stop-timeout`) isolado em `/data/media/incoming/<job_id>/` para download de *magnet links* e `.torrent`.
  - **Motor IA & Áudio:** Scripts Python validados (`src/upmix_pipeline.py`, `src/validator.py`, `src/env_check.py`) executados com acesso direto à GPU NVIDIA (`--gpus all`) e callbacks HTTP de telemetria para a API Laravel.

### 5.1. Topologia de Filas Encadeadas
1. **`queue.ingest` (Entrada HTTP / P2P Torrent via `aria2c`):**
   - Recebe upload multipart via HTTP ou *magnet link* / `.torrent` em `/data/media/incoming/<job_id>/` para formatos `.mp4`, `.mkv`, `.mov`, `.avi`, `.mp3`, `.flac` e `.wav`.
   - Para pacotes multi-arquivo, seleciona o maior arquivo de mídia válido via `ffprobe` e registra o diretório inteiro do job para limpeza futura.
   - Aplica o **Gate de Prontidão** (existência física no volume do contêiner, ausência de `.aria2`/`.part` e leitura válida de headers via `ffprobe`) antes de publicar o job na fila seguinte.
2. **`queue.upmix` (Processamento GPU NVIDIA com Laravel `Pipeline`):**
   - Worker exclusivo com concorrência `1` (`--gpus all`) que encadeia os estágios via `Illuminate\Pipeline\Pipeline`:
     - **Estágio A (`SmokeTestUpmixPipe` — Amostra `T10`):** Gera e valida o clipe piloto (120s em -ss 00:10:00 para vídeos; 30s iniciais em -ss 00:00:00 para músicas) e disponibiliza imediatamente na interface Web.
     - **Estágio B (`FullMovieUpmixPipe` + `ValidateGate2Pipe`):** Executa o upmix completo e valida no Gate 2 (`src/validator.py`).
3. **`queue.audit` (Liberação & Agendamento TTL):**
   - Disponibiliza o arquivo final na Web, limpa `work_tmp/<job_id>`, registra métricas em `memory/EXECUTION_LOG.md` e agenda a expiração de 72h (`259200s`) na `queue.cleanup`.
4. **`queue.cleanup` (Expiração Automática em 3 Dias):**
   - Executa a remoção definitiva dos arquivos originais baixados/enviados (`/data/media/incoming/<job_id>/`), amostras `T10` e arquivos finais após **72 horas (3 dias)** (com varredura horária de backup via Laravel Scheduler), preservando os registros históricos em `memory/EXECUTION_LOG.md`.

### 5.2. Observabilidade, Cancelamento e Health-Check
- **Observabilidade em Tempo Real:** Callbacks HTTP dos scripts Python alimentam a API Laravel, atualizando a UX Web (via SSE/polling) com fase atual, progresso percentual, logs em tempo real e métricas de validação desde o início do upmix até a entrega.
- **Cancelamento Sob Demanda:** O usuário pode cancelar qualquer job ativo pela Web (`POST /api/jobs/{id}/cancel`), encerrando imediatamente o processo ativo (`aria2c` durante ingestão ou Python/FFmpeg durante upmix via `SIGTERM`/`SIGKILL` no PID registrado), interrompendo a `Pipeline` e limpando `/data/media/incoming/<job_id>` e `work_tmp/<job_id>`.
- **Health-Check de Inicialização (`GET /api/health`):** Audita a presença e sintaxe dos scripts em `src/`, binários `ffmpeg`/`ffprobe`/`aria2c`, bibliotecas Python obrigatórias e integridade somente leitura de `specs/constitution.md`, bloqueando a subida dos workers no `docker-compose.yml` enquanto o ambiente não estiver saudável.

### 5.3. Contratos de API (Laravel)
| Rota | Método | Origem | Descrição |
| :--- | :--- | :--- | :--- |
| `/api/health` | `GET` | Docker / Monitor | Executa `src/env_check.py --json` verificando scripts Python, libs e binários (`ffmpeg`, `ffprobe`, `aria2c`); retorna `200 OK` ou `503`. |
| `/api/jobs/upload` | `POST` | UX Web | Recebe vídeo ou música (`.mp4`, `.mkv`, `.mov`, `.avi`, `.mp3`, `.flac`, `.wav`) via HTTP e despacha para `queue.ingest`. |
| `/api/jobs/magnet` | `POST` | UX Web | Recebe `magnet` URI ou `.torrent`, verifica disco ($\ge 25\text{ GB}$) e despacha para `queue.ingest`. |
| `/api/jobs/{id}` | `GET` | UX Web | Estado nas filas, etapa da `Pipeline`, progresso %, link da amostra `T10`, link final e `expires_at`. |
| `/api/jobs/{id}/stream` | `GET` | UX Web | Stream SSE de observabilidade e logs em tempo real desde o início do `upmix`. |
| `/api/jobs/{id}/cancel` | `POST` | UX Web | Cancela ingestão (`aria2c`) ou mata subprocesso Python/FFmpeg ativo e limpa temporários. |
| `/api/jobs/{id}/sample` | `GET` | UX Web | Download/stream da amostra `T10` assim que concluída a Etapa A. |
| `/api/jobs/{id}/download` | `GET` | UX Web | Download do arquivo surround final enquanto `now < expires_at`. |
| `/api/internal/jobs/{id}/telemetry` | `POST` | Python CLI | Callback interno autenticado para registro de progresso, logs, amostra `T10` e métricas `ffprobe`. |