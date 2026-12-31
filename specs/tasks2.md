# Tasks — Roteiro Executável do Agente Antigravity

O agente deve seguir rigorosamente as regras imutáveis em `specs/constitution.md`, as especificações funcionais em `specs/spec.md` e a arquitetura de execução em `specs/plan.md`.
- **Cláusula Pétrea:** Nunca altere, renomeie, sobrescreva ou adicione regras em `specs/constitution.md` sob nenhuma hipótese.
- **Regra de Idempotência:** Antes de executar qualquer tarefa (`Txx`), consulte `specs/tasks.md` e `memory/EXECUTION_LOG.md`. Tarefas já marcadas como `[x]` cujo artefato de saída exista e passe na validação técnica **não devem ser reexecutadas** (salvo se `--force true` for explicitamente informado).
- **Carimbo Obrigatório de Conclusão:** Imediatamente após concluir e validar cada tarefa, marque `[x]`, registre os detalhes técnicos em `memory/EXECUTION_LOG.md` (resumo, parâmetros, tempo, recursos e saída do `ffprobe`), documente ajustes em `memory/KNOWN_ISSUES.md` e adicione ao final da linha da tarefa: `-> [Concluído: AAAA-MM-DD HH:MM | Artefato: <caminho_ou_status>]`.

---

## Fase 0 — Inicialização da Memória e Base de Conhecimento

* [ ] **T00 — Inicializar Base de Conhecimento (`memory/`):** Verificar se o diretório `memory/` e os arquivos `memory/EXECUTION_LOG.md` e `memory/KNOWN_ISSUES.md` já existem na raiz do workspace; caso não existam, criá-los com cabeçalho estruturado para registrar auditorias de execução, métricas de hardware/validação, decisões arquiteturais e lições aprendidas da VM.

---

## Fase 1 — Auditoria, Dependências e Modelos de IA

* [ ] **T01 — Auditoria de Hardware e Disco:** Verificar GPU (`nvidia-smi`), RAM disponível (`free -h`), núcleos de CPU (`nproc`) e garantir $\ge 25\text{ GB}$ livres no disco local da VM (`df -h`), registrando o perfil de hardware na Seção 1 de `memory/KNOWN_ISSUES.md` e abortando a execução completa caso o espaço em disco seja insuficiente.

* [ ] **T02 — Verificação Prévia de Bibliotecas e Ferramentas:** Inspecionar o ambiente atual (sistema operacional, PATH e ambientes virtuais Python existentes) para detectar quais ferramentas (`ffmpeg`, `ffprobe`) e bibliotecas Python (`audio-separator`, `demucs`, `deepfilternet`, `torch`, `onnxruntime`) **já estão instaladas e funcionais**, registrando no `memory/EXECUTION_LOG.md` apenas o que está ausente ou desatualizado.

* [ ] **T03 — Instalação Condicional de Dependências:** Criar ou ativar `.venv` (aproveitando pacotes do sistema se aplicável) e baixar/instalar **exclusivamente** as bibliotecas e codecs marcados como ausentes na `T02`, alinhados ao perfil de hardware detectado (suporte GPU CUDA ou CPU) e registrando eventuais ajustes de versão em `memory/KNOWN_ISSUES.md`.

* [ ] **T04 — Verificação e Download dos Modelos:** Checar se os pesos do modelo **BS-Roformer** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`) ou `htdemucs` (fallback otimizado para VM sem GPU) já existem no cache local (`~/.cache`); caso contrário, realizar o download, validar a integridade do arquivo e registrar o caminho exato do cache em `memory/EXECUTION_LOG.md`.

* [ ] **T05 — Identificação do Vídeo de Referência:** Localizar o arquivo de vídeo estéreo original na raiz (`filme_original_stereo.*`), confirmar que permanece em modo somente leitura (*read-only*, sem sobrescrever, renomear ou mover) e registrar em `memory/EXECUTION_LOG.md` sua duração exata, codec de vídeo, resolução, *framerate*, taxa de amostragem e canais de áudio atuais.

---

## Fase 2 — Desenvolvimento em `src/`

* [ ] **T06 — Criar `src/env_check.py`:** Implementar script de diagnóstico automático que valida hardware (`nvidia-smi`, `free -h`, `df -h`, $\ge 25\text{ GB}$) e dependências instaladas, retornando o perfil de execução recomendado (`gpu_bs_roformer`, `cpu_bs_roformer_chunked` ou `cpu_demucs`) e consultando `memory/KNOWN_ISSUES.md` para aplicar chunking/segmentação e limite de *threads* em CPU.

* [ ] **T07 — Criar `src/upmix_pipeline.py` (Extração + IA 4-Stems + Idempotência):** Implementar `src/upmix_pipeline.py` usando `upmix_pipeline_ref.py` na raiz do projeto como **referência técnica obrigatória** de arquitetura e funções (não alterar nem sobrescrever `upmix_pipeline_ref.py`). Garantir os seguintes requisitos:
  * **Segurança & Constituição:** Bloquear `--output == --input`, manter o vídeo original em modo somente leitura, validar `ffmpeg`/`ffprobe` e respeitar o gate mínimo de `25 GB` livres em disco local via `src/env_check.py` (salvo `--allow-low-disk` ou `--smoke-test true`).
  * **Extração e Modo Piloto:** Implementar `extract_smoke_clip()` (recorte piloto de 120s `-ss 00:10:00 -t 120` alinhado a keyframe sem recodificar) e `extract_audio_wav()` em WAV PCM 24-bit, estéreo, $48000\text{ Hz}$ (`./work_tmp/extracted_48k.wav`, nunca em pastas compartilhadas de rede/host).
  * **Separação de Stems por IA (`separate_stems`):** Suportar **4 *stems* nativos no `demucs` (`htdemucs`)** — `vocals`, `drums`, `bass`, `other` — retornando um `dict[str, Path]`, e manter fallback de **2 *stems* no `bs-roformer`** (`vocals`, `instrumental`).
  * **Anti-OOM e Retomada (Idempotência):** Em CPU, dividir áudios longos em blocos (`--chunk-sec`, padrão `120s`), reaproveitar chunks já finalizados em `./work_tmp/stems_tmp/` em caso de interrupção, exibir ETA no log e remover intermediários apenas após a concatenação bem-sucedida.
  * **Limpeza Vocal Exclusiva (`enhance_vocals`):** Processar somente `vocals.wav` via `DeepFilterNet` (em chunks se longo), com fallback automático para DSP do FFmpeg (`highpass=f=80`, `afftdn=nf=-25:tn=1`, `acompressor`).

* [ ] **T08 — Criar `src/upmix_pipeline.py` (Matriz Espacial FFmpeg 5.1 / 7.1 + Remux):** Baseado em `build_surround_filter_complex(channels, four_stems=...)` e `mux_surround_video()` de `upmix_pipeline_ref.py`, implementar o `filter_complex` de 4 *stems* (com fallback 2 *stems* para `bs-roformer`): **FC** com `vocals_clean` em mono + `highpass=85` + EQ `3 kHz` + compressor; **LFE** com `bass` (`< 100 Hz`, `poles=2`) + fração `0.35` do bumbo de `drums` (`< 80 Hz`, `poles=2`); **FL/FR** com `drums` + `other` + `0.12` de voz; e **SL/SR / BL/BR** alimentados apenas por `other` via extração **Mid/Side (`L−R`)**, passa-faixa de profundidade, `allpass` e atrasos assimétricos (`14|21 ms` no 5.1; `10|14 ms` e `22|28 ms` no 7.1). Aplicar `loudnorm=I=-23:TP=-2.0:LRA=11`, codificar em codecs abertos **`eac3` ou `ac3`** a $48000\text{ Hz}$ (ou `flac` em 7.1, sem forjar metadados proprietários fechados) e remuxar preservando vídeo via stream copy (`-c:v copy`), legendas (`-c:s copy`), capítulos e metadados.

* [ ] **T09 — Criar `src/validator.py`:** Implementar auditoria automatizada via `ffprobe` e `volumedetect` validando: stream de vídeo idêntico ao original em codec, resolução e duração (tolerância de sincronia $\pm 0.5\text{s}$), contagem de canais (`6` para `5.1` ou `8` para `7.1`), layout, taxa de $48000\text{ Hz}$, codec aberto (`eac3`/`ac3` ou permitido), ausência de canais mudos (`mean_volume` válido em todos os canais ativos) e ausência de *clipping* (`max_volume <= 0.0 dB`).

---

## Fase 3 — Teste Piloto, Produção e Entrega

* [ ] **T10 — Executar Smoke Test (2 minutos):** Rodar `python src/upmix_pipeline.py --input <arquivo_original> --output work_tmp/smoke_test.mkv --channels 5.1 --smoke-test true`, aprovar via `src/validator.py` (Gate 1: aplicar -ss 00:00:00 -t 30 para áudio puro (ou duração total se < 30s) mantendo -ss 00:10:00 -t 120 para vídeos, sincronia $\pm 0.5\text{s}$, `channels=6`/`8`, $48000\text{ Hz}$, sem clipping) e registrar os resultados e o tempo estimado de processamento em `memory/EXECUTION_LOG.md`.

* [ ] **T11 — Produção Completa:** Executar `python src/upmix_pipeline.py --input <arquivo_original> --output filme_final_surround.mkv --channels 5.1` (ou `--channels 7.1` conforme alvo) até a conclusão, preservando o arquivo original intacto e gravando os parâmetros utilizados e o tempo total de execução em `memory/EXECUTION_LOG.md`.

* [ ] **T12 — Auditoria Final, Logs e Higienização:** Validar `filme_final_surround.mkv` com `src/validator.py` (Gate 2: stream de vídeo idêntico via `-c:v copy`, duração $\pm 0.5\text{s}$, `channels=6`/`8` a $48000\text{ Hz}$, sem canais mudos, `max_volume <= 0.0 dB`), registrar o relatório completo de auditoria do `ffprobe` em `memory/EXECUTION_LOG.md` e, somente após aprovação integral, excluir `./work_tmp` e arquivos de teste (Gate 3) preservando o arquivo original intacto.

---

## Fase 4 — Incremento `UC-02`: Laravel Pipeline, RabbitMQ, Health-Check, Observabilidade Web e Docker GPU

* [ ] **T13 — Criar `Dockerfile.gpu` (Laravel PHP + Python CUDA + FFmpeg + `aria2c`) e `docker-compose.yml` com Health-Check:** Construir imagem única com suporte NVIDIA CUDA, `ffmpeg`/`ffprobe`, `aria2` (`aria2c` para ingestão P2P/torrent), ambiente Python com modelos cacheados, PHP 8.3 (`pcntl`, `posix`, `sockets`) e Composer; configurar `docker-compose.yml` com `rabbitmq` (management + plugin `rabbitmq_delayed_message_exchange`), `laravel-web` (com diretiva `healthcheck` apontando para `GET /api/health`), `worker-ingest`, `worker-upmix-gpu` (`--gpus all`, concorrência `1`) e `worker-cleanup` condicionados a `depends_on: laravel-web: condition: service_healthy`, montando `./specs/constitution.md:/app/specs/constitution.md:ro` e volume local `/data/media` (evitando pastas compartilhadas de rede/host para temporários).

* [ ] **T14 — Inicializar Projeto Laravel e Tabelas de Estado/Telemetria:** Configurar aplicação Laravel com driver de fila `vladimir-yuldashev/laravel-queue-rabbitmq` e migrations para `conversion_jobs` (`id`, `source_type`, `ingest_dir`, `input_path`, `smoke_sample_path`, `output_path`, `channels`, `model`, `status`, `current_pipe`, `progress`, `pid`, `expires_at`, `cancelled_at`) e `job_telemetry_logs` (`job_id`, `stage`, `percent`, `message`, `payload_json`, `created_at`).

* [ ] **T15 — Implementar Fila 1 (`IngestMediaJob` em `queue.ingest` — HTTP & P2P Torrent via `aria2c`):** Criar job Laravel que recebe upload HTTP em streaming ou executa `aria2c` (`--enable-dht=true`, `--seed-time=0`, `--bt-stop-timeout`) via `Symfony\Component\Process\Process` em `/data/media/incoming/<job_id>/` (gravando o `pid` do `aria2c` para permitir cancelamento), aplica o **Gate de Prontidão** (existência física no volume do contêiner, ausência de arquivos `.aria2`/`.part`, seleção do maior arquivo de vídeo válido e leitura íntegra de streams via `ffprobe`) e só então despacha `RunUpmixPipelineJob` para `queue.upmix`.

* [ ] **T16 — Estender `src/env_check.py` (`--json`) e Criar `src/telemetry_client.py`:** Atualizar `src/env_check.py` para validar em modo `--json` a existência e sintaxe (`py_compile`) de todos os scripts em `src/`, binários `ffmpeg`/`ffprobe`/`aria2c`, bibliotecas Python, recursos (`free -h`, `df -h`, `nvidia-smi`, $\ge 25\text{ GB}$) e integridade somente leitura de `specs/constitution.md`; criar `src/telemetry_client.py` e integrá-lo a `src/upmix_pipeline.py` e `src/validator.py` (`--job-id`, `--callback-url`, `--internal-token`) para enviar progresso em tempo real e encerrar limpo ao receber `SIGTERM` ou flag de cancelamento.

* [ ] **T17 — Implementar Orquestração com Laravel `Illuminate\Pipeline\Pipeline` (`RunUpmixPipelineJob` em `queue.upmix`):** Encadear os *Pipes* de execução usando `app(Pipeline::class)->send($context)->through([...])`:
  1. `PrepareWorkspacePipe`: valida espaço em disco ($\ge 25\text{ GB}$) e isola `work_tmp/<job_id>` no disco local;
  2. `SmokeTestUpmixPipe`: gera e valida a amostra T10 (120s em -ss 00:10:00 para vídeos; 30s iniciais em -ss 00:00:00 para músicas) e notifica a API Laravel para liberar imediatamente o preview/download na UX Web;
  3. `FullMovieUpmixPipe`: executa `src/upmix_pipeline.py` completo gravando o `pid` do subprocesso no banco para permitir cancelamento;
  4. `ValidateGate2Pipe`: audita o arquivo final via `src/validator.py` (Gate 2) e despacha para `queue.audit`.

* [ ] **T18 — Implementar Fila 3 & Fila 4 (`AuditAndScheduleCleanupJob` e `ExpireMediaJob` — Retenção 3 Dias):** Na `queue.audit`, liberar download final na Web, limpar `work_tmp/<job_id>` (Gate 3), registrar relatório e saída do `ffprobe` em `memory/EXECUTION_LOG.md` e despachar `ExpireMediaJob` na `queue.cleanup` com atraso de `259200` segundos (72h) via RabbitMQ delayed exchange, acompanhado de comando agendado (`schedule:work` a cada 1h) para garantir remoção idempotente de `/data/media/incoming/<job_id>/`, amostras `T10` e arquivos finais vencidos.

* [ ] **T19 — Implementar Endpoints REST, Health-Check, Telemetria Interna e Cancelamento (`HealthCheckController`, `JobController` & `InternalTelemetryController`):** Criar `GET /api/health` (executando `src/env_check.py --json` e retornando `200` ou `503`), rotas de envio HTTP/Magnet, consulta de status, stream SSE de observabilidade desde o início do upmix, download da amostra `T10`, download do filme final e `POST /api/jobs/{id}/cancel` (que envia `SIGTERM`/`SIGKILL` ao `pid` registrado — seja `aria2c` ou Python/FFmpeg — aborta a `Pipeline` e limpa `/data/media/incoming/<job_id>` e `work_tmp/<job_id>`).

* [ ] **T20 — Desenvolver UX Web de Observabilidade e Controle (`resources/views/`):** Construir painel web com formulário de upload HTTP / *magnet link*, seletor `5.1`/`7.1`, indicador visual das etapas da `Pipeline`, player/botão de download imediato da amostra `T10` assim que pronta, console de logs em tempo real desde o início do `upmix`, botão de **Cancelar Processo** e contador regressivo de expiração de 3 dias.

* [ ] **T21 — Teste End-to-End das Filas, Health-Check, Amostra `T10`, Cancelamento e TTL:** Validar via Docker Compose com GPU: (a) health-check bloqueando workers quando uma lib/binário/script falta ou disco $< 25\text{ GB}$ e liberando quando íntegro; (b) fluxo completo HTTP/Magnet (`aria2c`) passando pelas 4 filas com logs em tempo real; (c) disponibilidade da amostra `T10` na Web antes do término do filme; (d) acionamento do botão Cancelar interrompendo imediatamente o processo ativo; (e) expiração automática testada com `CLEANUP_TTL_SECONDS=60` antes de fixar `259200` (3 dias).

* [ ] **T22 — Hardening de Produção e Blindagem da Constituição:** Confirmar persistência do RabbitMQ após restart de contêineres, rotação de logs, isolamento de permissões e impossibilidade absoluta de escrita/alteração em `specs/constitution.md` a partir de qualquer worker Laravel ou script Python.

## Incrementos e Novas Funcionalidades (Backlog Evolutivo `UC-02+`)
> **Instrução para Evolução:** Ao adicionar novas funcionalidades ou melhorias definidas em `specs/spec.md` (`UC-02+`), insira novas tarefas sequenciais (`T23`, `T24`...) abaixo mantendo o mesmo padrão de descrição, validação e registro em `memory/EXECUTION_LOG.md` e `memory/KNOWN_ISSUES.md`, sem alterar ou apagar as tarefas concluídas acima nem as regras de `specs/constitution.md`.