# Plan — Planejamento Técnico e Arquitetura de Execução

Este plano define como o agente Antigravity deve estruturar o código dentro de `src/`, registrar conhecimento em `memory/` e executar o pipeline em etapas controladas dentro da VM (`UC-01`) e no serviço Docker GPU no host (`UC-02`), suportando de forma unificada mídias de vídeo (`.mp4`, `.mkv`, `.mov`, `.avi`) e música/áudio puro (`.mp3`, `.flac`, `.wav`).

---

## 1. Estrutura de Diretórios do Projeto
O agente deve manter a seguinte organização no workspace:

```text
encurtador/ (raiz do workspace)
├── <midia_original_stereo>.<ext>          # Entrada imutável: vídeo (.mp4, .mkv, .mov, .avi) ou áudio (.mp3, .flac, .wav)
├── <midia_final_surround>.<mkv|flac|m4a>  # Saída UC-01: .mkv para vídeos (-c:v copy) ou .flac/.m4a para áudio puro
├── upmix_pipeline_ref.py                  # Referência técnica (read-only) para T07/T08
├── Dockerfile.gpu                         # Imagem unificada CUDA + Python + aria2c + PHP/Laravel (UC-02)
├── docker-compose.yml                     # Orquestração RabbitMQ, Web/API e Workers (UC-02)
├── specs/
│   ├── constitution.md                    # Políticas imutáveis (READ-ONLY pelo agente)
│   ├── spec.md                            # Especificação funcional e casos de uso (UC-01+)
│   ├── plan.md                            # Este plano técnico
│   └── tasks.md                           # Checklist vivo de tarefas e histórico
├── memory/                                # Base de conhecimento e logs de auditoria
│   ├── EXECUTION_LOG.md                   # Registro cronológico de tarefas e artefatos
│   └── KNOWN_ISSUES.md                    # Soluções de ambiente VM/Host e decisões técnicas
├── src/
│   ├── __init__.py
│   ├── env_check.py                       # Auditoria de hardware, scripts, libs e binários (--json para healthcheck)
│   ├── upmix_pipeline.py                  # Orquestrador principal CLI (vídeo e áudio puro)
│   ├── validator.py                       # Auditoria pós-produção via ffprobe
│   └── telemetry_client.py                # Callbacks HTTP e checagem de cancelamento para API Laravel (UC-02)
├── app/                                   # Aplicação Laravel (UC-02)
│   ├── Http/Controllers/Api/              # HealthCheckController, JobController, InternalTelemetryController
│   ├── Jobs/                              # IngestMediaJob, RunUpmixPipelineJob, AuditAndScheduleCleanupJob, ExpireMediaJob
│   └── Pipelines/Upmix/                   # PrepareWorkspacePipe, SmokeTestUpmixPipe, FullMovieUpmixPipe, ValidateGate2Pipe
├── resources/views/                       # UX Web de upload/magnet, amostra T10, logs e cancelamento (UC-02)
└── work_tmp/                              # Diretório temporário local (removido ao final)
```

---

## 2. Fases de Execução

### Fase 1: Diagnóstico de Hardware e Provisionamento
- **Meta:** Preparar o ambiente Python e baixar os modelos de IA antes de tocar no vídeo.
- **Estratégia:**
  - Executar `src/env_check.py` para detectar `CUDA` vs. `CPU` e verificar espaço em disco ($\ge 25\text{ GB}$).
  - Criar `.venv` e instalar `audio-separator` (com suporte GPU se `nvidia-smi` responder, ou CPU caso contrário), `demucs` e `deepfilternet`.
  - Pré-carregar os pesos do modelo **BS-Roformer** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`) ou, se a VM tiver baixa RAM/sem GPU, pré-carregar `htdemucs`.

### Fase 2: Implementação do Motor de Upmix (`src/`)
- **Meta:** Construir código modular, parametrizável e resiliente a falhas.
- **Estratégia:**
  - Implementar `src/upmix_pipeline.py` tendo `upmix_pipeline_ref.py` como referência (suporte a 4 *stems* `htdemucs` + fallback 2 *stems* `bs-roformer`, matriz espacial Mid/Side com decorrelação `allpass`/atraso assimétrico e limpeza vocal via `DeepFilterNet`/DSP):
    - `--input` (caminho do vídeo original)
    - `--output` (caminho do vídeo surround final)
    - `--channels` (`5.1` ou `7.1`, padrão `5.1`)
    - `--model` (`bs-roformer` ou `demucs`, padrão `auto` baseado no hardware)
    - `--enhance` (`true` ou `false`, padrão `true`)
    - `--smoke-test` (`true` ou `false`, extrai 120s para validação rápida)
  - Garantir flags CLI adicionais (`--codec`, `--audio-track`, `--keep-original-audio`, `--chunk-sec`, `--threads`, `--demucs-segment`, `--demucs-overlap`, `--allow-low-disk`) e manter `-c:v copy` no remux final.

### Fase 3: Smoke Test (Validação em 2 Minutos)
- **Meta:** Validar qualidade sonora, sincronia e estabilidade da VM em escala reduzida.
- **Estratégia:**
  - Rodar o pipeline com --smoke-test true gerando work_tmp/smoke_test_surround.<mkv|flac|m4a> (120s em -ss 00:10:00 para vídeos; 30s iniciais em -ss 00:00:00 para áudio puro).
  - Executar `src/validator.py` sobre o arquivo de teste para confirmar `channels=6` (ou `8`), ausência de canais mudos e tempo estimado de processamento para o filme inteiro.

### Fase 4: Produção Completa e Entrega
- **Meta:** Processar o filme integralmente, auditar o resultado e limpar resíduos.
- **Estratégia:**
  - Rodar `src/upmix_pipeline.py` sobre o arquivo de referência completo gerando `filme_final_surround.mkv`.
  - Executar `src/validator.py` no arquivo final (Gate 2 da `constitution.md`).
  - Remover `work_tmp/` somente após aprovação total do validador.

### Fase 5: Serviço Docker GPU, Laravel Pipeline, RabbitMQ e Health-Check (`UC-02`)
- **Meta:** Operar o pipeline validado como serviço contínuo no host com GPU NVIDIA (`--gpus all`), UX Web, filas encadeadas no RabbitMQ e retenção automática de 3 dias.
- **Estratégia:**
  - **Health-Check de Boot:** Estender `src/env_check.py --json` para validar sintaxe dos scripts em `src/`, binários `ffmpeg`/`ffprobe`, libs Python e `constitution.md:ro`. Expor `GET /api/health` no Laravel e condicionar todos os workers no `docker-compose.yml` a `condition: service_healthy`.
  - **Orquestração Laravel `Pipeline`:** Encadear `PrepareWorkspacePipe` → `SmokeTestUpmixPipe` (publica amostra T10 na Web com 120s para vídeo e 30s iniciais para áudio) → `FullMovieUpmixPipe` (registra PID e recebe callbacks de telemetria Python) → `ValidateGate2Pipe`.
  - **Cancelamento & Retenção 72h:** Permitir encerramento imediato via PID (`POST /api/jobs/{id}/cancel`) e agendar remoção automática após `259200s` via `x-delayed-message` no RabbitMQ + varredura horária no Laravel Scheduler.