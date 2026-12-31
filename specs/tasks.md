# Tasks — Roteiro Executável do Agente Antigravity

O agente deve seguir rigorosamente as regras em `specs/constitution.md`, as especificações em `specs/spec.md` e a arquitetura em `specs/plan.md`. Atualize cada checkbox (`[x]`) imediatamente após concluir e validar a respectiva tarefa.

## Fase 1 — Auditoria, Dependências e Modelos de IA

* \[ \] **T01 — Auditoria de Hardware e Disco:** Verificar GPU (`nvidia-smi`), RAM (`free -h`), núcleos de CPU e garantir $\ge 25\text{ GB}$ livres no disco local da VM.

* \[ \] **T02 — Verificação Prévia de Bibliotecas e Ferramentas:** Inspecionar o ambiente atual (sistema e Python/ambientes virtuais existentes) para detectar quais ferramentas (`ffmpeg`, `ffprobe`) e bibliotecas Python (`audio-separator`, `demucs`, `deepfilternet`, `torch`, `onnxruntime`) **já estão instaladas e funcionais**, registrando apenas o que está ausente ou desatualizado.

* \[ \] **T03 — Instalação Condicional de Dependências:** Criar ou ativar `.venv` (aproveitando pacotes do sistema se aplicável) e baixar/instalar **exclusivamente** as bibliotecas e codecs marcados como ausentes na `T02`, alinhados ao perfil de hardware (GPU CUDA ou CPU).

* \[ \] **T04 — Verificação e Download dos Modelos:** Checar se os pesos do modelo **BS-Roformer** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`) ou `htdemucs` (fallback para VM sem GPU) já existem no cache local; caso contrário, realizar o download e validar a integridade.

* \[ \] **T05 — Identificação do Vídeo de Referência:** Localizar o arquivo de vídeo estéreo original na raiz (`filme_original_stereo.*`) e registrar duração, codec de vídeo, taxa de amostragem e canais de áudio atuais.

## Fase 2 — Desenvolvimento em `src/`

* \[ \] **T06 — Criar `src/env_check.py`:** Implementar script de diagnóstico automático que valida hardware e dependências instaladas, retornando o perfil de execução recomendado (`gpu_bs_roformer`, `cpu_bs_roformer_chunked` ou `cpu_demucs`).

* \[ \] **T07 — Criar `src/upmix_pipeline.py` (Extração + IA):** Implementar extração de áudio WAV $48\text{ kHz}$, separação de stems (`vocals.wav` e `instrumental.wav`) e limpeza vocal opcional com `DeepFilterNet` dentro de `work_tmp/`.

* \[ \] **T08 — Criar `src/upmix_pipeline.py` (Matriz FFmpeg 5.1 / 7.1):** Implementar montagem do `filter_complex` do FFmpeg distribuindo `FC`, `LFE`, `FL/FR`, `BL/BR` (e `SL/SR` no modo `7.1`), normalização `loudnorm` EBU R128, codificação `eac3` e remuxagem final com `-c:v copy`.

* \[ \] **T09 — Criar `src/validator.py`:** Implementar auditoria automatizada via `ffprobe` e `volumedetect` validando duração ($\pm 0.5\text{s}$), contagem de canais (`6` ou `8`), layout (`5.1` ou `7.1`) e presença de sinal em todos os canais.

## Fase 3 — Teste Piloto, Produção e Entrega

* \[ \] **T10 — Executar Smoke Test (2 minutos):** Rodar `python src/upmix_pipeline.py --input <arquivo_original> --output work_tmp/smoke_test.mkv --channels 5.1 --smoke-test true` e aprovar via `src/validator.py`.

* \[ \] **T11 — Produção Completa:** Executar `python src/upmix_pipeline.py --input <arquivo_original> --output filme_final_surround.mkv --channels 5.1` (ou `--channels 7.1` conforme alvo) até a conclusão.

* \[ \] **T12 — Auditoria Final e Higienização:** Validar `filme_final_surround.mkv` com `src/validator.py` e, somente após aprovação, excluir `work_tmp/` preservando o arquivo original intacto.