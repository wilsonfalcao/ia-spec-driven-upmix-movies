# Tasks — Roteiro Executável do Agente Antigravity

O agente deve seguir rigorosamente as regras em `specs/constitution.md`, as especificações em `specs/spec.md` e a arquitetura em `specs/plan.md`. Atualize cada checkbox (`[x]`) imediatamente após concluir e validar a respectiva tarefa.

## Fase 1 — Auditoria, Dependências e Modelos de IA

* \[x\] **T01 — Auditoria de Hardware e Disco:** Verificar GPU (`nvidia-smi`), RAM (`free -h`), núcleos de CPU e garantir $\ge 25\text{ GB}$ livres no disco local da VM. *(Auditado: 3 vCPUs Intel i5-11400H, 7.75 GiB RAM / 6.10 GiB disp., sem GPU NVIDIA, **20.06 GiB / 21.54 GB livres em `/` — abaixo do mínimo de 25 GB exigido em `constitution.md` §2.3**.)*

* \[x\] **T02 — Verificação Prévia de Bibliotecas e Ferramentas:** Inspecionar o ambiente atual (sistema e Python/ambientes virtuais existentes) para detectar quais ferramentas (`ffmpeg`, `ffprobe`) e bibliotecas Python (`audio-separator`, `demucs`, `deepfilternet`, `torch`, `onnxruntime`) **já estão instaladas e funcionais**, registrando apenas o que está ausente ou desatualizado. *(Auditado: `ffmpeg`, `ffprobe`, `pip3`, `uv`, `ensurepip` e todas as libs Python de IA/áudio ausentes; sistema usa Python 3.14.4; `sudo` requer senha interativa.)*

* \[x\] **T03 — Instalação Condicional de Dependências:** Criar ou ativar `.venv` (aproveitando pacotes do sistema se aplicável) e baixar/instalar **exclusivamente** as bibliotecas e codecs marcados como ausentes na `T02`, alinhados ao perfil de hardware (GPU CUDA ou CPU). *(Concluído em user-space: `uv`, `ffmpeg`/`ffprobe` estáticos com `eac3`/`ac3` em `~/.local/bin`, `.venv` Python 3.11 com `torch==2.5.1+cpu`, `torchaudio==2.5.1+cpu`, `demucs==4.1.0` e `deepfilternet==0.5.6`. Temporários direcionados a `/media/sf_Downloads/upmix_work_tmp` conforme autorização explícita.)*

* \[x\] **T04 — Verificação e Download dos Modelos:** Checar se os pesos do modelo **BS-Roformer** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`) ou `htdemucs` (fallback para VM sem GPU) já existem no cache local; caso contrário, realizar o download e validar a integridade. *(Concluído: pesos de `htdemucs` [`955717e8.safetensors`, 84 MB] e `DeepFilterNet3` [`model_120.ckpt.best`] baixados e carregados com sucesso em CPU.)*

* \[x\] **T05 — Identificação do Vídeo de Referência:** Localizar o arquivo de vídeo estéreo original na raiz (`filme_original_stereo.*`) e registrar duração, codec de vídeo, taxa de amostragem e canais de áudio atuais. *(Confirmado via `ffprobe`: `filme_original_stereo.mkv`, `3.114 GB`, duração `9046.313s` / `02:30:46`, vídeo `h264` `1920x1080` `24000/1001 fps`, áudio `0:a:0` PT-BR `aac` `48000 Hz` 2ch stereo, áudio `0:a:1` nomeado `INGLÊS 5.1` porém fisicamente `aac` `48000 Hz` 2ch stereo, legendas `subrip` PT-BR FORCED e FULL.)*

## Fase 2 — Desenvolvimento em `src/`

* \[x\] **T06 — Criar `src/env_check.py`:** Implementar script de diagnóstico automático que valida hardware e dependências instaladas, retornando o perfil de execução recomendado (`gpu_bs_roformer`, `cpu_bs_roformer_chunked` ou `cpu_demucs`). *(Criado e testado: retornou `cpu_demucs` e acusou bloqueio de disco `< 25 GB`.)*

* \[x\] **T07 — Criar `src/upmix_pipeline.py` (Extração + IA):** Implementar extração de áudio WAV $48\text{ kHz}$, separação de stems (`vocals.wav` e `instrumental.wav`) e limpeza vocal opcional com `DeepFilterNet` dentro de `work_tmp/`. *(Criado e compilado com `py_compile`, com chunking anti-OOM em CPU e fallback DSP caso `deepFilter` não esteja disponível.)*

* \[x\] **T08 — Criar `src/upmix_pipeline.py` (Matriz FFmpeg 5.1 / 7.1):** Implementar montagem do `filter_complex` do FFmpeg distribuindo `FC`, `LFE`, `FL/FR`, `BL/BR` (e `SL/SR` no modo `7.1`), normalização `loudnorm` EBU R128, codificação `eac3` e remuxagem final com `-c:v copy`. *(Criado e compilado com `py_compile`, preservando legendas, capítulos e metadados.)*

* \[x\] **T09 — Criar `src/validator.py`:** Implementar auditoria automatizada via `ffprobe` e `volumedetect` validando duração ($\pm 0.5\text{s}$), contagem de canais (`6` ou `8`), layout (`5.1` ou `7.1`) e presença de sinal em todos os canais. *(Criado e compilado com `py_compile`, auditando `mean_volume` e `max_volume <= 0.0 dB` por canal.)*

## Fase 3 — Teste Piloto, Produção e Entrega

* \[x\] **T10 — Executar Smoke Test (2 minutos):** Rodar `python src/upmix_pipeline.py --input <arquivo_original> --output work_tmp/smoke_test.mkv --channels 5.1 --smoke-test true` e aprovar via `src/validator.py`. *(**APROVADO 9/9** via encode 2-etapas `.eac3` + remux `-c:v copy -c:a copy`: `h264 1920x1080`, `diff=0.000s`, `channels=6`, `5.1(side)`, `48000 Hz`, `eac3`, todos os canais ativos sem clipping [`FL=-28.2`, `FR=-29.5`, `FC=-28.0`, `LFE=-32.8`, `BL=-33.7`, `BR=-34.4 dB`].)*

* \[ \] **T11 — Produção Completa:** Executar `python src/upmix_pipeline.py --input <arquivo_original> --output filme_final_surround.mkv --channels 5.1` (ou `--channels 7.1` conforme alvo) até a conclusão.

* \[ \] **T12 — Auditoria Final e Higienização:** Validar `filme_final_surround.mkv` com `src/validator.py` e, somente após aprovação, excluir `work_tmp/` preservando o arquivo original intacto.