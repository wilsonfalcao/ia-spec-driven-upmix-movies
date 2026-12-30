# Tasks — Roteiro Executável do Agente Antigravity

O agente deve seguir rigorosamente as regras em `specs/constitution.md`, as especificações em `specs/spec.md` e a arquitetura em `specs/plan.md`. Atualize cada checkbox (`[x]`) imediatamente após concluir e validar a respectiva tarefa.

---

## Fase 1 — Ambiente e Modelos de IA
- [ ] **T01 — Auditoria de Hardware e Disco:** Verificar presença de `ffmpeg`/`ffprobe`, GPU (`nvidia-smi`), RAM (`free -h`) e garantir $\ge 25\text{ GB}$ livres no disco local da VM.
- [ ] **T02 — Setup do Ambiente Virtual:** Criar `.venv` na raiz e instalar `audio-separator`, `demucs` e `deepfilternet` adequados ao hardware detectado (GPU ou CPU).
- [ ] **T03 — Download dos Modelos:** Baixar os pesos do modelo **BS-Roformer** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`) via CLI ou `htdemucs` (fallback para VM sem GPU), confirmando o cache local sem erros.
- [ ] **T04 — Identificação do Vídeo de Referência:** Localizar o arquivo de vídeo estéreo original na raiz (`filme_original_stereo.*`) e registrar duração, codec de vídeo, taxa de amostragem e canais de áudio atuais.

## Fase 2 — Desenvolvimento em `src/`
- [ ] **T05 — Criar `src/env_check.py`:** Implementar script de diagnóstico automático que retorna o perfil de execução recomendado (`gpu_bs_roformer`, `cpu_bs_roformer_chunked` ou `cpu_demucs`).
- [ ] **T06 — Criar `src/upmix_pipeline.py` (Extração + IA):** Implementar extração de áudio WAV $48\text{ kHz}$, separação de stems (`vocals.wav` e `instrumental.wav`) e limpeza vocal opcional com `DeepFilterNet` dentro de `work_tmp/`.
- [ ] **T07 — Criar `src/upmix_pipeline.py` (Matriz FFmpeg 5.1 / 7.1):** Implementar montagem do `filter_complex` do FFmpeg distribuindo `FC`, `LFE`, `FL/FR`, `BL/BR` (e `SL/SR` no modo `7.1`), normalização `loudnorm` EBU R128, codificação `eac3` e remuxagem final com `-c:v copy`.
- [ ] **T08 — Criar `src/validator.py`:** Implementar auditoria automatizada via `ffprobe` e `volumedetect` validando duração ($\pm 0.5\text{s}$), contagem de canais (`6` ou `8`), layout (`5.1` ou `7.1`) e presença de sinal em todos os canais.

## Fase 3 — Teste Piloto, Produção e Entrega
- [ ] **T09 — Executar Smoke Test (2 minutos):** Rodar `python src/upmix_pipeline.py --input <arquivo_original> --output work_tmp/smoke_test.mkv --channels 5.1 --smoke-test true` e aprovar via `src/validator.py`.
- [ ] **T10 — Produção Completa:** Executar `python src/upmix_pipeline.py --input <arquivo_original> --output filme_final_surround.mkv --channels 5.1` (ou `--channels 7.1` conforme alvo) até a conclusão.
- [ ] **T11 — Auditoria Final e Higienização:** Validar `filme_final_surround.mkv` com `src/validator.py` e, somente após aprovação, excluir `work_tmp/` preservando o arquivo original intacto.