# Plan — Planejamento Técnico e Arquitetura de Execução

Este plano define como o agente Antigravity deve estruturar o código dentro de `src/` e executar o pipeline em etapas controladas dentro da VM.

---

## 1. Estrutura de Diretórios do Projeto
O agente deve manter a seguinte organização no workspace:

```text
encurtador/ (raiz do workspace)
├── filme_original_stereo.mkv      # Vídeo de referência (entrada imutável)
├── filme_final_surround.mkv       # Produto final gerado (saída)
├── specs/
│   ├── constitution.md            # Políticas e regras de produção
│   ├── spec.md                    # Especificação funcional e caso de uso
│   ├── plan.md                    # Este plano técnico
│   └── tasks.md                   # Checklist sequencial de tarefas
├── src/
│   ├── __init__.py
│   ├── env_check.py               # Auditoria de hardware (CPU/GPU/RAM/Disco)
│   ├── upmix_pipeline.py          # Orquestrador principal CLI
│   └── validator.py               # Auditoria pós-produção via ffprobe
└── work_tmp/                      # Diretório temporário local (removido ao final)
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
  - Implementar `src/upmix_pipeline.py` aceitando flags:
    - `--input` (caminho do vídeo original)
    - `--output` (caminho do vídeo surround final)
    - `--channels` (`5.1` ou `7.1`, padrão `5.1`)
    - `--model` (`bs-roformer` ou `demucs`, padrão `auto` baseado no hardware)
    - `--enhance` (`true` ou `false`, padrão `true`)
    - `--smoke-test` (`true` ou `false`, extrai 120s para validação rápida)
  - Garantir que o comando FFmpeg utilize `filter_complex` explícito com `channelmap=channel_layout=5.1` (ou `7.1`) e `-c:v copy`.

### Fase 3: Smoke Test (Validação em 2 Minutos)
- **Meta:** Validar qualidade sonora, sincronia e estabilidade da VM em escala reduzida.
- **Estratégia:**
  - Rodar o pipeline com `--smoke-test true` gerando `work_tmp/smoke_test_surround.mkv`.
  - Executar `src/validator.py` sobre o arquivo de teste para confirmar `channels=6` (ou `8`), ausência de canais mudos e tempo estimado de processamento para o filme inteiro.

### Fase 4: Produção Completa e Entrega
- **Meta:** Processar o filme integralmente, auditar o resultado e limpar resíduos.
- **Estratégia:**
  - Rodar `src/upmix_pipeline.py` sobre o arquivo de referência completo gerando `filme_final_surround.mkv`.
  - Executar `src/validator.py` no arquivo final (Gate 2 da `constitution.md`).
  - Remover `work_tmp/` somente após aprovação total do validador.