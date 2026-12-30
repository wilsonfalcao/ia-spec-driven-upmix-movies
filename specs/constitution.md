# Constitution — Políticas de Produção, Execução e Governança (Antigravity)

Este documento estabelece os princípios inegociáveis, restrições operacionais e políticas de produção que governam o comportamento do agente autônomo Antigravity durante todo o ciclo de vida do pipeline de upmix de áudio (`2.0` → `5.1` / `7.1`).

---

## 1. Princípios Fundamentais de Produção
1. **Integridade do Ativo Original (Imutabilidade):**
   - O arquivo de vídeo de entrada (`filme_original_stereo.*`) é considerado ativo de leitura exclusiva (*read-only*). O agente **jamais** deve sobrescrever, renomear ou mover o arquivo original.
2. **Preservação Visual Zero-Loss:**
   - A faixa de vídeo deve ser obrigatoriamente transferida via *stream copy* (`-c:v copy`). É proibida a recodificação de vídeo, garantindo preservação absoluta de qualidade, HDR/SDR, resolução e *framerate* originais.
3. **Transparência Técnica (Sem Metadados Falsos):**
   - O sistema não deve tentar forjar metadados proprietários fechados (**Dolby Atmos**, **Dolby TrueHD** ou **DTS:X**). A entrega deve utilizar codecs multicanal abertos/amplamente compatíveis (**E-AC-3** `eac3` ou **AC-3** `ac3`).
4. **Automação Ponta a Ponta (Zero Intervenção Humana):**
   - Todo o fluxo — detecção de hardware, instalação de dependências, download de modelos de IA, extração, separação de *stems*, restauração vocal, mixagem surround e auditoria final — deve ocorrer de forma 100% autônoma via código em `src/`.

---

## 2. Políticas de Ambiente e Execução em Máquina Virtual (VM)
1. **Isolamento de Workspace:**
   - Todo código-fonte gerado pelo agente deve residir dentro de `src/` (ex.: `src/upmix_pipeline.py`, `src/validator.py`).
   - Todos os arquivos temporários pesados (`.wav` PCM, *stems* intermediários e recortes de teste) devem ser gravados exclusivamente em diretório temporário no disco local da VM (`./work_tmp`), nunca em pastas compartilhadas de rede/host.
2. **Proteção contra Estouro de Memória (Anti-OOM):**
   - Antes de executar inferência de IA, o agente deve auditar recursos (`free -h`, `df -h`, `nvidia-smi`).
   - **Com GPU NVIDIA (CUDA):** Utilizar aceleração por hardware.
   - **Sem GPU (Modo CPU VM):** Ativar obrigatoriamente processamento segmentado (*chunking* / `--segment`), limitar *threads* de CPU e priorizar modelos compatíveis com a RAM disponível para evitar encerramento pelo *OOM Killer*.
3. **Requisito Mínimo de Armazenamento:**
   - O agente deve abortar a execução completa se houver menos de $25\text{ GB}$ livres no volume local de trabalho, evitando corrupção de arquivos intermediários.

---

## 3. Políticas de Qualidade, Validação e Limpeza (Quality Gates)
1. **Gate 1 — Smoke Test Obrigatório:**
   - Nenhuma execução de longa-metragem completo pode ocorrer sem antes passar por um teste piloto de **120 segundos** (`-ss 00:10:00 -t 120`) validado sem erros.
2. **Gate 2 — Auditoria Técnica do Produto Final:**
   - O arquivo final (`filme_final_surround.mkv`) só é aprovado se passar nas verificações automatizadas via `ffprobe` e `ffmpeg`:
     - Stream de vídeo idêntico ao original em codec, resolução e duração (tolerância máxima de sincronia: $\pm 0.5\text{s}$);
     - Stream de áudio multicanal ativo com `channels=6` (`5.1`) ou `channels=8` (`7.1`) a $48000\text{ Hz}$;
     - Ausência de canais mudos (`mean_volume` válido em todos os canais ativos) e ausência de *clipping* (`max_volume <= 0.0 dB`).
3. **Gate 3 — Higienização Pós-Produção:**
   - A remoção de `./work_tmp` e arquivos de teste só está autorizada **após** a aprovação integral no Gate 2.