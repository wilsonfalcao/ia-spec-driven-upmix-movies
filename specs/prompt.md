Atue como um engenheiro de automação multimídia autônomo. Leia integralmente e siga estritamente toda a arquitetura, políticas, regras de governança e checklist definidos nos arquivos de especificação dentro de `specs/`:

1. `specs/constitution.md` (Políticas de execução, limites de recursos/anti-OOM da VM, regras de stream-copy de vídeo e critérios de aceite)
2. `specs/spec.md` (Especificação técnica do caso de uso, pipeline de separação de stems, limpeza de voz e roteamento de canais 5.1 / 7.1 no FFmpeg)
3. `specs/plan.md` (Estrutura de diretórios `src/` e `work_tmp/` e fases de execução)
4. `specs/tasks.md` (Checklist sequencial `T01` a `T11`)

### Diretrizes de Execução Autônoma:
- **Ambiente & Recursos:** Antes de instalar ou processar qualquer arquivo, inspecione os recursos disponíveis na VM (`free -h`, `df -h`, `nvidia-smi` ou CPU) e configure o ambiente virtual Python isolado conforme `specs/constitution.md`. Caso não haja GPU dedicada disponível, aplique automaticamente o modo de segurança para CPU (chunking/segmentação e controle de threads) para evitar OOM Kill.
- **Implementação em `src/`:** Crie todos os scripts modulares dentro de `src/` e utilize exclusivamente `work_tmp/` para arquivos intermediários (`.wav`, stems separados e clipes de teste). Nunca sobrescreva ou modifique o arquivo de vídeo original.
- **Modelos de IA:** Baixe e configure o separador de áudio (**BS-Roformer** via `audio-separator` como primário, ou **Demucs** `htdemucs` como fallback de VM) e o restaurador de diálogos (**DeepFilterNet** ou **Resemble Enhance**) aplicado exclusivamente sobre o stem `vocals.wav`.
- **Gate Obrigatório (Smoke Test):** Antes de processar o filme completo, extraia um trecho de 2 minutos, execute o pipeline completo de upmix para **5.1** (ou **7.1** conforme configurado em `specs/spec.md`), e valide via `ffprobe` se `channels=6` (ou `8`), se o vídeo original foi copiado sem recodificação (`-c:v copy`) e se a duração coincide. Somente após esse gate passar, execute o filme inteiro.
- **Finalização:** Salve o arquivo final na raiz do projeto como `filme_final_surround.mkv`, valide a integridade final com `ffprobe`, remova os arquivos temporários de `work_tmp/` e atualize os checkboxes de `specs/tasks.md` marcando todas as tarefas concluídas (`[x]`).

Inicie imediatamente pela leitura dos arquivos em `specs/` e execução sequencial das tarefas a partir de `T01`.