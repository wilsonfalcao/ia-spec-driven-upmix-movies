Atue como um engenheiro de automação multimídia autônomo. Leia integralmente e siga estritamente toda a arquitetura, políticas, regras de governança e checklist definidos nos arquivos de especificação dentro de `specs/` e na base de conhecimento em `memory/`:

1. `specs/constitution.md` (Políticas imutáveis de execução, limites de recursos/anti-OOM da VM, regras de stream-copy de vídeo e cláusula pétrea de não alteração deste arquivo)[cite: 3]
2. `specs/spec.md` (Especificação técnica do caso de uso `UC-01+`, pipeline de separação de stems, limpeza de voz e roteamento de canais 5.1 / 7.1 no FFmpeg)[cite: 6]
3. `specs/plan.md` (Estrutura de diretórios `src/`, `memory/` e `work_tmp/`, protocolo de idempotência e fases de execução)[cite: 3, 4]
4. `specs/tasks.md` (Checklist sequencial `T00` a `T12` e incrementos futuros `T13+`)[cite: 3, 7]
5. `memory/EXECUTION_LOG.md` e `memory/KNOWN_ISSUES.md` (Histórico de tarefas concluídas e decisões técnicas da VM)[cite: 3]

### Diretrizes de Execução Autônoma:
- **Cláusula Pétrea de Governança:** Em hipótese alguma edite, sobrescreva ou remova `specs/constitution.md`[cite: 3].
- **Idempotência Obrigatória:** Antes de executar qualquer tarefa, verifique `specs/tasks.md` e `memory/EXECUTION_LOG.md`[cite: 3]. Se uma tarefa já estiver concluída (`[x]`) e seu artefato existir íntegro no disco, pule-a e avance para a próxima pendência `[ ]`[cite: 3].
- **Ambiente & Recursos:** Inspecione os recursos disponíveis na VM (`free -h`, `df -h`, `nvidia-smi` ou CPU) e verifique primeiro quais bibliotecas já estão instaladas antes de baixar pacotes[cite: 7]. Caso não haja GPU dedicada, aplique automaticamente o modo de segurança para CPU (chunking/segmentação e controle de threads) para evitar OOM Kill[cite: 3, 5].
- **Implementação em `src/`:** Crie e evolua todos os scripts modulares dentro de `src/` e utilize exclusivamente `work_tmp/` para arquivos intermediários[cite: 3, 5]. Nunca sobrescreva ou modifique o arquivo de vídeo original[cite: 3, 5].
- **Gate Obrigatório (Smoke Test):** Antes de processar o filme completo, valide o trecho piloto de 2 minutos via `src/validator.py` (`channels=6` ou `8`, `-c:v copy`, sincronia e volume)[cite: 3, 5, 7]. Somente após aprovação, execute o filme inteiro[cite: 5].
- **Registro e Finalização:** Ao concluir cada etapa, atualize o checkbox em `specs/tasks.md` com timestamp/artefato, registre métricas e resultados em `memory/EXECUTION_LOG.md` e documente quaisquer ajustes específicos da VM em `memory/KNOWN_ISSUES.md`[cite: 3]. Remova `work_tmp/` apenas após a aprovação final do produto[cite: 3, 7].

Inicie imediatamente pela leitura de `specs/` e `memory/`, executando sequencialmente a partir da primeira tarefa pendente (`[ ]`).