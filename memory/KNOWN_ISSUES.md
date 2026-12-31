# Known Issues & Architectural Decisions — Base de Conhecimento da VM

Este documento armazena descobertas do ambiente, ajustes de memória/CPU na VM e decisões técnicas tomadas durante o desenvolvimento para que o agente não repita erros em ciclos futuros[cite: 3].

## 1. Perfil de Hardware Identificado na VM
- **CPU / RAM / Disco:** *(Preenchido automaticamente pelo agente na T01)*
- **GPU / CUDA:** *(Preenchido automaticamente pelo agente na T01)*
- **Modelo de IA Recomendado para esta VM:** *(Preenchido na T04/T06)*

## 2. Registro de Incidentes e Soluções Aplicadas
*(Exemplo de formato a ser seguido pelo agente)*
- **[AAAA-MM-DD] Título do Problema:** Descrição curta do erro (ex.: OOM Kill no Demucs) -> **Solução:** Ajuste aplicado (ex.: `--segment 7` e `OMP_NUM_THREADS=2`).