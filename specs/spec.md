# Spec — Especificação Funcional, Contexto e Caso de Uso

## 1. Contexto do Projeto
Este projeto automatiza a conversão de filmes e vídeos com áudio estéreo (`2.0`) — como dublagens nacionais ou faixas originais em 2 canais — para um arquivo de vídeo com áudio **Surround Multicanal (`5.1` padrão ou `7.1` opcional)**, rodando de forma autônoma pelo agente **Antigravity** dentro de uma Máquina Virtual.

Em vez de apenas duplicar canais (o que gera som artificial ou eco nos diálogos), o sistema utiliza **separação de fontes por Inteligência Artificial** (`BS-Roformer` ou `Demucs`) para isolar vozes de trilha sonora/efeitos, aplica limpeza vocal e distribui cada elemento nos canais físicos corretos via **FFmpeg**.

---

## 2. Caso de Uso Principal (`UC-01`)
- **Identificador:** `UC-01 — Upmix Automatizado de Vídeo Estéreo para Surround`
- **Ator Principal:** Agente Autônomo Antigravity
- **Entrada de Referência:** Arquivo de vídeo localizado na raiz do projeto (`filme_original_stereo.mkv` ou `.mp4`), contendo vídeo e áudio `2.0`.
- **Saída Produzida:** `filme_final_surround.mkv` na raiz do projeto, contendo:
  - Faixa de vídeo original intacta (`-c:v copy`);
  - Nova faixa de áudio surround `5.1` (padrão) ou `7.1` (configurável) codificada em `eac3` (ou `ac3`);
  - Legendas e capítulos originais preservados.

### Fluxo Principal (Sucesso)
1. O agente inspeciona o ambiente da VM (CPU/GPU, RAM, disco e `ffmpeg`).
2. O agente prepara o ambiente Python em `.venv` e baixa os pesos do modelo de separação (**BS-Roformer** como modelo primário de alta precisão; **Demucs `htdemucs`** como alternativa otimizada para CPU).
3. O agente extrai o áudio do vídeo de referência em WAV PCM $48\text{ kHz}$ / 24-bit.
4. O modelo de IA separa o áudio estéreo em dois *stems* limpos:
   - `vocals.wav` (diálogos);
   - `instrumental.wav` (música, efeitos sonoros e ambiência).
5. O módulo de restauração vocal (`DeepFilterNet` ou cadeia DSP) limpa ruídos e compressão apenas em `vocals.wav`.
6. O FFmpeg executa o roteamento espacial (`filter_complex`) e normalização EBU R128, gerando a trilha multicanal `5.1` ou `7.1` e remuxando com o vídeo original.
7. O validador audita o arquivo final e limpa os temporários.

### Fluxos Alternativos / Exceções
- **Exceção E1 (VM sem GPU NVIDIA):** O agente alterna automaticamente para inferência em CPU com *chunking* reduzido ou seleciona `demucs` (`htdemucs`) para evitar estouro de memória.
- **Exceção E2 (Áudio original com múltiplas faixas):** O agente seleciona a primeira faixa estéreo (`0:a:0`) ou a faixa marcada no idioma alvo, mantendo opcionalmente a faixa original como secundária se configurado.

---

## 3. Especificação de Engenharia de Áudio (FFmpeg Matrix)

### 3.1. Layout Padrão: Surround 5.1 (`channel_layout=5.1`)
- **Codec de Saída:** `eac3` a `640 kbps` (ou `ac3` a `640 kbps`), $48000\text{ Hz}$.
- **Distribuição de Canais:**
  - **FC (Front Center):** `vocals_clean.wav` convertido para mono (`pan=mono|c0=0.5*c0+0.5*c1`) com leve compressão vocal — ancora 100% dos diálogos no centro.
  - **LFE (Subwoofer):** `instrumental.wav` convertido para mono com filtro passa-baixa em $120\text{ Hz}$ (`lowpass=f=120,volume=1.15`).
  - **FL / FR (Front Left / Right):** Base estéreo do `instrumental.wav` somada a $15\%$ do `vocals_clean.wav` para naturalidade do palco frontal.
  - **BL / BR (Back Left / Right):** `instrumental.wav` com filtro passa-alta em $100\text{ Hz}$, atenuação de ganho (`volume=0.70`) e atraso espacial (`adelay=15|15`) para envolver o espectador sem causar eco nos diálogos.

### 3.2. Layout Opcional: Surround 7.1 (`channel_layout=7.1`)
- **Codec de Saída:** `eac3` a `768 kbps` (ou `flac` multicanal), $48000\text{ Hz}$.
- **Distribuição de Canais:**
  - Mantém **FL, FR, FC, LFE** idênticos ao `5.1`;
  - **SL / SR (Side Left / Right):** `instrumental.wav` filtrado (`highpass=f=100`), `volume=0.75` e atraso `adelay=10|10`;
  - **BL / BR (Back Left / Right):** `instrumental.wav` filtrado (`highpass=f=100`), `volume=0.65` e atraso `adelay=20|20`.

### 3.3. Normalização de Loudness
- Aplicação de normalização **EBU R128** (`loudnorm=I=-23:TP=-2.0:LRA=11`) garantindo volume cinematográfico equilibrado sem distorção.