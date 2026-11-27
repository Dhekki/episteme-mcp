# Estado do Projeto e Handoff Técnico — Mental Palace / Cognitive Runtime

**Última atualização:** 2026-11-27  
**Workspace:** `/home/dhekki/Documents/Projects/AGI`

---

## 1. Tese Central do Projeto
Separar **orquestração/abstração** (LLM pequeno, 3B–8B, ex.: `qwen2.5:3b` local via Ollama ou Google Colab com 600 créditos) de **memória enciclopédica**:
- **Camada Fria (`ColdStore` — Layer $\mathcal{D}$):** Caderno de laboratório imutável (`chunk_id`, hash, seção, texto verbatim) com recuperação $O(1)$ por ponteiro (*lazy dereferencing*) + busca BM25 em CPU.
- **Camada Quente (`MentalPalace` — Layer $\mathcal{H}$):** Grafo causal enxuto com **condições de contorno explícitas**, controlador determinístico estilo *Structured Cognitive Loop* (rejeita ponteiros alucinados, detecta conflitos), **Dual-Layer Epistemic Personalized PageRank** (*HippoRAG 2* + *Hub Damping*), **esquecimento seletivo por supersessão** (`active=1.0`, `superseded=0.02`, sem apagar histórico) e **Ciclo de Sono** (*Sleep-time Compute*: *Entity Resolution* + compressão MDL + *Curiosity Frontier*).

Base teórica e matemática completa em: `docs/FOUNDATIONS_AND_MATHEMATICS.md`.  
Catálogo dos **19 artigos open-access (2024–2026)** já baixados em `papers/` + análise do clone `references/garrettkatz-nvm/`: `papers/CATALOG.md`.

---

## 2. Resultados Experimentais Já Coletados (`qwen2.5:3b` local via Ollama)

### Experimento 0 — Artigo de Julho/2026 da *Nature Communications* (`10.1038/s41467-026-76492-6`, 20 perguntas em `experiments/exp0_bacterial_confinement/benchmark.json`)

| Versão / Config | Avg Net Score (Calibrado) | Traps | Contexto Médio (chars) | Notas |
| :--- | :---: | :---: | :---: | :--- |
| **B0 — `qwen2.5:3b` Puro** | `0.225` | `0` | — | Controle sem memória |
| **B1 — Flat RAG (top-5 TF-IDF, `num_ctx=8192`, `seed=42`)** | `0.512` | `0` | `9.960` | Baseline reproduzível |
| **B2 — Palácio v3 Raw (sem Sleep, sem Lazy Read)** | `0.392` | `0` | `3.245` | Só briefing quente |
| **B3 — Palácio v0 (Full)** | `0.396` | `0` | — | — |
| **B3 — Palácio v1 (Full, Lazy=5)** | `0.504` | `0` | `15.709` | Estourava `num_ctx=4096` |
| **B3 — Palácio v2 (Full, budget `7200`)** | `0.562` | `0` | `7.106` | +4,1 pp sobre B1 |
| **B3 — Palácio v3 (Full, budget `8192`, `num_ctx=8192`, `seed=42`)** | **`0.617`** (**+10,5 pp**) | **`0`** | **`8.075` (-19%)** | **Placar 8V / 9E / 3D vs B1** |

### Experimento 1 — Corpus Multi-Documento 2026 (`12 docs / 303 chunks` + `prior_model_2022`, `num_ctx=8192`, `seed=42`)
- `Exp1_B1_flat_rag`: `avg_net_score = 0.583 | traps = 0 | avg_ctx = 9.261 chars` (poluído por `prior_model_2022` em **8/20** perguntas; `anchor@5 = 0.810`).
- `Exp1_B3_palace_v3`: `avg_net_score = 0.504 | traps = 0 | avg_ctx = 8.093 chars` (sofria *Cross-Document Hub Bleed* em `F03`/`H02` e *dangling-node penalty* em `B04`).
- **`Exp1_B3_palace_v3.1` (Document-IDF Bridge Damping + Passage Retention + `source_docs` separado + EvoSCM Sleep):**
  - **`avg_net_score = 0.617`** (**+3,4 pp vs `B1`**, **+11,3 pp vs v3**, placar **5V / 12E / 3D**), **`traps = 0`**, **`avg_ctx = 8.034 chars` (-13,2% vs `B1`)**.
  - **Degradação ao escalar de 1 → 12 papers (`60 → 303 chunks`):** **`0.000`** (`0.617 → 0.617`!).
  - **Retrieval & Isolamento Epistêmico:** `Hot anchor@8 = 0.994`, `Cold anchor@3 = 0.917` (vs `0.810` do Flat RAG), **`0/20` poluição por `prior_model_2022`** (vs `8/20` do Flat RAG), `EvoSCM Sleep` resolveu `1/1` conflito `Ag/Cu/Au` deixando `0` pendentes.
  - **Breakdown por categoria (`Exp1_B3 v3.1` vs `Exp1_B1`):**
    - `belief_revision`: **`0.458` vs `0.229` (+22,9 pp — 2× Flat RAG!)**
    - `boundary_condition`: **`0.646` vs `0.562` (+8,3 pp)**
    - `counterfactual`: **`0.708` vs `0.625` (+8,3 pp)**
    - `causal_chain`: `0.562` vs `0.646` (-8,3 pp)
    - `factual`: `0.708` vs `0.854` (-14,6 pp)

### Experimento 2 — Laboratório Virtual Caixa-Preta (World Model Formato A, Zero Leakage) + Curiosidade Ativa + EvoSCM (`B=6` de 64 intervenções, 12 cenários *hold-out* fechados, `qwen2.5:3b`, **5 seeds: `42–46`**)

| Modo (5 seeds) | Config | Field Acc (`mean ± std`) | Exact Scenario Acc (`mean ± std`) | Belief Rev (`mean ± std`) | Placar `A3` vs Config |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Real** | `A0` Passivo (`0` exps) | `0.333 ± 0.000` | `0.167 ± 0.000` | `0.00 ± 0.00` | — |
| **Real** | `A1` Flat-Log + 6 Random | `0.644 ± 0.046` | `0.383 ± 0.095` | — | `A3` vence **5/5** (`field`), **3W/1T/1L** (`exact`) |
| **Real** | `A2` Palácio + EvoSCM + 6 Random | `0.639 ± 0.094` | `0.367 ± 0.192` | `0.40 ± 0.24` | `A3` vence **5/5** (`field` e `exact`!) |
| **Real** | **`A3` Palácio + EvoSCM + Curiosidade Ativa** | **`0.822 ± 0.050`** (**+17,8 pp**) | **`0.533 ± 0.126`** (**+15,0 pp**) | **`0.60 ± 0.00`** | — |
| **Cego (`--anonymize`)** | `A0` Passivo (`0` exps) | `0.417 ± 0.000` | `0.167 ± 0.000` | `0.00 ± 0.00` | — |
| **Cego (`--anonymize`)** | `A1` Flat-Log + 6 Random | `0.644 ± 0.134` | `0.350 ± 0.160` | — | `A3` vence **5/5** (`exact`!), **4W/0T/1L** (`field`) |
| **Cego (`--anonymize`)** | `A2` Palácio + EvoSCM + 6 Random | `0.700 ± 0.150` | `0.417 ± 0.228` | `0.40 ± 0.24` | `A3` vence **5/5** (`exact`!) |
| **Cego (`--anonymize`)** | **`A3` Palácio + EvoSCM + Curiosidade Ativa** | **`0.728 ± 0.053`** (**+8,4 pp**) | **`0.667 ± 0.083`** (**+31,7 pp / ~2× A1!**) | **`0.80 ± 0.00`** | — |

- **Provas estatísticas sólidas (5 seeds):**
  1. **Zero sorte de seed:** no modo cego `--anonymize` (100% rótulos opacos), `A3` venceu `A1` (**5/5 seeds**) e `A2` (**5/5 seeds**) em `exact_acc`, quase **dobrando** o Flat-Log (`0.667` vs `0.350`, `+31,7 pp`) e reduzindo o desvio padrão em **2,7×** (`0.228 → 0.083`).
  2. **Revisão epistêmica determinística:** `A3` atingiu `belief_rev = 0.80 ± 0.00` (4/5 equívocos falsificados em **todas** as 5 seeds no escuro) vs `0.40 ± 0.24` da exploração aleatória (`A2`).
  3. **Padrão de erro sistemático identificado nas 5 seeds (para observar na escala 7B):** em `5/5` seeds do modo cego, `A3` errou os 2 controles `chamber_lock=False` (`H05`, `H12`) por super-generalização do `3B` sobre os 6 novos claims confinados, além do composicional `H10` (`M1+M3`).

---

## 3. Validação Multi-Escala e Multi-Família no Google Colab (`Qwen2.5-7B` + `OLMo-2-7B`, T4, `num_ctx=8192`, `seed=42`)

### 3.1 Exp 0 & Exp 1 — Lei de Escala em QA Estático (`3B` vs `7B` em 2 famílias)

| Modelo (Família) | Exp 0 `B0` | Exp 0 `B1` (`9.96k`, 5 chunks) | Exp 0 `B3` (`~8.0k`, 3 chunks) | Exp 1 `B1` (`9.26k`, 5 chunks) | Exp 1 `B3` (`~8.0k`, 3 chunks) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`qwen2.5:3b`** (Qwen, local) | `0.225` | `0.512` | **`0.617` (+10,5 pp)** | `0.583` | **`0.617` (+3,4 pp)** |
| **`qwen2.5:7b`** (Qwen, Colab) | `0.325` | **`0.658`** | `0.571` (-8,7 pp) | **`0.683`** | `0.608` (-7,5 pp) |
| **`olmo2:7b`** (AllenAI OLMo-2, Colab) | `0.308` | **`0.654`** | `0.558` (-9,6 pp) | **`0.662`** | `0.575` (-8,7 pp) |

- **Achado honesto e reproduzível em 2 famílias:** em QA estático, o corte rígido `lazy_read_chunks=3` + snippets ajuda muito modelos `3B` (evita *Context Overload*), mas cria um teto de recall de `-8 a -9 pp` em modelos `7B` que conseguem digerir 5 chunks brutos inteiros sem degradar.

### 3.2 Exp 2 — Aprendizado Ativo + Revisão Causal *EvoSCM* (3 modelos, 2 famílias, **30 rodadas = 15 Real + 15 Cego `--anonymize`**)

| Modelo (Família) | Modo (5 seeds) | `A0` Passivo (`exact`) | `A1` Flat-Log + Rand (`exact`) | `A2` Palácio + Rand (`exact`) | **`A3` Palácio + Curiosidade (`exact`)** | `A3` Belief Rev | `A3` vs `A1` (`exact`) | `A3` vs `A2` (`exact`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen2.5:3b`** | Real | `0.167 ± 0.000` | `0.383 ± 0.095` | `0.367 ± 0.192` | **`0.533 ± 0.126`** (+15,0 pp) | `0.60 ± 0.00` | `3W / 1T / 1L` | **`5W / 0T / 0L`** |
| **`qwen2.5:3b`** | Cego (`--anonymize`) | `0.167 ± 0.000` | `0.350 ± 0.160` | `0.417 ± 0.228` | **`0.667 ± 0.083`** (+31,7 pp) | `0.80 ± 0.00` | **`5W / 0T / 0L`** | **`5W / 0T / 0L`** |
| **`qwen2.5:7b`** | Real | `0.167 ± 0.000` | `0.400 ± 0.109` | `0.417 ± 0.144` | **`0.750 ± 0.000`** (+35,0 pp) | `0.80 ± 0.00` | **`5W / 0T / 0L`** | **`5W / 0T / 0L`** |
| **`qwen2.5:7b`** | Cego (`--anonymize`) | `0.167 ± 0.000` | `0.467 ± 0.095` | `0.417 ± 0.156` | **`0.717 ± 0.046`** (+25,0 pp) | `0.80 ± 0.00` | **`5W / 0T / 0L`** | **`5W / 0T / 0L`** |
| **`olmo2:7b`** | Real | `0.167 ± 0.000` | `0.550 ± 0.173` | `0.467 ± 0.095` | **`0.667 ± 0.000`** (+11,7 pp) | **`1.00 ± 0.00`** | **`3W / 2T / 0L`** | **`5W / 0T / 0L`** |
| **`olmo2:7b`** | Cego (`--anonymize`) | `0.333 ± 0.000` | `0.300 ± 0.112` | `0.567 ± 0.124` | **`0.667 ± 0.000`** (+36,7 pp) | **`1.00 ± 0.00`** | **`5W / 0T / 0L`** | **`4W / 0T / 1L`** |

- **Placar agregado (3 modelos, 2 famílias independentes):**
  - **Modo Cego (`--anonymize`, 15 seeds):** `A3` venceu **`15/15` (100%!)** contra `A1` (`+31,1 pp` de ganho médio, ~2× Flat-Log!) e **`14/15` (93,3%)** contra `A2`.
  - **Total geral (30 rodadas Real + Cego):** `A3` vs `A1` = **`26W / 3T / 1L`**, `A3` vs `A2` = **`29W / 0T / 1L`**.
  - **`olmo2:7b` atingiu `1.00 ± 0.00` de revisão de crenças (5/5 equívocos falsificados em todas as 10 rodadas)** com **zero degradação** entre Real e Cego (`0.667 ± 0.000` em ambos) — prova definitiva de independência de família e de pré-treino.

---

## 4. Entregas do Ciclo v6 (Perfis Adaptativos >=7B, Benchmark Living KB & Servidor MCP CPU)

### 4.1 Perfis Adaptativos de Contexto (`ContextBudgetProfile` em `src/palace/schema.py` e `mental_palace.py`)
- Diagnóstico determinístico do gap de `-8,7` a `-9,6 pp` no `7B`: o recuperador Dual-PPR + *Epistemic Passage Gating* já superava o Flat RAG no mesmo `k=5` (`0.825` vs `0.796` no Exp 0; `0.821` vs `0.792` no Exp 1, com `0/20` poluição `prior_model_2022`). A queda vinha do corte rígido `lazy_read_chunks=3` + `max_chars=8192` (`Cold-3` caía para `0.692–0.704` de recall verbatim).
- Implementados 3 perfis via `palace.retrieve_context(query, budget_profile=...)` + `--budget-profile` em `run_exp0.py` e `run_exp1.py` + persistência atômica (`os.fsync` + `os.replace`):
  - `compact_3b` (default, 100% retrocompatível): `k=3`, `8.192` chars, modo `focused`.
  - `balanced_7b`: `k=5`, `12.500` chars, modo `tiered` (top-3 verbatim prioritário + ranks 4–5 focados) + `compact_claims=True` (suprime `Mech:` redundante quando o chunk está nos Cold Excerpts).
  - `full_cloud`: `k=6`, `20.000` chars, modo `verbatim`.
- **Verificação CPU de Recall de Contexto (Exp 0 & Exp 1 salvos):**
  - **Exp 0:** `B1_FlatRAG_k5 = 0.796 (9.960 chars)` | `compact_3b = 0.796 (8.052)` | **`balanced_7b@10k = 0.896 (9.989, +10,0 pp no mesmo orçamento!)`** | **`balanced_7b = 0.896 (11.585)`** | `full_cloud = 0.896 (16.686)`.
  - **Exp 1:** `B1_FlatRAG_k5 = 0.792 (9.261, 8/20 prior_2022)` | `compact_3b = 0.796 (8.034, 0/20)` | **`balanced_7b@10k = 0.825 (9.939, 0/20)`** | **`balanced_7b = 0.871 (11.798, +7,9 pp, 0/20)`** | **`full_cloud = 0.925 (16.874, +13,3 pp, 0/20)`**.

### 4.2 Benchmark Honesto de Conhecimento Vivo (`experiments/exp_living_kb/`)
- Corpus técnico versionado *Helios Cloud Platform* (`20 docs / 50 chunks`, `v1→v2→v3`, coexistência com condições de contorno `legacy_eu_onprem` / `sandbox` / `hipaa_vault`, specs *evergreen* de `2023`, `24` perguntas balanceadas em 4 categorias).
- **Resultados `--mode cpu-eval` (Pareto acurácia vs tokens, 0 GPU):**
  - `B1_tfidf_k5`: `recall=0.967 | net=0.529 | trap=0.583 | 6.000 chars | net/1k_tok=0.353` (`superseded_rule trap=1.000`)
  - `B1_tfidf_k8`: `recall=0.983 | net=0.535 | trap=0.625 | 9.602 chars | net/1k_tok=0.223` (mais tokens piora vazamento!)
  - `B2_bm25_k5`: `recall=0.967 | net=0.529 | trap=0.583 | 6.246 chars | net/1k_tok=0.339`
  - `B3_recency_rag_k5`: `recall=0.954 | net=0.548 | trap=0.583 | 5.847 chars | net/1k_tok=0.375` (`evergreen` cai `0.958→0.875`)
  - **`P_compact_3b`**: **`recall=1.000 | net=0.906 | trap=0.125 | 6.669 chars | net/1k_tok=0.544`** (`0` chunks superados vazados em `superseded_rule`)
  - **`P_balanced_7b`**: **`recall=0.992 | net=0.898 | trap=0.125 | 7.431 chars | net/1k_tok=0.483`** (`0` chunks superados vazados)
  - **`P_full_cloud`**: **`recall=1.000 | net=0.896 | trap=0.167 | 10.796 chars | net/1k_tok=0.332`**
  - `B4_dense_rag_k5`: plugável via `--embed-model` (Ollama/OpenAI) ou `sentence-transformers` (skip gracioso offline).
- **Resultados `--mode llm-eval` (`qwen2.5:3b` + `nomic-embed-text`, Palácio Curado / Gerenciado via MCP, `outputs/living_kb_llm-eval_report.json`):**
  - Ranking completo (`avg_net_score | total_traps`): **`P_compact_3b = 0.911 (0 traps)`** > `B3_recency_rag_k5 = 0.885 (0 traps)` > `B1_tfidf_k8 = 0.849 (3 traps)` > `B2_bm25_k5 = 0.844 (4 traps)` > `B1_tfidf_k5 = 0.831 (4 traps)` > `B4_dense_rag_k5 = 0.800 (2 traps, multi_hop_migration=0.617)`.
  - Categorias-chave (`P_compact_3b` vs `B3_recency_rag_k5`): `evergreen_unchanged` **`1.000` vs `0.917`**, `multi_hop_migration` **`0.900` vs `0.833`**.
  - Lei de escala de contexto no `3B`: **`P_compact_3b = 0.911`** (`6.669 chars`) > `P_balanced_7b = 0.908` (`7.431 chars`) > `P_full_cloud = 0.892` (`10.796 chars`), com piso de ruído de decodificação de **`±1.4 pp`** observado entre execuções de mesmo orçamento (`P_balanced_7b = 0.908` vs `P_balanced_10k = 0.894`, ambos `7.431 chars`).
- **Resultados `--mode llm-eval --extract-with-llm` (`qwen2.5:3b`, Auto-Extração *Zero-Touch*, `outputs/living_kb_llm-eval_extracted_report.json`):**
  - **Antes (EvoSCM v1 — apenas polaridade oposta `+1` vs `-1`):** `76` claims ativos (`0` `superseded`, `0` conflitos) → `P_compact_3b = 0.838 (3 traps)`, `P_balanced_7b = 0.824 (4 traps)`, `P_full_cloud = 0.795 (4 traps)` — perdia para `B2_bm25_k5 (0.887)` e `B3_recency_rag_k5 (0.876)`.
  - **Causa raiz corrigida (EvoSCM Fase 2 em `src/palace/mental_palace.py::_resolve_same_polarity_supersessions` + `src/palace/llm_client.py::DOC_SUPERSESSION_ADJUDICATION_SYSTEM_PROMPT`):**
    1. **Tier 1 (CPU determinístico):** detecta substituições quantitativas de mesma polaridade na mesma unidade (ex.: `3600 s -> 300 s`, `600 rpm -> 2400 rpm`) sob `boundary_conditions` equivalentes com `year_new > year_old`.
    2. **Tier 2 (EvoSCM sobre Layer D verbatim com `llm`):** seleciona pares candidatos `(older_doc, newer_doc)` via TF-IDF cosseno de corpus + sobreposição de título (zero hardcoding de domínio), adjudica estritamente sobre trechos verbatim do `ColdStore` (`supersedes_older` vs `scoped_coexistence` vs `compatible_or_unrelated`) e aplica gating epistêmico (`weight <= 0.02`) em **todos** os chunks do documento superado (inclusive chunks não citados por nenhum claim).
  - **Depois (EvoSCM Fase 2 verificada ao vivo no `qwen2.5:3b` + `nomic-embed-text`):**
    - Detecção de documentos obsoletos: **`7/7` (`100%` recall) e `0/13` falsos positivos (`100%` precisão)** — preservando integralmente todos os docs *evergreen* (`storage_evergreen_2023`, `crypto_evergreen_2023`) e exceções de escopo (`auth_sandbox_addendum_2024`, `ratelimit_legacy_eu_addendum_2025`, etc.).
    - Grafo consolidado: **`77` claims (`43` `superseded`, `34` `active`), `45` `revision_events`, `docs_superseded=7`**.
    - Placar completo (`avg_net_score | total_traps`) — **todos os 4 perfis do Palácio venceram todos os baselines de RAG**:
      - **`P_full_cloud = 0.899 (0 traps)`** (`+10,4 pp` vs v1; `multi_hop_migration = 0.892 / 0.00`, `evergreen = 1.000 / 0.00`)
      - **`P_balanced_7b = 0.888 (0 traps)`** (`+6,4 pp` vs v1; **`superseded_rule = 1.000 / 0.00`**, `evergreen = 1.000 / 0.00`)
      - **`P_balanced_10k = 0.874 (0 traps)`** (`+6,8 pp` vs v1)
      - **`P_compact_3b = 0.865 (1 trap)`** (`+2,7 pp` vs v1)
      - Baselines no mesmo run: `B2_bm25_k5 = 0.838 (3 traps)` > `B3_recency_rag_k5 = 0.835 (4 traps)` > `B1_tfidf_k5/k8 = 0.822 (5/2 traps)` > `B4_dense_rag_k5 = 0.817 (4 traps)`.

### 4.3 Servidor MCP Leve 100% CPU (`src/palace/mcp_server.py`)
- JSON-RPC 2.0 sobre `stdio` em **Python stdlib puro** (zero Neo4j, zero Docker, zero dependência de `mcp`/`pydantic`), com reload automático por `(mtime_ns, size)` para arquitetura assimétrica (indexer local barato + consulta por LLM nuvem).
- Expõe **7 tools** (`palace_ingest_document`, `palace_propose_claim`, `palace_revise_belief`, `palace_query`, `palace_dereference_chunks`, `palace_sleep_consolidate`, `palace_curiosity_frontier`) e **3 resources** (`palace://stats`, `palace://revision-log`, `palace://curiosity-frontier`).
- Guia passo a passo (Antigravity, Claude Desktop, Cursor): [`docs/MCP_SETUP.md`](MCP_SETUP.md).

### 4.4 Exp 3 — *WorldCoder* (Formato B Executável) + SCL Promotion Gate (`experiments/exp3_worldcoder/`)
- **Gate determinístico de promoção (`should_promote_world_model` em `worldcoder.py`, config `A4_worldcoder_gated` em `run_exp3.py`):** exige `require_c0=True` e `min_train_fit=0.85` avaliados **exclusivamente** sobre o conjunto de treino (`B` observações executadas + controle inicial `C0`), com **zero vazamento** dos 12 cenários *hold-out*.
- **Verificação retroativa nas 10 seeds `qwen2.5:3b` (`5 Real + 5 Cego/--anonymize`, `Exp3_real_B6_K3_multiseed.json` e `Exp3_anon_B6_K3_multiseed.json`):**
  - **`0/10` falsas promoções** (rejeitou todos os programas sub-ajustados no treino e manteve `A3_neural`).
  - Recupera **`0.7167`** de `exact_scenario_accuracy` tanto no modo **Real** (**+36,7 pp** vs `A4_worldcoder` sem gate `0.3500`) quanto no modo **Cego** (**+21,7 pp** vs `A4_worldcoder` sem gate `0.5000`), com **`0` regressões** contra `A3_neural`.

### 4.5 Validação Frontier em Produção (`google/gemini-3.8-flash` via Vertex AI OpenAI-Compat)
Suporte nativo a Vertex AI (`--api-key gcloud` com refresh automático de token, backoff `429/503`, `reasoning_effort`, contabilização de tokens) + baselines adversários modernos **`B5_hybrid_rrf_k5`** (`BM25 + Dense RRF`) e **`B6_hybrid_rerank_k5`** (`Hybrid top-15 → LLM Cross-Reranker top-5`) implementados e validados (`42 passed`).

1. **Living KB *Zero-Touch* (`--extract-with-llm`, `outputs/living_kb_llm-eval_extracted_vertex_g38_flash_report.json`):**
   - Extração + EvoSCM Fase 2: `148` claims (`70` `superseded`, `78` `active`), **`docs_superseded=7` (`7/7` docs obsoletos detectados, `0` falsos positivos)**.
   - **Todos os perfis `>=7B` do Palácio auto-extraído venceram TODOS os baselines, incluindo `Hybrid RRF` e `Hybrid + LLM Reranker`:**
     - **`P_full_cloud = 0.952 (0 traps)`** (`superseded=1.000`, `scoped=0.917`, `evergreen=0.958`, `multi_hop=0.933`)
     - **`P_balanced_10k = 0.933 (0 traps)`** (`7.8k` chars, custo total equivalente ao `B6` contando a chamada de reranker; `superseded=1.000`, `multi_hop=0.900`)
     - **`P_balanced_7b = 0.923 (2 traps)`**
     - **`B6_hybrid_rerank_k5 = 0.910 (4 traps)`** (`fact_recall=0.952`, mas vazou traps em `superseded_rule` e `multi_hop_migration`)
     - `P_compact_3b = 0.904 (1 trap)` | `B3_recency_rag_k5 = 0.902 (1 trap)` | `B2_bm25_k5 = 0.900 (3)` | `B1_tfidf_k8 = 0.900 (5)` | **`B5_hybrid_rrf_k5 = 0.867 (5 traps)`** | `B1_tfidf_k5 = 0.848 (8)` | `B4_dense_rag_k5 = 0.844 (8)`.
2. **Exp 1 Multi-Doc Científico (12 papers reais / 303 chunks — Arquitetura Assimétrica: Palácio extraído localmente pelo `qwen2.5:3b` + QA pelo `google/gemini-3.8-flash` com `full_cloud`, `experiments/exp1_multi_doc_interference/outputs/vertex_g38_flash/`):**
   - **`Exp1_B3_palace_v3 (full_cloud) = 0.838`** (`+4,6 pp` vs **`Exp1_B1_flat_rag = 0.792`**).
   - Breakdown por categoria (`B3` vs `B1`): `belief_revision` **`0.854` vs `0.604` (+25,0 pp)**, `factual` **`0.854` vs `0.792` (+6,2 pp — inverteu a antiga perda do `3B`!)**, `boundary_condition` `0.708` vs `0.708`, `counterfactual` `0.917` vs `0.917`, `causal_chain` `0.854` vs `0.938` (`1` trap lexical em `C04`).
3. **Exp 3 *WorldCoder* Cego (`--anonymize`, seeds `42, 43, 44`, `experiments/exp3_worldcoder/outputs/vertex_g38_flash/`):**
   - **`A3_neural`: `1.000 ± 0.000`** (`field=1.000`, `exact=1.000`, `belief_rev=1.00 (5/5)`).
   - **`A4_worldcoder` (strict code): `1.000 ± 0.000`** (`train_fit=1.000`, `C0=True`, `exec_rate=1.00`, **`attempts=1.00/3`**, `3–5s` de síntese).
   - **`A4_worldcoder_gated` (SCL Promotion Gate): `promotion_rate = 100% (3/3)`** — contrastando com **`0% (0/10)` no `qwen2.5:3b`**, demonstrando transição de fase limpa sem regressões em modelos pequenos e compilação automática para código executável (\$0 / <1ms por consulta contrafactual) em modelos frontier.

### 4.6 Endurecimento Open-Source: SQLite + FTS5 e MCP v0.4.0 (`palace_remember` / `palace_recall`)
1. **Backend `sqlite3` + `FTS5` 100% Python stdlib (`src/palace/sqlite_store.py`, integrado em `ColdStore`, `MentalPalace`, `PalaceMCPService`):**
   - Escrita incremental em WAL mode + busca BM25 nativa em C via `FTS5` (com normalização de `Δ` e retrocompatibilidade automática para diretórios JSON legados).
   - **Benchmark real em 7.500 chunks (500 docs):**
     - Load: `261,4 ms` (JSON) → **`28,4 ms` (SQLite+FTS5, `9,2×` mais rápido)**
     - Escrita incremental (`+1 doc`): `100,9 ms` (JSON) → **`11,9 ms` (SQLite+FTS5, `8,5×` mais rápido)**
     - Busca FTS5 BM25: **`14,3 ms`** (mesmo top hit do BM25 puro) | `palace.query()` ponta a ponta: **`28,7 ms`**.
2. **Ergonomia MCP v0.4.0 (`src/palace/mcp_server.py`, `docs/MCP_SETUP.md`):**
   - Adicionadas **2 tools *batteries-included*** no topo da lista (`palace_remember`, `palace_recall`) mantendo as **7 primitivas** abaixo (total **9 tools**, **3 resources**, storage padrão `--storage sqlite`).
   - `palace_remember` ingere texto (com `doc_id`/título auto-gerados se omitidos), aceita `claims` inline sem manipulação manual de `chunk_id`, suporta `supersedes_doc_ids` (fazendo gating epistêmico completo inclusive de chunks não citados) e executa consolidação EvoSCM automaticamente.
   - Smoke-test `stdio` ao vivo + suite completa **`43 passed`** (`pytest -q tests/`).

### 4.7 Benchmark Externo: LongMemEval (`knowledge-update`, `xiaowu0162/longmemeval-cleaned`, `N=15`, `google/gemini-3.8-flash` + `nomic-embed-text`)
- Runner externo em `experiments/exp_longmemeval/run_longmemeval.py` + testes em `tests/test_longmemeval.py` (`45 passed`).
- Cada pergunta contém ~40 sessões reais de chat multi-turno (zero oracle hints durante a recuperação).
- **Resultados reais (`Judge Acc` | `Latest Recall@5` | `Stale Rate@5`):**
  - **`P_palace_hybrid_evoscm` (Palácio + Hybrid FTS5/Dense RRF): `0.933` (`14/15`)** | `Recall@5 = 0.933` | `Stale = 0.800`
  - **`B3_hybrid_rrf_k5`: `0.933` (`14/15`)** | `Recall@5 = 0.933` | `Stale = 0.800`
  - `B1_bm25_k5`: `0.867` (`13/15`) | `Recall@5 = 0.933` | `Stale = 0.933`
  - `B4_hybrid_rerank_k5`: `0.800` (`12/15`) | `Recall@5 = 1.000` | `Stale = 0.933` *(o reranker colocou a sessão obsoleta em destaque no top-5, causando 3 erros de valor antigo)*
  - `B2_dense_k5`: `0.733` (`11/15`) | `Recall@5 = 0.800` | `Stale = 0.800`
- **Diagnóstico honesto:** `docs_superseded = 0` nas sessões de chat multi-tópico (diferente de ADRs/specs onde `7/7` foram detectados), porque sessões casuais de chat não se "substituem" como documentos inteiros — EvoSCM permaneceu conservador (`0` falsos positivos) enquanto a nova busca **Hybrid RRF opt-in** elevou o Palácio para **`0.933` (`+6,6 pp` vs BM25, `+13,3 pp` vs Hybrid+Rerank, `+20,0 pp` vs Dense)**. Atualização em nível de *fato conversacional* (sub-sessão) fica registrada como próximo marco v0.5 para chat-memory.

---

## 5. Status Atual — `episteme-mcp` v0.5.0 Pronto para PyPI / GitHub
- **Pacote & CLI unificada:** renomeado para **`episteme-mcp`** (disponível no PyPI; entrypoint `episteme-mcp = "palace.cli:main"` com `serve`, `ingest`, `query`, `stats` + fallback retrocompatível para MCP `stdio` via `uvx episteme-mcp`).
- **SQLite Lazy + Concorrência (`src/palace/sqlite_store.py`):** `LazyChunkMapping` com LRU (`2.15 ms` load com `0` textos em RAM em `2.101` chunks), `UPSERT` incremental + `BEGIN IMMEDIATE` multi-agente (`2.47 ms` `+1 doc` write).
- **Custo & EvoSCM Fase 3:** deduplicação Hot/Cold em `format_context_for_llm`, extração em lote (`extract_document_claims_batched`, 5 chunks/chamada) e supersessão sub-sessão em nível de fato (`extract_and_supersede_facts` + `[SUPERSEDED FACT]` guardrails no `run_longmemeval.py`).
- **CI/CD PyPI:** `.github/workflows/publish.yml` com gate de `pytest` + Trusted Publishing em tags `v*`.
- **Suíte de testes CPU:** **`58 passed`** (`pytest -q tests/`).

---

## 6. Comandos Úteis de Verificação & Publicação
```bash
pytest -q tests/
uv build
uvx --from ./dist/episteme_mcp-0.5.0-py3-none-any.whl episteme-mcp --help
uv publish --token pypi-SEU_TOKEN
```
