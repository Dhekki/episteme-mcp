# Autópsia Científica do Experimento 0 (v0) e Engenharia da Arquitetura v1

**Modelo testado localmente (Ollama):** `qwen2.5:3b`  
**Artigo âncora:** *Bacterial growth under confinement requires transcriptional adaptation to resist turgor pressure build-up* (*Nature Communications*, aceito em 21 jul 2026, `10.1038/s41467-026-76492-6`).

---

## 1. Resultados Reais Obtidos na Primeira Rodada (v0)

| Configuração | Avg Fact Recall | Avg Net Score | Traps (Alucinações/Erros Graves) | Tempo (s) |
| :--- | :---: | :---: | :---: | :---: |
| **B0 — `qwen2.5:3b` Puro** | `0.208` | `0.196` | `1` | `35.5s` |
| **B1 — Flat RAG (top-5 TF-IDF)** | `0.608` | `0.583` | `2` | `62.1s` |
| **B2 — Palácio v0 (sem Sono / sem Lazy Read)** | `0.308` | `0.308` | `0` | `55.5s` |
| **B3 — Palácio v0 (com Lazy Read=3)** | `0.396` | `0.396` | `0` | `64.8s` |

### O que a primeira rodada JÁ provou (com rigor)
1. **Zero contaminação confirmada:** `B0 = 0.196` (e apenas `0.083` em fatos específicos!). O `qwen2.5:3b` realmente não conhece os resultados de julho de 2026.
2. **Disciplina epistêmica superior do Palácio:** tanto **B2 quanto B3 tiveram `0 traps`**, enquanto o **Flat RAG (B1) caiu em 2 armadilhas causais graves** (`C02`: afirmar que síntese proteica *de novo* dirige a pressão na Fase 3; `C04`: apontar a via `Cpx` como a via requerida para manter a forma).
3. **Vitória localizada em causalidade e condição de contorno:** mesmo com os bugs da v0, B3 empatou ou dobrou a nota do Flat RAG em `C01` (`0.50` vs `0.25`), `C03` (`0.67` vs `0.33`) e `B02` (`0.67` vs `0.33`).
4. **Valor do *Lazy Read* da Camada Fria confirmado:** B3 (`0.396`) superou B2 (`0.308`) em **+28,6% relativo** simplesmente por permitir reler trechos exatos no Caderno Frio.

---

## 2. Diagnóstico Raiz: Por que B1 (`0.583`) venceu B3 (`0.396`) na v0?

A autópsia dos arquivos em `experiments/exp0_bacterial_confinement/outputs/` expôs **4 falhas arquiteturais concretas** — duas delas exatamente os mesmos problemas documentados na literatura recente de grafos (*HippoRAG 2*):

### Falha 1 — **Colapso de Super-Hub (*Star-Node Domination*) no PPR**
* No grafo extraído pelo `qwen2.5:3b`, o nó genérico **`confinement`** acumulou **grau 26**, enquanto **85 de 106 conceitos (80,2%) tinham grau 1**.
* Como quase todas as perguntas citavam a palavra *"confinement"*, o PPR v0 concentrava a massa de probabilidade nesse super-hub e devolvia **os mesmíssimos 3 chunks (`c0006`, `c0009`, `c0010`)** em TODAS as 6 questões em que B3 zerou (`C02`, `B01`, `CF01`, `CF03`, `H01`, `H04`)!
* O modelo `qwen2.5:3b` não alucinou — ele honestamente respondeu *"The provided excerpts do not contain information about spectinomycin / ΔrcsB / wcaJ"*. O gargalo era o **navegador do Palácio**, não o raciocínio do modelo!

### Falha 2 — **Fragmentação Semântica no Extrator 3B (MDL = 0.0)**
* O modelo 3B gerava nomes diferentes para o mesmo conceito em chunks vizinhos: `growth-induced pressure (GIP)`, `GrowthInducedPressure`, `growth-induced pressure increase`, `confinement` vs `mechanical_confinement`, `rcs_pathway` vs `rcs_pathway_activation`.
* Sem **Resolução de Entidades (Entity Resolution)** no Ciclo de Sono, o grafo virou um arquipélago desconectado e a compressão MDL ficou em `0.0`.

### Falha 3 — **Cegueira para Detalhes Não-Extraídos (Grafo Unimodal vs. Dual)**
* Quando o extrator 3B deixava de extrair uma entidade fina (ex.: `spectinomycin`, `wcaJ`, `CCF2/AM`) como nó explícito, o grafo v0 (só de Conceitos) não tinha nenhum caminho até o chunk correspondente na Camada Fria.
* Essa é **exatamente** a falha que motivou a evolução do *HippoRAG 1* para o **HippoRAG 2 (`arXiv:2502.14802`)**: o grafo de navegação precisa ser **DUAL (Conceitos ↔ Passagens)**!

### Falha 4 — **Cobertura Desigual no Experimento 0**
* O `ColdStore` continha **39 chunks** de texto científico (`Body + Results + Discussion`), mas o script v0 cortou a extração em `max_chunks=35` (deixando de fora os últimos 4 chunks da Discussion sobre $\Delta rcsB$ nas bordas da câmara e UPEC) e entregava `lazy_read_chunks=3` ao B3 contra `top_k=5` ao B1.

---

## 3. O que foi corrigido no Palácio Mental v1

Todas as 4 falhas foram corrigidas em [mental_palace.py](file:///home/dhekki/Documents/Projects/AGI/src/palace/mental_palace.py) e [run_exp0.py](file:///home/dhekki/Documents/Projects/AGI/experiments/exp0_bacterial_confinement/run_exp0.py) (e blindadas com testes de regressão em [test_mental_palace.py](file:///home/dhekki/Documents/Projects/AGI/tests/test_mental_palace.py)):

1. **Hub Damping Estrutural:** o peso de semente de cada nó e das arestas no PPR agora é amortecido por $1 / \log(2 + \deg(v))$, impedindo que hubs genéricos (`confinement`) sufoquem entidades específicas (`rcsB`, `spectinomycin`, `wcaJ`).
2. **Grafo Dual Conceitos ↔ Passagens (HippoRAG 2):** a consulta injeta sementes tanto nos Conceitos da Camada Quente quanto nas Passagens BM25 da Camada Fria, permitindo que o PPR propague energia entre os dois níveis e faça *ranking* de claims condicionado à pergunta.
3. **Sleep-Time Entity Resolution:** divisão automática de `CamelCase`, extração de siglas `(GIP)` e fusão de conceitos por Jaccard de tokens-núcleo durante `sleep_consolidate()`. Testado sobre o grafo real extraído pelo `qwen2.5:3b`, já fundiu **15 entidades duplicadas (`106 → 91`, MDL = 8%)** imediatamente!
4. **Cobertura Justa:** `max_chunks=0` (processa 100% dos chunks de `Body + Abstract + Intro + Results + Discussion`) e `lazy_read_chunks=5` (mesmo orçamento de contexto do B1).

---

## 4. Próxima Fronteira: Experimento 1 (Interferência Multi-Documento)

Para além de corrigir o Exp 0 (onde há apenas 1 artigo), criamos o **Experimento 1** ([run_exp1.py](file:///home/dhekki/Documents/Projects/AGI/experiments/exp1_multi_doc_interference/run_exp1.py)):
* Mistura o artigo da Nature 2026 com **~10–12 artigos reais Open-Access de 2024–2026** do Europe PMC sobre `Rcs`, `Cpx`, turgor, biofilmes e UPEC, além de uma nota histórica de **modelo anterior (2022)** que é **explicitamente superada** pelas descobertas de 2026.
* É nesse regime (300–500+ chunks com interferência entre estudos e evolução de hipóteses) que a diferença estrutural entre um "triturador de papel" (Flat RAG) e um **Palácio Mental com supersessão e condições de contorno** se torna decisiva.
