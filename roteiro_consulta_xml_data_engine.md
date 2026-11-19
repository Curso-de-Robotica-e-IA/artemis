# Roteiro: Como Ver no `data_engine.db` Quando o XML Vai (ou Não Vai) para o Prompt do LLM/VLM

Este guia mostra **exatamente qual tabela e coluna** gravam o prompt enviado ao LLM/VLM no `data_engine.db`, **por que sessões `flash` vs `pro` se comportam de forma diferente no banco atual**, e traz **queries SQL dinâmicas (sem IDs fixos)** e **um script Python** testados no banco real [data_engine.db](file:///C:/Users/rvtc/Documents/dev/artemis/traces/data_engine.db).

---

## 1. Por Que as Consultas Anteriores Não Atualizavam / Zeravam `prompts_com_xml`?

Ao auditar o código e as suas execuções reais no banco (`f2ba4ded` às `15:55:09` com `VISION_ONLY_MODE=false` e `a17526bd` às `16:02:14` com `VISION_ONLY_MODE=true`), duas causas exatas explicam o comportamento:

1. **IDs fixos nas Queries 2 e 3 da versão anterior:**
   As queries anteriores tinham `session_id = 'cd65f79a-...'` e `trace_id IN (...)` chumbados no `WHERE`, ignorando todas as tasks novas. **Neste roteiro todas as queries são 100% dinâmicas** (sempre puxam as sessões mais recentes automaticamente).

2. **As suas execuções pela UI Web rodaram no perfil `flash`, onde `FlashRunner` NÃO grava `payload.messages` na tabela `traces`:**
   - Mesmo com `ARTEMIS_DEFAULT_PROFILE=pro` no [.env](file:///C:/Users/rvtc/Documents/dev/artemis/.env#L18), a interface Web (`web_...`) inicia o seletor de arquitetura em **`flash`** por padrão ([home.component.ts](file:///C:/Users/rvtc/Documents/dev/artemis/apps/showcase_ui/src/app/pages/home/home.component.ts#L311), [workspace.component.ts](file:///C:/Users/rvtc/Documents/dev/artemis/apps/showcase_ui/src/app/pages/workspace/workspace.component.ts#L58), [index.html](file:///C:/Users/rvtc/Documents/dev/artemis/apps/admin_console/index.html#L246)).
   - No perfil **`flash`**, `FlashRunner._invoke_model` ([runner.py](file:///C:/Users/rvtc/Documents/dev/artemis/artemis/agents/flash/runner.py#L985)) chama `llm.bind_tools(current_tools)`, o que no `langchain-core` atual descarta o `callbacks=[DataEngineCallbackHandler(ctx)]` configurado em `_get_llm` ([llm.py](file:///C:/Users/rvtc/Documents/dev/artemis/artemis/services/llm.py#L1034)). Como `FlashRunner` não roda dentro do LangGraph ([agent.py](file:///C:/Users/rvtc/Documents/dev/artemis/third_party/mobile_use/sdk/agent.py#L633-L634)), **nenhum registro em `traces` salva o prompt (`messages`) do `FlashRunner`**.
   - As linhas `ChatOpenAI` que aparecem em sessões `flash` pertencem apenas ao **`Step Summarizer`** (que só resume Before/After screenshots e nunca recebe XML). Já as linhas `name = 'FlashRunner'` só gravam `token_usage`, `response`, `node` e `source`.
   - **Consequência prática:**
     - Para ver o **prompt literal completo (`payload.messages`)** com `--- Visible UI Elements ---` vs `(Vision-only mode enabled: ...)` na tabela `traces`, execute no **perfil `pro`** (escolhendo **Pro** na UI Web ou `--profile pro` na CLI).
     - Para auditar **sessões `flash` já executadas** (`f2ba4ded` vs `a17526bd`), você consegue comprovar o uso ou ocultação do XML pelos campos gravados em **`steps.action_taken`**, **`images.ui_tree`** e **`FlashRunner.prompt_tokens`** (**Query 4** abaixo).

---

## 2. Onde Cada Informação Fica Gravada no `data_engine.db`

| O que você quer provar | Tabela | Coluna | Como identificar |
| :--- | :--- | :--- | :--- |
| **Prompt literal enviado ao LLM/VLM** *(perfil **Pro**)* | `traces` | `payload` (JSON) | Linhas com `type = 'llm_call'`, `json_extract(payload, '$.messages') IS NOT NULL` e `json_extract(payload, '$.messages[0].content') LIKE '%Android Device Operator%'`. |
| **Se o XML foi no prompt** *(perfil **Pro**)* | `traces` | `payload` (`$.messages`) | Dentro da mensagem `human`/`user`, procurar `--- Visible UI Elements ---` (com XML) vs `(Vision-only mode enabled: operate using visual coordinates [0-1000] only.)` (sem XML). |
| **XML bruto capturado da tela** *(Pro e Flash)* | `images` | `ui_tree` (JSON) | Ligada por `steps.pre_image_name = images.image_name`. Mostra que o aparelho capturou XML mesmo quando `VISION_ONLY_MODE=true` impediu o envio ao prompt. |
| **Se o modelo usou índice XML ou coordenada visual** *(Pro e Flash)* | `steps` | `action_taken` (JSON) | Com XML: `args.target` é inteiro (ex.: `37`) e grava `target_text`, `target_bounds`, `target_resource_id`. Sem XML (`VISION_ONLY_MODE=true`): `args.target` é `[x, y]` sem `target_bounds`/`target_text`. |
| **Tamanho do prompt em tokens** *(Pro e Flash)* | `traces` | `payload` (`$.prompt_tokens`) | Nas linhas `name = 'FlashRunner'` ou `name = 'ChatOpenAI'`, compara aumento de tokens quando a lista XML entra no prompt. |

> [!IMPORTANT]
> **Por que nunca buscar apenas `'Visible UI Elements'` sem os três traços (`---`)?**
> O System Prompt (`messages[0]`) do Operator sempre contém a frase `'Visible UI Elements'` nas instruções. Por isso, as queries abaixo filtram **somente mensagens `human`/`user`** e verificam o marcador exato **`--- Visible UI Elements ---`**.

---

## 3. Como Abrir o `data_engine.db` com Segurança

Caminho padrão neste repositório ([paths.py](file:///C:/Users/rvtc/Documents/dev/artemis/artemis/config/paths.py#L120-L122)):
```text
C:\Users\rvtc\Documents\dev\artemis\traces\data_engine.db
```

- **Em cliente visual (DB Browser for SQLite, DBeaver, extensão SQLite do VS Code):**
  Abra `traces/data_engine.db` normalmente. Se o servidor Web do ARTEMIS estiver rodando com arquivos `.db-wal`/`.db-shm` abertos, prefira rodar as consultas após finalizar a task para garantir que o checkpoint WAL já tenha sido consolidado.
- **Em Python (`uv run python`):**
  - Use `file:///.../data_engine.db?mode=ro` para abrir em leitura respeitando `-wal`.
  - Se o ambiente bloquear a criação de arquivos `-shm` no modo WAL (e não houver `.db-wal` pendente), use `?immutable=1`.

---

## 4. Queries SQL Dinâmicas (Prontas para Copiar e Rodar)

### Query 1 — Panorama das Sessões Mais Recentes (Pro + Flash, Atualizado Automaticamente)
Mostra, para cada sessão recente: se gravou prompt do Operator (`Pro`), quantos prompts tiveram XML vs `Vision-only`, e quantos passos (`steps`) usaram índice numérico do XML vs coordenada pura (`Flash` e `Pro`):

```sql
WITH trace_stats AS (
    SELECT
        t.session_id,
        COUNT(CASE
            WHEN t.type = 'llm_call'
             AND json_valid(t.payload)
             AND json_extract(t.payload, '$.messages') IS NOT NULL
             AND json_extract(t.payload, '$.messages[0].content') LIKE '%Android Device Operator%'
            THEN 1
        END) AS operator_com_prompt,
        COUNT(CASE
            WHEN t.type = 'llm_call' AND t.name = 'FlashRunner'
            THEN 1
        END) AS flash_sem_prompt,
        SUM(CASE
            WHEN t.type = 'llm_call'
             AND json_valid(t.payload)
             AND json_extract(t.payload, '$.messages') IS NOT NULL
             AND EXISTS (
                 SELECT 1 FROM json_each(t.payload, '$.messages') m
                 WHERE (json_extract(m.value, '$.type') = 'human' OR json_extract(m.value, '$.role') = 'user')
                   AND json_extract(m.value, '$.content') LIKE '%--- Visible UI Elements ---%'
                   AND json_extract(m.value, '$.content') NOT LIKE '%--- Visible UI Elements ---' || char(10) || '(No UI elements detected)%'
             )
            THEN 1 ELSE 0
        END) AS prompts_com_xml,
        SUM(CASE
            WHEN t.type = 'llm_call'
             AND json_valid(t.payload)
             AND json_extract(t.payload, '$.messages') IS NOT NULL
             AND EXISTS (
                 SELECT 1 FROM json_each(t.payload, '$.messages') m
                 WHERE (json_extract(m.value, '$.type') = 'human' OR json_extract(m.value, '$.role') = 'user')
                   AND json_extract(m.value, '$.content') LIKE '%(Vision-only mode enabled:%'
             )
            THEN 1 ELSE 0
        END) AS prompts_vision_only
    FROM traces t
    GROUP BY t.session_id
),
step_stats AS (
    SELECT
        st.session_id,
        COUNT(CASE
            WHEN json_valid(st.action_taken)
             AND (
                 typeof(json_extract(st.action_taken, '$.args.target')) = 'integer'
                 OR json_extract(st.action_taken, '$.target_bounds') IS NOT NULL
             )
            THEN 1
        END) AS steps_com_indice_xml,
        COUNT(CASE
            WHEN json_valid(st.action_taken)
             AND json_extract(st.action_taken, '$.action') IN ('click', 'tap', 'long_press', 'input_text')
             AND typeof(json_extract(st.action_taken, '$.args.target')) != 'integer'
             AND json_extract(st.action_taken, '$.target_bounds') IS NULL
            THEN 1
        END) AS steps_so_coordenada
    FROM steps st
    GROUP BY st.session_id
)
SELECT
    s.session_id,
    datetime(s.start_time, 'unixepoch', 'localtime') AS inicio,
    json_extract(s.device_info, '$.profile') AS profile,
    s.status,
    s.initial_goal,
    COALESCE(ts.operator_com_prompt, 0) AS operator_com_prompt,
    COALESCE(ts.prompts_com_xml, 0) AS prompts_com_xml,
    COALESCE(ts.prompts_vision_only, 0) AS prompts_vision_only,
    COALESCE(ts.flash_sem_prompt, 0) AS flash_sem_prompt,
    COALESCE(ss.steps_com_indice_xml, 0) AS steps_com_indice_xml,
    COALESCE(ss.steps_so_coordenada, 0) AS steps_so_coordenada
FROM sessions s
LEFT JOIN trace_stats ts ON ts.session_id = s.session_id
LEFT JOIN step_stats ss ON ss.session_id = s.session_id
ORDER BY s.start_time DESC
LIMIT 20;
```

### Query 2 — Últimas Chamadas do Operator (`Pro`) com Status do XML vs `images.ui_tree`
Sem nenhum ID fixo: retorna sempre as **20 chamadas mais recentes** do Operator que gravaram prompt (`payload.messages`), mostrando se o XML foi no prompt e quantos bytes de XML foram capturados do aparelho:

```sql
SELECT
    t.session_id,
    s.initial_goal,
    st.step_number,
    t.trace_id,
    datetime(t.timestamp, 'unixepoch', 'localtime') AS hora,
    t.name AS modelo_langchain,
    CASE
        WHEN EXISTS (
            SELECT 1 FROM json_each(t.payload, '$.messages') m
            WHERE (json_extract(m.value, '$.type') = 'human' OR json_extract(m.value, '$.role') = 'user')
              AND json_extract(m.value, '$.content') LIKE '%--- Visible UI Elements ---' || char(10) || '(No UI elements detected)%'
        ) THEN 'SEM XML (Tela sem elementos detectados)'
        WHEN EXISTS (
            SELECT 1 FROM json_each(t.payload, '$.messages') m
            WHERE (json_extract(m.value, '$.type') = 'human' OR json_extract(m.value, '$.role') = 'user')
              AND json_extract(m.value, '$.content') LIKE '%--- Visible UI Elements ---%'
        ) THEN 'COM XML (Visible UI Elements)'
        WHEN EXISTS (
            SELECT 1 FROM json_each(t.payload, '$.messages') m
            WHERE (json_extract(m.value, '$.type') = 'human' OR json_extract(m.value, '$.role') = 'user')
              AND json_extract(m.value, '$.content') LIKE '%(Vision-only mode enabled:%'
        ) THEN 'SEM XML (Vision-only mode enabled)'
        ELSE 'Outro / sem bloco de observacao'
    END AS status_xml_no_prompt,
    COALESCE(length(i.ui_tree), 0) AS bytes_ui_tree_capturado
FROM traces t
LEFT JOIN sessions s ON t.session_id = s.session_id
LEFT JOIN steps st ON t.step_id = st.step_id
LEFT JOIN images i ON st.pre_image_name = i.image_name
WHERE t.session_id IS NOT NULL
  AND t.type = 'llm_call'
  AND json_valid(t.payload)
  AND json_extract(t.payload, '$.messages') IS NOT NULL
  AND json_extract(t.payload, '$.messages[0].content') LIKE '%Android Device Operator%'
ORDER BY t.timestamp DESC
LIMIT 20;
```

### Query 3 — Ver o Texto Exato da Mensagem Enviada ao LLM (Sem Base64 e Sem IDs Fixos)
Retorna automaticamente apenas os blocos de texto da **última mensagem `human`** das **5 chamadas mais recentes** do Operator (`Pro`), filtrando fora a imagem em Base64:

```sql
WITH latest_operator_calls AS (
    SELECT
        t.trace_id,
        t.session_id,
        s.initial_goal,
        st.step_number,
        t.timestamp,
        t.name,
        t.payload
    FROM traces t
    LEFT JOIN sessions s ON t.session_id = s.session_id
    LEFT JOIN steps st ON t.step_id = st.step_id
    WHERE t.session_id IS NOT NULL
      AND t.type = 'llm_call'
      AND json_valid(t.payload)
      AND json_extract(t.payload, '$.messages') IS NOT NULL
      AND json_extract(t.payload, '$.messages[0].content') LIKE '%Android Device Operator%'
    ORDER BY t.timestamp DESC
    LIMIT 5
),
last_human AS (
    SELECT
        oc.trace_id,
        oc.session_id,
        oc.initial_goal,
        oc.step_number,
        oc.timestamp,
        oc.name,
        m.key AS msg_idx,
        m.value AS msg_json
    FROM latest_operator_calls oc,
         json_each(oc.payload, '$.messages') m
    WHERE (json_extract(m.value, '$.type') = 'human' OR json_extract(m.value, '$.role') = 'user')
      AND CAST(m.key AS INTEGER) = (
          SELECT MAX(CAST(m2.key AS INTEGER))
          FROM json_each(oc.payload, '$.messages') m2
          WHERE json_extract(m2.value, '$.type') = 'human' OR json_extract(m2.value, '$.role') = 'user'
      )
)
SELECT
    lh.session_id,
    lh.initial_goal,
    lh.step_number,
    lh.trace_id,
    datetime(lh.timestamp, 'unixepoch', 'localtime') AS hora,
    b.key AS block_idx,
    CASE
        WHEN b.type = 'object' THEN json_extract(b.value, '$.text')
        ELSE b.value
    END AS texto_enviado_ao_llm
FROM last_human lh,
     json_each(
         CASE
             WHEN json_type(lh.msg_json, '$.content') = 'array' THEN json_extract(lh.msg_json, '$.content')
             ELSE json_array(json_extract(lh.msg_json, '$.content'))
         END
     ) b
WHERE (
    b.type = 'text'
    OR (b.type = 'object' AND json_extract(b.value, '$.type') = 'text')
)
ORDER BY lh.timestamp DESC, CAST(b.key AS INTEGER) ASC;
```

### Query 4 — Auditoria de Sessões `Flash` e `Pro`: Passo a Passo (`steps` + `images` + `prompt_tokens`)
Funciona **imediatamente para qualquer sessão nova (inclusive Flash)** e valida se `VISION_ONLY_MODE=true` realmente ocultou os índices XML do modelo:

```sql
SELECT
    s.session_id,
    datetime(s.start_time, 'unixepoch', 'localtime') AS inicio_sessao,
    json_extract(s.device_info, '$.profile') AS profile,
    s.initial_goal,
    st.step_number,
    json_extract(st.action_taken, '$.action') AS acao,
    COALESCE(
        json_extract(st.action_taken, '$.args.target'),
        json_extract(st.action_taken, '$.coordinates')
    ) AS target_escolhido_pelo_llm,
    json_extract(st.action_taken, '$.target_text') AS target_text_xml,
    json_extract(st.action_taken, '$.target_bounds') AS target_bounds_xml,
    COALESCE(length(i.ui_tree), 0) AS bytes_ui_tree_capturado,
    (
        SELECT json_extract(t.payload, '$.prompt_tokens')
        FROM traces t
        WHERE t.step_id = st.step_id AND t.type = 'llm_call' AND t.name = 'FlashRunner'
        LIMIT 1
    ) AS flash_prompt_tokens
FROM steps st
JOIN sessions s ON st.session_id = s.session_id
LEFT JOIN images i ON st.pre_image_name = i.image_name
ORDER BY s.start_time DESC, st.step_number ASC
LIMIT 25;
```

---

## 5. Validação Real nas Suas Duas Sessões de Hoje (Prova para o Líder)

As queries acima foram testadas diretamente no `traces/data_engine.db` atual e validam **exatamente** o funcionamento de `VISION_ONLY_MODE`:

| Sessão | Horário | `VISION_ONLY_MODE` | O que o `data_engine.db` registrou no Step 1 e Step 2 (`"Abra o RTA"`) |
| :--- | :--- | :--- | :--- |
| **`f2ba4ded-c708-4b81-a762-89b94f69a9f1`** *(flash)* | 15:55:09 | **`false`** (com XML) | • `steps.action_taken` Step 2: **`"target": 37`** (índice XML!), `"target_text": "RTA"`, `"target_bounds": [19,124,259,270]`, `"target_resource_id": "com.motorola.launcher3:id/icon"`<br>• `images.ui_tree`: `21.458` bytes (Step 1) / `27.797` bytes (Step 2)<br>• `FlashRunner.prompt_tokens`: `6.909` (Step 1) → `7.806` (Step 2) |
| **`a17526bd-2346-4564-809f-439743d0ab44`** *(flash)* | 16:02:14 | **`true`** (sem XML) | • `steps.action_taken` Step 2: **`"target": [131, 205]`** (coordenada visual pura, `target_text = NULL`, `target_bounds = NULL`)<br>• `FlashRunner.prompt_tokens`: `5.852` (Step 1: **1.057 tokens a menos**) → `6.523` (Step 2: **1.283 tokens a menos**) |
| **`cd65f79a-bbe9-486b-b92b-1047e0e60e33`** *(pro)* | 17/11 16:07 | **`true`** (sem XML) | • `images.ui_tree` Step 1: **`20.685` bytes** de XML capturado<br>• `traces.payload` (`ChatOpenAI` Operator): texto literal enviado = `(Vision-only mode enabled: operate using visual coordinates [0-1000] only.)` |

---

## 6. Script Python Completo (Audita Automaticamente Sessões Recentes Flash + Pro)

Rode no PowerShell na raiz do repositório (`C:\Users\rvtc\Documents\dev\artemis`). Ele lê o `traces/data_engine.db` atualizado, mostra o panorama das últimas sessões, exibe a evidência de `steps`/`tokens` para Flash e imprime o texto exato da mensagem `human` enviada para o LLM no perfil `Pro`:

```powershell
@'
import json
import sqlite3
from pathlib import Path

db_path = Path("traces/data_engine.db").resolve()
conn = sqlite3.connect(f"{db_path.as_uri()}?immutable=1", uri=True)
cur = conn.cursor()

print("=== 1. ULTIMAS 12 SESSOES NO BANCO ===")
sessions = cur.execute("""
    SELECT session_id, datetime(start_time, 'unixepoch', 'localtime'), status,
           json_extract(device_info, '$.profile'), initial_goal
    FROM sessions
    ORDER BY start_time DESC
    LIMIT 12
""").fetchall()

for sid, dt, status, prof, goal in sessions:
    steps = cur.execute("""
        SELECT st.step_number, st.action_taken, length(i.ui_tree),
               (SELECT json_extract(t.payload, '$.prompt_tokens')
                FROM traces t WHERE t.step_id = st.step_id AND t.type='llm_call' AND t.name='FlashRunner' LIMIT 1)
        FROM steps st LEFT JOIN images i ON st.pre_image_name = i.image_name
        WHERE st.session_id = ?
        ORDER BY st.step_number ASC
    """, (sid,)).fetchall()

    op_traces = cur.execute("""
        SELECT t.trace_id, st.step_number, t.name, t.payload
        FROM traces t LEFT JOIN steps st ON t.step_id = st.step_id
        WHERE t.session_id = ? AND t.type='llm_call' AND json_valid(t.payload)
          AND json_extract(t.payload, '$.messages[0].content') LIKE '%Android Device Operator%'
        ORDER BY t.timestamp DESC
        LIMIT 2
    """, (sid,)).fetchall()

    print(f"\n[{dt}] {sid} | profile={prof} | status={status} | goal={goal!r}")
    if op_traces:
        print(f"  -> Perfil PRO: {len(op_traces)}+ chamada(s) do Operator com payload.messages gravado:")
        for tid, snum, mname, pl_raw in op_traces:
            msgs = json.loads(pl_raw).get("messages", [])
            human_msgs = [m for m in msgs if m.get("type") == "human" or m.get("role") == "user"]
            last_h = human_msgs[-1] if human_msgs else {}
            content = last_h.get("content", "")
            texts = [
                b if isinstance(b, str) else b.get("text", "")
                for b in (content if isinstance(content, list) else [content])
                if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text")
            ]
            joined = "\n".join(texts)
            if "--- Visible UI Elements ---\n(No UI elements detected)" in joined:
                tag = "SEM XML (tela vazia)"
            elif "--- Visible UI Elements ---" in joined:
                tag = "COM XML (--- Visible UI Elements ---)"
            elif "(Vision-only mode enabled:" in joined:
                tag = "SEM XML (Vision-only mode enabled)"
            else:
                tag = "OUTRO"
            print(f"     step={snum} trace={tid} [{mname}] => {tag}")
            print("     " + joined.replace("\n", "\n     "))
    elif prof == "pro":
        print("  -> Perfil PRO (sem chamadas do Operator gravadas — sessao cancelada/falhou antes do Operator)")
    else:
        print("  -> Perfil FLASH (FlashRunner nao grava payload.messages em traces; auditando via steps + tokens):")
        for snum, act_raw, ui_len, ptok in steps:
            act = json.loads(act_raw) if act_raw else {}
            args = act.get("args") or {}
            alvo = args.get("target") or act.get("coordinates")
            modo = "INDICE XML" if isinstance(alvo, int) or act.get("target_bounds") else "COORDENADA VISUAL"
            print(
                f"     step={snum} acao={act.get('action')} ({modo}) alvo={alvo!r}"
                f" target_text={act.get('target_text')!r} ui_tree={ui_len or 0}B prompt_tokens={ptok}"
            )
'@ | uv run python -
```

---

## 7. Passo a Passo para Testar e Mostrar o Prompt Literal Com XML vs Sem XML ao Líder

Se você quiser gerar **duas sessões no perfil `pro`** onde `traces.payload` grava literalmente as mensagens enviadas ao LLM (`prompts_com_xml > 0` e `prompts_vision_only > 0`):

1. **Se usar a UI Web:** mude o seletor de arquitetura de **Flash** para **Pro** antes de rodar a task. Se você editou o `.env` (`VISION_ONLY_MODE=false` / `true`), **reinicie o servidor da UI** após cada alteração no `.env` para que o processo releia a variável.
2. **Se preferir testar direto via CLI** (lê o `.env` atualizado a cada comando sem precisar reiniciar servidor):
   - Edite `.env`: `VISION_ONLY_MODE=false` e rode:
     ```powershell
     uv run artemis run "Abra o app Configuracoes" --profile pro
     ```
   - Edite `.env`: `VISION_ONLY_MODE=true` e rode:
     ```powershell
     uv run artemis run "Abra o app Configuracoes" --profile pro
     ```
3. Rode a **Query 1**, **Query 2**, **Query 3** ou o **script da Seção 6**: você verá automaticamente a primeira sessão com `prompts_com_xml > 0` (mostrando `--- Visible UI Elements ---` no texto enviado ao LLM) e a segunda com `prompts_vision_only > 0` (mostrando `(Vision-only mode enabled: operate using visual coordinates [0-1000] only.)`).
