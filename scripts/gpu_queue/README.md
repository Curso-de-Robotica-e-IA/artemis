# ARTEMIS GPU Queue Service

Micro-serviço leve de fila FIFO por tarefa (lease/ticket) para coordenar várias instâncias locais do ARTEMIS compartilhando uma única GPU/Ollama.

- **Sem proxy no tráfego do Ollama:** o ARTEMIS continua enviando inferência e streaming direto para o servidor Ollama configurado em `OPENAI_BASE_URL`.
- **100% anônimo:** o serviço armazena apenas UUIDs de tickets e timestamps — nenhum prompt, usuário ou detalhe das tarefas é enviado ou exposto.
- **Auto-recuperação:** se uma máquina travar ou desconectar sem liberar o ticket, ele expira automaticamente após `GPU_QUEUE_TTL_SECONDS` (padrão: `45s`).

## Como subir na máquina central (Docker)

```bash
cd scripts/gpu_queue
docker compose up -d --build
```

Verifique se está respondendo:

```bash
curl http://localhost:11430/health
curl http://localhost:11430/status
```

## Como configurar no ARTEMIS de cada estação

Adicione no `.env` de cada máquina local (mantendo o `OPENAI_BASE_URL` do Ollama exatamente como já está):

```env
ARTEMIS_GPU_QUEUE_URL=http://<IP_DA_MAQUINA_CENTRAL>:11430
```

Variáveis opcionais no cliente ARTEMIS:

- `ARTEMIS_GPU_QUEUE_POLL_INTERVAL_S` (padrão: `2.0`): intervalo de verificação enquanto aguarda na fila.
- `ARTEMIS_GPU_QUEUE_HEARTBEAT_INTERVAL_S` (padrão: `10.0`): intervalo de renovação do ticket enquanto a tarefa executa.
- `ARTEMIS_GPU_QUEUE_REQUEST_TIMEOUT_S` (padrão: `5.0`): timeout HTTP para falar com o serviço de fila.

> Se `ARTEMIS_GPU_QUEUE_URL` estiver configurada e o serviço estiver fora do ar, o ARTEMIS bloqueia o início da tarefa com erro claro para evitar concorrência acidental na GPU.

## Endpoints

| Método | Rota | Descrição |
| :--- | :--- | :--- |
| `GET` | `/health` | Healthcheck do container |
| `GET` | `/status` | Status anônimo (`busy`, `active_count`, `waiting_count`, `queue_size`) |
| `POST` | `/tickets` | Entra na fila e retorna `{ticket_id, active, ahead, queue_size, ttl_seconds}` |
| `POST` | `/tickets/{ticket_id}/heartbeat` | Renova o TTL e retorna a posição atual (`ahead`) |
| `GET` | `/tickets/{ticket_id}` | Consulta somente-leitura de um ticket |
| `DELETE` | `/tickets/{ticket_id}` | Libera a senha imediatamente |
