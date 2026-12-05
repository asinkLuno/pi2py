// pi2py sidecar: Node-side host for the pi agent runtime.
//
// Transport (JSONL framing, command dispatch, lifecycle) plus the agent
// wiring (prompt/event streaming, MCP tools) in `commands`.
//
// Protocol (mirrors pi's own RPC mode, packages/coding-agent/docs/rpc.md):
//   * stdin/stdout carry JSONL records: one JSON object per line,
//     LF-terminated, CRLF tolerated. stdout is protocol-only; diagnostics
//     go to stderr.
//   * Requests carry a string `id`; responses echo it. Responses are async —
//     correlate by id, never by order.
//   * Out-of-band `{ type: "abort", id? }` interrupts an active agent.run.
//   * Closing stdin drains in-flight commands, closes MCP clients, and exits.

import { randomUUID } from "node:crypto";

const PROTOCOL = 1;
const MIN_NODE = [22, 19, 0];

function log(...args) {
  process.stderr.write(`[sidecar] ${args.join(" ")}\n`);
}

function send(record) {
  process.stdout.write(`${JSON.stringify(record)}\n`);
}

function nodeVersion() {
  const m = /^v(\d+)\.(\d+)\.(\d+)/.exec(process.version);
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : null;
}

function versionAtLeast(v, min) {
  if (v === null) return false;
  for (let i = 0; i < 3; i++) {
    if (v[i] !== min[i]) return v[i] > min[i];
  }
  return true;
}

// Deterministic JSON encoding with sorted object keys so equivalent MCP server
// definitions (e.g. different env dict insertion orders) share one connection.
function canonicalJson(value) {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalJson(item)).join(",")}]`;
  }
  const entries = Object.keys(value)
    .sort()
    .filter((k) => value[k] !== undefined)
    .map((k) => `${JSON.stringify(k)}:${canonicalJson(value[k])}`);
  return `{${entries.join(",")}}`;
}

// --- commands -------------------------------------------------------------

// Lazy imports keep `ping` startup light; the pi packages load on first agent use.
async function loadPi() {
  const [{ Agent }, piAi, apis] = await Promise.all([
    import("@earendil-works/pi-agent-core"),
    import("@earendil-works/pi-ai"),
    import("@earendil-works/pi-ai/compat"),
  ]);
  return { Agent, piAi, apis };
}

// Provider entry `api` -> pi-ai stream implementation. Anything pi-ai ships a
// factory for works here; the entry's models inherit it.
const API_FACTORIES = {
  "openai-completions": (apis) => apis.openAICompletionsApi(),
  "anthropic-messages": (apis) => apis.anthropicMessagesApi(),
  "openai-responses": (apis) => apis.openAIResponsesApi(),
};

// --- MCP ------------------------------------------------------------------

// Connections live for the whole sidecar process: the server process holds
// state (e.g. a DB pool) that must survive runs. Keyed by canonical server
// definition, so identical definitions share one connection. On transport
// close/error, the entry is evicted so the next run transparently reconnects.
const mcpConnections = new Map();

async function loadMcp() {
  const [{ Client }, { StdioClientTransport }, { StreamableHTTPClientTransport }, { Type }] =
    await Promise.all([
      import("@modelcontextprotocol/sdk/client"),
      import("@modelcontextprotocol/sdk/client/stdio.js"),
      import("@modelcontextprotocol/sdk/client/streamableHttp.js"),
      import("typebox"),
    ]);
  return { Client, StdioClientTransport, StreamableHTTPClientTransport, Type };
}

// MCP content -> pi-ai content. text/image blocks are shape-identical, so
// they pass through; everything else (audio, resource) is stringified.
function mcpContentToPi(content) {
  return (content ?? []).map((item) =>
    item.type === "text" || item.type === "image" ? item : { type: "text", text: JSON.stringify(item) },
  );
}

// One MCP server definition -> connected client + its tools as AgentTools.
// `env` replaces the SDK's default inherited set (PATH, HOME, ...) — only
// passed when the caller provided one. Protocol-level errors from callTool
// are rethrown: the agent loop turns them into error tool results the
// model can see and react to.
async function connectMcpServer(def, onDisconnect) {
  const { Client, StdioClientTransport, StreamableHTTPClientTransport, Type } = await loadMcp();
  let transport;
  if (def.url) {
    transport = new StreamableHTTPClientTransport(new URL(def.url));
  } else if (def.command) {
    transport = new StdioClientTransport({
      command: def.command,
      args: def.args ?? [],
      ...(def.env !== undefined ? { env: def.env } : {}),
    });
  } else {
    throw new Error("mcp server needs command (stdio) or url (http)");
  }

  let closed = false;
  const evict = () => {
    if (closed) return;
    closed = true;
    onDisconnect();
  };
  transport.onclose = evict;
  transport.onerror = (err) => {
    log("mcp transport error:", err?.message ?? String(err));
  };

  const client = new Client({ name: "pi2py", version: "1" });
  client.onclose = evict;
  await client.connect(transport);
  const { tools } = await client.listTools();
  const agentTools = tools.map((tool) => ({
    // shortcut: no cross-server name prefixing; a duplicate name shadows earlier ones
    name: tool.name,
    label: tool.name,
    description: tool.description ?? "",
    parameters: Type.Unsafe(tool.inputSchema ?? { type: "object" }),
    execute: async (toolCallId, params, signal) => {
      try {
        const result = await client.callTool({ name: tool.name, arguments: params }, undefined, { signal });
        return {
          content: mcpContentToPi(result.content),
          details: result,
          ...(result.isError ? { isError: true } : {}),
        };
      } catch (err) {
        if (closed) evict();
        throw err;
      }
    },
  }));
  return { client, tools: agentTools };
}

// Get-or-connect every server in `defs`; failures or disconnects evict the
// cache entry so a later run can retry.
async function mcpTools(defs) {
  const tools = [];
  for (const def of defs ?? []) {
    const key = canonicalJson(def);
    if (!mcpConnections.has(key)) {
      const entry = connectMcpServer(def, () => {
        if (mcpConnections.get(key) === entry) {
          mcpConnections.delete(key);
        }
      }).catch((err) => {
        if (mcpConnections.get(key) === entry) {
          mcpConnections.delete(key);
        }
        throw err;
      });
      mcpConnections.set(key, entry);
    }
    const conn = await mcpConnections.get(key);
    tools.push(...conn.tools);
  }
  return tools;
}

async function closeAllMcp() {
  const entries = Array.from(mcpConnections.values());
  mcpConnections.clear();
  await Promise.allSettled(
    entries.map(async (promise) => {
      const conn = await promise;
      await conn.client.close();
    }),
  );
}

// Wire shape for forwarded agent events: message_update keeps only the delta
// (the event's partial message is the whole transcript-so-far — O(n²) bytes
// over a stream); message_end resyncs complete state.
function slimAgentEvent(event) {
  if (event.type !== "message_update") return event;
  const ame = event.assistantMessageEvent ?? {};
  return {
    type: event.type,
    assistantMessageEvent: { type: ame.type, ...(ame.delta !== undefined ? { delta: ame.delta } : {}) },
  };
}

const THINKING_LEVELS = new Set(["off", "minimal", "low", "medium", "high", "xhigh", "max"]);

let activeRun = null;

const commands = {
  ping: () => ({ pong: true, node: process.version }),

  echo: (msg) => ({ echo: msg.payload ?? null }),

  // Verify the bundled npm install actually loads the pi packages.
  selfcheck: async () => {
    const core = await import("@earendil-works/pi-agent-core");
    const ai = await import("@earendil-works/pi-ai");
    return {
      agentCoreLoaded: typeof core.Agent === "function",
      piAiLoaded: typeof ai.createModels === "function",
    };
  },

  // Transport test hooks (exercised by the Python test suite). Event records
  // echo the request id when present, so the client can route them per request.
  "emit-test-event": (msg) => {
    send({ type: "event", kind: "test", n: msg.n ?? 1, ...(msg.id !== undefined ? { id: msg.id } : {}) });
    return { emitted: true };
  },

  // Run one prompt to completion on a fresh in-process agent.
  //
  // `provider` is a models.json custom-provider entry (id, name, baseUrl,
  // api, apiKey, sessionHeader, compat, models[]); `model` picks one of its
  // model ids. `sessionHeader` names a request header that must carry the
  // session id (opencode-go needs `x-opencode-session`).
  // `mcpServers[]` (command/args/env for stdio, or url for streamable HTTP)
  // are connected and their tools exposed to the agent.
  // With `stream: true`, pi AgentEvents are forwarded as event records
  // (tagged with this request's id) before the response.
  "agent.run": async (msg) => {
    const { Agent, piAi, apis } = await loadPi();

    const entry = msg.provider ?? {};
    if (!entry.id || !entry.baseUrl || !Array.isArray(entry.models)) {
      throw new Error("provider entry needs id, baseUrl and models[]");
    }
    const api = entry.api ?? "openai-completions";
    if (!API_FACTORIES[api]) {
      throw new Error(`unsupported provider api: ${api}; supported: ${Object.keys(API_FACTORIES).join(", ")}`);
    }

    const provider = piAi.createProvider({
      id: entry.id,
      name: entry.name ?? entry.id,
      baseUrl: entry.baseUrl,
      auth: {
        // Static key from the provider entry — models.json carries it inline.
        apiKey: {
          name: `${entry.name ?? entry.id} API key`,
          resolve: async () => ({ auth: { apiKey: entry.apiKey } }),
        },
      },
      models: entry.models.map((m) => ({
        ...m,
        api,
        provider: entry.id,
        baseUrl: entry.baseUrl,
        ...(entry.compat ? { compat: entry.compat } : {}),
      })),
      api: API_FACTORIES[api](apis),
    });
    const models = piAi.createModels();
    models.setProvider(provider);
    const model = models.getModel(entry.id, msg.model);
    if (!model) {
      throw new Error(
        `model ${msg.model} not in provider ${entry.id}; available: ${entry.models.map((m) => m.id).join(", ")}`,
      );
    }

    // MCP servers connect (once per process, cached) before any model call,
    // so a dead server fails the command without touching the provider.
    const tools = await mcpTools(msg.mcpServers);

    if (msg.thinkingLevel !== undefined && !THINKING_LEVELS.has(msg.thinkingLevel)) {
      throw new Error(`invalid thinkingLevel: ${msg.thinkingLevel}`);
    }

    // Providers that route by conversation (opencode-go) need the session id
    // in a header; pi's own catalog wraps them the same way.
    const sessionId = msg.sessionId ?? randomUUID();
    const sessionHeaders = entry.sessionHeader ? { [entry.sessionHeader]: sessionId } : null;

    const agent = new Agent({
      streamFn: (m, context, options) =>
        models.streamSimple(m, context, {
          ...options,
          ...(sessionHeaders ? { headers: { ...options?.headers, ...sessionHeaders } } : {}),
        }),
      initialState: {
        model,
        ...(msg.instructions ? { systemPrompt: msg.instructions } : {}),
        ...(tools.length > 0 ? { tools } : {}),
        ...(msg.thinkingLevel ? { thinkingLevel: msg.thinkingLevel } : {}),
      },
      ...(msg.sessionId ? { sessionId: msg.sessionId } : {}),
    });
    const unsubscribe = msg.stream
      ? agent.subscribe((event) => {
          try {
            send({ type: "event", kind: "agent", id: msg.id ?? null, event: slimAgentEvent(event) });
          } catch (err) {
            log("event forward failed:", err?.message ?? String(err));
          }
        })
      : null;
    activeRun = { id: msg.id ?? null, agent };
    try {
      await agent.prompt(msg.input);
      await agent.waitForIdle();
    } finally {
      if (activeRun?.agent === agent) activeRun = null;
      unsubscribe?.();
    }

    if (agent.state.errorMessage) {
      throw new Error(agent.state.errorMessage);
    }
    const last = agent.state.messages.findLast((m) => m.role === "assistant");
    if (!last) {
      throw new Error("agent produced no assistant message");
    }
    if (last.stopReason === "error" || last.stopReason === "aborted") {
      throw new Error(`agent stopped with reason: ${last.stopReason}`);
    }
    return {
      content: piAi.contentText(last.content),
      messages: agent.state.messages,
    };
  },

  die: (msg) => {
    log("die command received");
    const code = Number.isInteger(msg.code) ? msg.code : 1;
    setTimeout(() => process.exit(code), 25);
    return { dying: true };
  },
};

async function handle(msg) {
  const fn = commands[msg.type];
  if (fn === undefined) {
    return { ok: false, error: `unknown command: ${msg.type}` };
  }
  try {
    return { ok: true, data: await fn(msg) };
  } catch (err) {
    // Command failures (bad provider config, network, model errors) must
    // surface as error responses, not kill the process.
    return { ok: false, error: err?.message ?? String(err) };
  }
}

// --- JSONL framing --------------------------------------------------------
// Split on \n only. Node's readline must NOT be used: it also splits on
// U+2028/U+2029, which are legal inside JSON strings.

let buf = "";
// Commands run one at a time: a long agent.run never interleaves with the
// next command (responses correlate by id, not order).
let chain = Promise.resolve();

function enqueueLine(line) {
  if (line.trim() === "") return;
  let msg;
  try {
    msg = JSON.parse(line);
  } catch {
    chain = chain
      .then(() => send({ type: "response", id: null, success: false, error: "parse error: line is not JSON" }))
      .catch((err) => log("response send failed:", err?.message ?? String(err)));
    return;
  }
  // Out-of-band abort interrupts the active run without waiting behind it in `chain`.
  if (msg.type === "abort") {
    if (activeRun && (msg.id === undefined || activeRun.id === msg.id)) {
      try {
        activeRun.agent.abort();
      } catch (err) {
        log("abort failed:", err?.message ?? String(err));
      }
    }
    return;
  }
  chain = chain
    .then(() => handleMessage(msg))
    .catch((err) => log("line handler failed:", err?.stack ?? String(err)));
}

async function handleMessage(msg) {
  const { ok, data, error } = await handle(msg);
  send({ type: "response", id: msg.id ?? null, success: ok, ...(ok ? { data } : { error }) });
}

process.stdin.setEncoding("utf8");

process.stdin.on("data", (chunk) => {
  buf += chunk;
  let idx;
  while ((idx = buf.indexOf("\n")) >= 0) {
    const line = buf.slice(0, idx).replace(/\r$/, "");
    buf = buf.slice(idx + 1);
    enqueueLine(line);
  }
});

process.stdin.on("end", () => {
  if (buf.trim() !== "") {
    const tail = buf.replace(/\r$/, "");
    buf = "";
    enqueueLine(tail);
  }
  log("stdin closed, draining");
  const hardExit = setTimeout(() => process.exit(0), 3000);
  hardExit.unref();
  chain
    .then(() => closeAllMcp())
    .finally(() => process.exit(0));
});

// Both process-fatal paths: stderr log, best-effort fatal record, exit.
function fatal(detail, message) {
  log(detail);
  try {
    send({ type: "fatal", message: String(message) });
  } catch {
    // stdout already gone; the stderr log above is all we can do
  }
  process.exit(1);
}

process.on("uncaughtException", (err) =>
  fatal(`uncaught exception: ${err?.stack ?? String(err)}`, err?.message ?? err),
);

process.on("unhandledRejection", (reason) =>
  fatal(`unhandled rejection: ${reason}`, reason),
);

// --- startup --------------------------------------------------------------

const version = nodeVersion();
if (!versionAtLeast(version, MIN_NODE)) {
  send({ type: "fatal", message: `Node >= ${MIN_NODE.join(".")} required, found ${process.version}` });
  process.exit(1);
}

send({ type: "ready", protocol: PROTOCOL, node: process.version });
log("sidecar ready");
