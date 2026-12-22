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
//   * agent.run replays `messages[]` (the caller owns the transcript) on a
//     agent resident under `sessionId` (fresh agents replay `messages[]`;
//     agent.steer / agent.continue need it, `session.clear` drops it), takes
//     `timeoutSeconds` (watchdog that aborts a hung run).
//   * agent.run accepts `skills[]` (pre-discovered skill metadata): the
//     sidecar appends pi's available_skills block to the system prompt and
//     exposes a read_skill tool serving the skill files.
//   * agent.run accepts `tools[]` (inline tools, defined by the Python side
//     as {name, description, parameters}): calling one sends
//     `{ type: "tool_call", id, scope: sessionId, name, args }` to Python and
//     resolves with the `response` record echoing that id.

import { randomUUID } from "node:crypto";
import { existsSync, readFileSync, statSync } from "node:fs";
import { join as joinPath, resolve as resolvePath } from "node:path";

const PROTOCOL = 2;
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
// `toolTimeoutSeconds` (def.toolTimeoutSeconds) is this server's limit on
// one tool call; the MCP SDK's own limit is 60 s, too short for a tool
// that transcribes audio. A timed-out call is cancelled and reaches the
// model as an error result, like any other tool failure.
function toolTimeout(def) {
  const seconds = Number(def.toolTimeoutSeconds);
  return Number.isFinite(seconds) && seconds > 0 ? { timeout: seconds * 1000 } : {};
}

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
    evict();
  };

  const client = new Client({ name: "pi2py", version: "1" });
  client.onclose = evict;
  await client.connect(transport);
  let tools;
  try {
    ({ tools } = await client.listTools());
  } catch (err) {
    // A failed handshake must not leak the child process / connection.
    await client.close().catch(() => {});
    throw err;
  }
  // toolPrefix namespaces this server's tools (`db_add`, ...); without it a
  // duplicate name across servers shadows the earlier definition — mcpTools() warns.
  const prefix = typeof def.toolPrefix === "string" && def.toolPrefix ? `${def.toolPrefix}_` : "";
  const agentTools = tools.map((tool) => ({
    name: `${prefix}${tool.name}`,
    label: tool.name,
    description: tool.description ?? "",
    parameters: Type.Unsafe(tool.inputSchema ?? { type: "object" }),
    execute: async (toolCallId, params, signal) => {
      try {
        const result = await client.callTool(
          { name: tool.name, arguments: params },
          undefined,
          { signal, ...toolTimeout(def) },
        );
        return {
          content: mcpContentToPi(result.content),
          details: result,
          ...(result.isError ? { isError: true } : {}),
        };
      } catch (err) {
        // Evict unconditionally (idempotent): the cached entry may still be
        // live even when `closed` is not yet true.
        evict();
        throw err;
      }
    },
  }));
  return { client, tools: agentTools };
}

// Inline tools run in the Python process: each call is a `tool_call` record to
// Python and the promise settles with the `response` echoing the call id.
// Ids are prefixed so they can never collide with Python's own request ids.
const toolReplies = new Map(); // callId -> { resolve, reject, onAbort }

async function pythonTools(msg) {
  if (!Array.isArray(msg.tools)) return [];
  const { Type } = await import("typebox");
  if (typeof msg.sessionId !== "string") {
    throw new Error("agent.run with tools requires sessionId (tool calls route back by it)");
  }
  return msg.tools.map((def) => ({
    name: def.name,
    label: def.name,
    description: typeof def.description === "string" ? def.description : "",
    parameters: Type.Unsafe(def.parameters ?? { type: "object" }),
    execute: (toolCallId, params, signal) =>
      new Promise((resolve, reject) => {
        const id = `py_${toolCallId}`;
        const settle = (fn) => (value) => {
          signal?.removeEventListener("abort", reply.onAbort);
          toolReplies.delete(id);
          fn(value);
        };
        const reply = {
          resolve: settle(resolve),
          reject: settle(reject),
          onAbort: () => reply.reject(new Error("tool call aborted")),
        };
        toolReplies.set(id, reply);
        signal?.addEventListener("abort", reply.onAbort, { once: true });
        send({ type: "tool_call", id, scope: msg.sessionId, name: def.name, args: params });
      }),
  }));
}

// Get-or-connect every server in `defs`; failures or disconnects evict the
// cache entry so a later run can retry.
async function mcpTools(defs) {
  const tools = [];
  const seen = new Set();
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
    // Cross-server name collisions: without a toolPrefix the later tool
    // shadows the earlier one — warn loudly instead of failing silently.
    for (const tool of conn.tools) {
      if (seen.has(tool.name)) {
        log(
          `mcp tool name collision: ${tool.name} shadows an earlier definition; give the server a toolPrefix to disambiguate`,
        );
      } else {
        seen.add(tool.name);
      }
    }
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

// --- skills ---------------------------------------------------------------

// `skills[]` entries arrive pre-discovered from Python (pi2py.skills):
// {name, description, filePath, baseDir, disableModelInvocation?}. The
// prompt block below mirrors pi's own skill prompt — the agent sees
// name/description/location and loads the matching SKILL.md on demand via
// the read_skill tool. disableModelInvocation entries are excluded here;
// Python's prompt(skill=...) injects those explicitly.
function escapeXml(s) {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}

function skillsPrompt(skills) {
  const entries = (skills ?? []).filter((s) => !s.disableModelInvocation);
  if (entries.length === 0) return null;
  const blocks = entries.map(
    (s) => `  <skill>
    <name>${escapeXml(s.name ?? "")}</name>
    <description>${escapeXml(s.description ?? "")}</description>
    <location>${escapeXml(s.filePath ?? "")}</location>
  </skill>`,
  );
  return [
    "The following skills provide specialized instructions for specific tasks.",
    "Use the read_skill tool to load a skill's file when the task matches its description.",
    "Resolve relative paths against the skill's directory (parent of SKILL.md). Use absolute paths in tool calls.",
    "",
    "<available_skills>",
    ...blocks,
    "</available_skills>",
  ].join("\n");
}

// Built-in AgentTool serving the discovered skills' files. Reads are
// allowed on a registered skill file or anywhere under a registered
// baseDir (multi-file skills); relative paths resolve against the baseDirs;
// anything else throws rather than leaking arbitrary files to the model.
async function skillReadTool(skills) {
  const { isAbsolute, join, resolve, sep } = await import("node:path");
  const { Type } = await import("typebox");
  const files = new Set(skills.map((s) => resolve(s.filePath)));
  const baseDirs = skills.map((s) => resolve(s.baseDir));
  const allowed = (p) =>
    files.has(p) || baseDirs.some((d) => p === d || p.startsWith(d + sep));
  return {
    name: "read_skill",
    description: "Read a skill's SKILL.md file. The path comes from a skill's <location>.",
    parameters: Type.Object({
      path: Type.String({ description: "Path to the skill's SKILL.md file" }),
    }),
    async execute(_toolCallId, { path }) {
      const candidates = isAbsolute(path)
        ? [resolve(path)]
        : baseDirs.map((d) => resolve(join(d, path)));
      const target = candidates.find(allowed);
      if (!target) {
        throw new Error(`read_skill: path is outside the registered skills: ${path}`);
      }
      const { readFile } = await import("node:fs/promises");
      const text = await readFile(target, "utf8");
      return { content: [{ type: "text", text }] };
    },
  };
}

// --- extensions ------------------------------------------------------------
// pi plugins (packages with a `pi.extensions` manifest, a directory with
// index.ts/index.js, or a direct entry file) register tools and lifecycle
// hooks through pi-coding-agent's ExtensionAPI. A host owns the loaded
// extensions, a bound ExtensionRunner and an in-memory session. Hosts live
// for the sidecar process keyed by cwd + resolved entries, so plugin indexes and state
// survive turns. Only explicitly requested extensions load — nothing is
// auto-discovered from the user's pi config.

let extensionLoaderPromise;

async function loadExtensionLoader() {
  extensionLoaderPromise ??= (async () => {
    // `loadExtensions` is exported by core/extensions but not from the
    // package root; resolve the pinned package's own entry and load the
    // internal module beside it.
    const indexUrl = import.meta.resolve("@earendil-works/pi-coding-agent");
    return import(new URL("./core/extensions/loader.js", indexUrl).href);
  })();
  return extensionLoaderPromise;
}

// One configured path -> entry file paths. Directories follow pi's package
// resolution: package.json pi.extensions first, then index.ts / index.js.
function resolveExtensionEntries(configPath, cwd) {
  const absolute = resolvePath(cwd, configPath);
  if (!existsSync(absolute)) {
    throw new Error(`extension path does not exist: ${configPath}`);
  }
  if (!statSync(absolute).isDirectory()) {
    return [absolute];
  }
  const manifestPath = joinPath(absolute, "package.json");
  if (existsSync(manifestPath)) {
    const text = readFileSync(manifestPath, "utf8");
    const entries = JSON.parse(text.charCodeAt(0) === 0xfeff ? text.slice(1) : text)?.pi
      ?.extensions;
    if (
      Array.isArray(entries) &&
      entries.every((entry) => typeof entry === "string") &&
      entries.length > 0
    ) {
      return entries.map((entry) => resolvePath(absolute, entry));
    }
  }
  for (const name of ["index.ts", "index.js"]) {
    const candidate = joinPath(absolute, name);
    if (existsSync(candidate)) return [candidate];
  }
  throw new Error(`extension directory has no pi.extensions manifest or index: ${configPath}`);
}

// Newly registered tools join the active set unless they opt out, mirroring
// pi's registration-time activation.
function activateNewExtensionTools(host) {
  for (const { definition } of host.runner.getAllRegisteredTools()) {
    if (host.knownTools.has(definition.name)) continue;
    host.knownTools.add(definition.name);
    if (definition.defaultActive !== false) host.activeTools.add(definition.name);
  }
}

async function createExtensionHost(entries, cwd) {
  const [{ loadExtensions }, coding] = await Promise.all([
    loadExtensionLoader(),
    import("@earendil-works/pi-coding-agent"),
  ]);
  const { ExtensionRunner, SessionManager, createExtensionRuntime, wrapRegisteredTools } = coding;
  const runtime = createExtensionRuntime();
  const result = await loadExtensions(entries, cwd, undefined, runtime);
  for (const warning of result.warnings ?? []) {
    log(`extension warning (${warning.path}): ${warning.warning}`);
  }
  if (result.errors.length > 0) {
    const detail = result.errors.map((e) => `${e.path}: ${e.error}`).join("; ");
    throw new Error(`extension load failed: ${detail}`);
  }

  const runner = new ExtensionRunner(
    result.extensions,
    runtime,
    cwd,
    SessionManager.inMemory(cwd),
    {
      registerProvider() {},
      unregisterProvider() {},
      registerVirtualModel() {},
      unregisterVirtualModel() {},
    },
  );
  runner.onError((error) =>
    log(`extension error (${error.extensionPath} ${error.event}): ${error.error}`),
  );

  const host = {
    cwd,
    runner,
    activeTools: new Set(),
    knownTools: new Set(),
  };
  // Run-varying values (model, system prompt) are scoped to one serialized
  // `toolsForRun` invocation so concurrent sessions sharing a host never
  // overwrite each other's values across `await runner.emitBeforeAgentStart`.
  let currentRun = { model: undefined, systemPrompt: "" };
  let thinkingLevel = "off";
  runner.bindCore(
    {
      sendMessage() {},
      sendUserMessage() {},
      appendEntry() {},
      appendUsage() {},
      setSessionName() {},
      getSessionName: () => undefined,
      setLabel() {},
      getActiveTools: () => [...host.activeTools],
      getAllTools: () =>
        runner.getAllRegisteredTools().map(({ definition, sourceInfo }) => ({
          name: definition.name,
          description: definition.description,
          parameters: definition.parameters,
          exposure: definition.exposure ?? "direct",
          sourceInfo,
        })),
      getSettings: () => ({}),
      setActiveTools: (names) => {
        host.activeTools = new Set(names);
      },
      refreshTools: () => activateNewExtensionTools(host),
      getCommands: () => [],
      setModel: async () => false,
      getThinkingLevel: () => thinkingLevel,
      setThinkingLevel: (level) => {
        thinkingLevel = level;
      },
    },
    {
      getModel: () => currentRun.model,
      getScopedModels: () => [],
      isIdle: () => true,
      isProjectTrusted: () => true,
      getSignal: () => undefined,
      abort() {},
      hasPendingMessages: () => false,
      shutdown() {},
      getContextUsage: () => undefined,
      compact() {},
      getSystemPrompt: () => currentRun.systemPrompt,
    },
  );
  activateNewExtensionTools(host);
  await runner.emit({ type: "session_start", reason: "startup" });
  activateNewExtensionTools(host);

  // before_agent_start prepares plugins that register tools lazily (SDK
  // callers) and may replace the system prompt for this run (pi's
  // forceSystemPrompt semantics: the handler-returned prompt becomes the
  // entire system message). Then the active extension tools are wrapped
  // with the runner's context (cwd, session, UI) for pi-agent-core.
  let runChain = Promise.resolve();
  host.toolsForRun = (input, model, systemPrompt) => {
    const run = runChain.then(async () => {
      currentRun = { model, systemPrompt: systemPrompt ?? "" };
      try {
        const { systemPromptOptions } = await runner.emitBeforeAgentStart(
          { messageType: "user", prompt: input },
          { cwd },
        );
        activateNewExtensionTools(host);
        const registered = runner
          .getAllRegisteredTools()
          .filter(({ definition }) => host.activeTools.has(definition.name));
        return {
          tools: wrapRegisteredTools(registered, runner),
          systemPrompt: systemPromptOptions.forceSystemPrompt,
        };
      } finally {
        currentRun = { model: undefined, systemPrompt: "" };
      }
    });
    runChain = run.catch(() => {});
    return run;
  };
  host.close = async () => {
    await runner.emit({ type: "session_shutdown", reason: "quit" });
    runner.invalidate();
  };
  return host;
}

const extensionHosts = new Map(); // canonical {cwd, entries} -> Promise<host>

async function loadExtensionHost(paths, cwd) {
  // Resolve entries up front so equivalent path spellings (relative vs
  // absolute, ./x vs x) share one host instead of loading the plugins twice.
  const resolvedCwd = resolvePath(cwd);
  const entries = paths.flatMap((p) => resolveExtensionEntries(p, resolvedCwd));
  const key = canonicalJson({ cwd: resolvedCwd, entries });
  let promise = extensionHosts.get(key);
  if (!promise) {
    promise = createExtensionHost(entries, resolvedCwd).catch((err) => {
      if (extensionHosts.get(key) === promise) extensionHosts.delete(key);
      throw err;
    });
    extensionHosts.set(key, promise);
  }
  return promise;
}

async function closeAllExtensionHosts() {
  const hosts = Array.from(extensionHosts.values());
  extensionHosts.clear();
  await Promise.allSettled(
    hosts.map(async (promise) => {
      const host = await promise;
      await host.close();
    }),
  );
}

// --- resident agents -------------------------------------------------------
// A caller's `sessionId` names its latest agent here. agent.run constructs a
// fresh agent replaying `messages[]` and stores it under `sessionId` so
// agent.steer can reach a turn in flight and agent.continue can drain a queued
// follow-up. The caller owns the transcript (every reply echoes it back), so an
// entry evicted by the LRU cap only costs steer/continue, never history.
const MAX_RESIDENT_SESSIONS = 64;
const residentAgents = new Map(); // sessionId -> { agent, model }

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

// Active agent.run / agent.continue handlers by request id — the out-of-band
// `abort` targets.
const activeRuns = new Map();

// Shared active-run lifecycle: register in activeRuns (so out-of-band abort
// finds the handler), run an optional timeoutSeconds watchdog that aborts a
// hung run, always deregister, and report the timeout afterwards.
async function runWithWatchdog(kind, msg, agent, run) {
  activeRuns.set(msg.id ?? null, { agent });
  const timeoutSeconds = Number.isFinite(msg.timeoutSeconds) ? msg.timeoutSeconds : null;
  let timedOut = false;
  const watchdog =
    timeoutSeconds !== null && timeoutSeconds > 0
      ? setTimeout(() => {
          timedOut = true;
          log(`${kind} exceeded ${timeoutSeconds}s, aborting`);
          try {
            agent.abort();
          } catch (err) {
            log("watchdog abort failed:", err?.message ?? String(err));
          }
        }, timeoutSeconds * 1000)
      : null;
  try {
    await run();
  } finally {
    clearTimeout(watchdog);
    if (activeRuns.get(msg.id ?? null)?.agent === agent) activeRuns.delete(msg.id ?? null);
  }
  if (timedOut) {
    throw new Error(`${kind} timed out after ${timeoutSeconds}s and was aborted`);
  }
}

// Shared result envelope for agent.run and agent.continue: final assistant
// text, the full transcript, and only-this-run messages (usage stays per-run
// even as a resident session's transcript grows).
function runResult(piAi, agent, previousCount) {
  const messages = agent.state.messages;
  const last = messages.findLast((m) => m.role === "assistant");
  if (!last) {
    throw new Error("agent produced no assistant message");
  }
  if (last.stopReason === "error" || last.stopReason === "aborted") {
    throw new Error(`agent stopped with reason: ${last.stopReason}`);
  }
  return {
    content: piAi.contentText(last.content),
    // The leading system message is derived from `instructions`, not part
    // of the conversation the caller owns.
    messages: messages.filter((m) => m.role !== "system"),
    newMessages: messages.slice(previousCount).filter((m) => m.role !== "system"),
  };
}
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

  // Transport test hook: block for `ms` milliseconds (timeout-path tests).
  sleep: (msg) => {
    const ms = Math.max(0, Number(msg.ms) || 0);
    return new Promise((resolve) => setTimeout(() => resolve({ slept: ms }), ms));
  },

  // Drop this caller's agent; safe on an unknown session.
  "session.clear": (msg) => {
    if (typeof msg.sessionId !== "string") {
      throw new Error("session.clear needs sessionId");
    }
    const dropped = residentAgents.delete(msg.sessionId);
    return { cleared: true, dropped };
  },

  // Run one prompt to completion on the agent resident under `sessionId`
  // (a fresh one replays `messages[]`).
  //
  // `provider` is a models.json custom-provider entry (id, name, baseUrl,
  // api, apiKey, sessionHeader, compat, models[]); `model` picks one of its
  // model ids. `sessionHeader` names a request header that must carry the
  // session id (opencode-go needs `x-opencode-session`).
  // `mcpServers[]` (command/args/env/toolPrefix/toolTimeoutSeconds for
  // stdio, or url + toolPrefix/toolTimeoutSeconds for streamable HTTP) are
  // connected and their tools exposed to the agent.
  // `skills[]` entries ({name, description, filePath, baseDir} from
  // Python-side discovery) add pi's available_skills prompt block plus a
  // read_skill tool serving the skill files on demand.
  // `messages[]` is the conversation so far (without a system message);
  // `instructions` becomes the system prompt of the agent that replays it.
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

    if (msg.thinkingLevel !== undefined && !THINKING_LEVELS.has(msg.thinkingLevel)) {
      throw new Error(`invalid thinkingLevel: ${msg.thinkingLevel}`);
    }

    // Skills ship as metadata; the bodies stay on disk and load on demand
    // through read_skill. The block below is appended to the system prompt.
    const skillsBlock = skillsPrompt(msg.skills);
    let systemPrompt = [msg.instructions, skillsBlock].filter(Boolean).join("\n\n") || null;

    // MCP servers and extensions connect/load (once per process, cached)
    // before any model call, so a dead server or bad plugin fails the
    // command without touching the provider.
    const tools = await mcpTools(msg.mcpServers);
    tools.push(...(await pythonTools(msg)));
    if (Array.isArray(msg.skills) && msg.skills.length > 0) {
      tools.push(await skillReadTool(msg.skills));
    }
    if (msg.extensions !== undefined) {
      if (
        !Array.isArray(msg.extensions) ||
        !msg.extensions.every((p) => typeof p === "string" && p)
      ) {
        throw new Error("extensions must be an array of non-empty path strings");
      }
    }
    if (Array.isArray(msg.extensions) && msg.extensions.length > 0) {
      const cwd = typeof msg.cwd === "string" && msg.cwd ? msg.cwd : process.cwd();
      const host = await loadExtensionHost(msg.extensions, cwd);
      const { tools: extensionTools, systemPrompt: forcedPrompt } = await host.toolsForRun(
        msg.input,
        model,
        systemPrompt,
      );
      if (forcedPrompt !== undefined) systemPrompt = forcedPrompt;
      // Extensions override same-named MCP/skill tools, matching pi's registry.
      const extensionNames = new Set(extensionTools.map((tool) => tool.name));
      for (let i = tools.length - 1; i >= 0; i--) {
        if (extensionNames.has(tools[i].name)) tools.splice(i, 1);
      }
      tools.push(...extensionTools);
    }

    // Providers that route by conversation (opencode-go) need the session id
    // in a header; pi's own catalog wraps them the same way.
    const sessionId = msg.sessionId ?? randomUUID();
    const sessionHeaders = entry.sessionHeader ? { [entry.sessionHeader]: sessionId } : null;

    const agent = new Agent({
      streamFn: (m, context, options) =>
        models.streamSimple(m, context, {
          ...options,
          ...(msg.maxTokens !== undefined ? { maxTokens: msg.maxTokens } : {}),
          headers: { ...entry.headers, ...options?.headers, ...sessionHeaders },
        }),
      initialState: {
        model,
        // pi prepends the system message itself when the replayed
        // conversation does not start with one.
        ...(systemPrompt ? { systemPrompt } : {}),
        ...(Array.isArray(msg.messages) ? { messages: msg.messages } : {}),
        ...(tools.length > 0 ? { tools } : {}),
        ...(msg.thinkingLevel ? { thinkingLevel: msg.thinkingLevel } : {}),
      },
      ...(msg.sessionId ? { sessionId: msg.sessionId } : {}),
    });
    if (typeof msg.sessionId === "string") {
      residentAgents.delete(msg.sessionId); // LRU bump to most-recent
      residentAgents.set(msg.sessionId, { agent, model });
      if (residentAgents.size > MAX_RESIDENT_SESSIONS) {
        residentAgents.delete(residentAgents.keys().next().value);
      }
    }
    const previousCount = agent.state.messages.length;
    const unsubscribe = msg.stream
      ? agent.subscribe((event) => {
          try {
            send({ type: "event", kind: "agent", id: msg.id ?? null, event: slimAgentEvent(event) });
          } catch (err) {
            log("event forward failed:", err?.message ?? String(err));
          }
        })
      : null;
    try {
      await runWithWatchdog("agent.run", msg, agent, async () => {
        await agent.prompt(msg.input);
        await agent.waitForIdle();
      });
    } finally {
      unsubscribe?.();
    }

    if (agent.state.errorMessage) {
      throw new Error(agent.state.errorMessage);
    }
    return runResult(piAi, agent, previousCount);
  },

  "agent.steer": (msg) => {
    if (typeof msg.sessionId !== "string") {
      throw new Error("agent.steer requires sessionId");
    }
    const entry = residentAgents.get(msg.sessionId);
    if (!entry) {
      throw new Error(`no resident session ${msg.sessionId} (no turn has run on this agent yet)`);
    }
    const message = { role: "user", content: [{ type: "text", text: String(msg.text ?? "") }] };
    if (msg.followUp) {
      entry.agent.followUp(message);
    } else {
      entry.agent.steer(message);
    }
    return { steered: true };
  },

  "agent.continue": async (msg) => {
    if (typeof msg.sessionId !== "string") {
      throw new Error("agent.continue requires sessionId");
    }
    const entry = residentAgents.get(msg.sessionId);
    if (!entry) {
      throw new Error(`no resident session ${msg.sessionId} (no turn has run on this agent yet)`);
    }
    const { piAi } = await loadPi();
    const agent = entry.agent;
    const previousCount = agent.state.messages.length;
    await runWithWatchdog("agent.continue", msg, agent, async () => {
      await agent.continue();
      await agent.waitForIdle();
    });
    return runResult(piAi, agent, previousCount);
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
// Commands queue per chain so a long handler never interleaves within a
// chain; responses correlate by id, not order. Which chain a command runs
// on decides its concurrency:
//   - `session:<id>`: agent.run / session.clear on one agent — runs on the
//     same agent serialize, so a transcript is never replayed twice at once.
//   - null (detached): agent.run without a sessionId and the stateless
//     `sleep` test hook run concurrently.
//   - "global": everything else, strictly ordered.
const chains = new Map(); // chain key -> tail promise
const detached = new Set(); // in-flight detached promises (drain on exit)

function concurrencyKey(msg) {
  if (msg.type === "agent.run") {
    return typeof msg.sessionId === "string" ? `session:${msg.sessionId}` : null;
  }
  if (msg.type === "session.clear" && typeof msg.sessionId === "string") {
    return `session:${msg.sessionId}`;
  }
  if (msg.type === "agent.continue" && typeof msg.sessionId === "string") {
    return `session:${msg.sessionId}`;
  }
  if (msg.type === "sleep") return null;
  return "global";
}

function enqueueLine(line) {
  if (line.trim() === "") return;
  let msg;
  try {
    msg = JSON.parse(line);
  } catch {
    runChained("global", () =>
      send({ type: "response", id: null, success: false, error: "parse error: line is not JSON" }),
    );
    return;
  }
  // A scalar/null payload (e.g. `null`) has no `type` to dispatch and would
  // throw in this listener — fatal for the whole sidecar. Reply instead.
  if (msg === null || typeof msg !== "object" || typeof msg.type !== "string") {
    const id = typeof msg?.id === "string" ? msg.id : null;
    runChained("global", () =>
      send({
        type: "response",
        id,
        success: false,
        error: "parse error: line is not a command object",
      }),
    );
    return;
  }
  // A tool result from Python settles the pending tool call; never a command.
  if (msg.type === "response") {
    const reply = toolReplies.get(msg.id);
    if (!reply) {
      log("stray tool response:", msg.id);
      return;
    }
    if (msg.success) reply.resolve(msg.data ?? {});
    else reply.reject(new Error(String(msg.error ?? "tool call failed")));
    return;
  }
  // Out-of-band abort interrupts its target run without waiting behind any chain.
  if (msg.type === "abort") {
    const targets = msg.id === undefined ? [...activeRuns.values()] : [activeRuns.get(msg.id)].filter(Boolean);
    for (const target of targets) {
      try {
        target.agent.abort();
      } catch (err) {
        log("abort failed:", err?.message ?? String(err));
      }
    }
    return;
  }
  const key = concurrencyKey(msg);
  const task = () =>
    handleMessage(msg).catch((err) => log("line handler failed:", err?.stack ?? String(err)));
  if (key === null) {
    const promise = task();
    detached.add(promise);
    promise.then(
      () => detached.delete(promise),
      () => detached.delete(promise),
    );
  } else {
    runChained(key, task);
  }
}

function runChained(key, task) {
  const tail = (chains.get(key) ?? Promise.resolve())
    .then(task)
    .catch((err) => log("chained task failed:", err?.stack ?? String(err)))
    .then(() => {
      if (chains.get(key) === tail) chains.delete(key);
    });
  chains.set(key, tail);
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
  Promise.all([...chains.values(), ...detached])
    .then(() => Promise.all([closeAllMcp(), closeAllExtensionHosts()]))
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
