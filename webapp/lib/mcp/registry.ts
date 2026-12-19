import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import type { Tool } from "@modelcontextprotocol/sdk/types.js";
import type { ChatCompletionFunctionTool } from "openai/resources/chat/completions";

import { loadMcpConfig, type McpServerConfig, type ParsedConfig } from "./config";

const CONNECT_TIMEOUT_MS = 15_000;
const RETRY_AFTER_MS = 30_000;
const DEFAULT_CALL_TIMEOUT_MS = 20_000;
export const MAX_RESULT_CHARS = 8_000;

/** Connects a client for one server config. Injected in tests. */
export type Connector = (config: McpServerConfig) => Promise<Client>;

export const defaultConnector: Connector = async (config) => {
  const client = new Client({ name: "wikivoyage-webapp", version: "0.1.0" });
  const transport =
    config.transport === "stdio"
      ? new StdioClientTransport({ command: config.command, args: config.args, env: config.env, cwd: config.cwd, stderr: "inherit" })
      : new StreamableHTTPClientTransport(new URL(config.url), { requestInit: { headers: config.headers } });
  await client.connect(transport, { timeout: CONNECT_TIMEOUT_MS });
  return client;
};

interface Connection {
  key: string;
  config: McpServerConfig;
  /** Resolves to null when connecting failed; failedAt then gates the retry. */
  ready: Promise<{ client: Client; tools: Tool[] } | null>;
  failedAt?: number;
  closed?: boolean;
}

/** The tools of one request: OpenAI definitions plus a router back to the MCP server that owns each one. */
export interface Toolset {
  tools: ChatCompletionFunctionTool[];
  /** OpenAI tool name → "server/tool", for display. */
  label(name: string): string;
  call(name: string, argsJson: string, signal?: AbortSignal): Promise<string>;
}

/** OpenAI function names must match ^[a-zA-Z0-9_-]{1,64}$. */
export function openaiToolName(server: string, tool: string, taken: Set<string>): string {
  const base = `${server}__${tool.replace(/[^A-Za-z0-9_-]/g, "_")}`.slice(0, 64);
  let name = base;
  for (let i = 2; taken.has(name); i++) name = `${base.slice(0, 64 - String(i).length - 1)}_${i}`;
  taken.add(name);
  return name;
}

export function isToolAllowed(config: McpServerConfig, tool: string): boolean {
  if (config.allowedTools && !config.allowedTools.includes(tool)) return false;
  return !config.disabledTools?.includes(tool);
}

/** Flatten an MCP tool result into text for the model. */
export function resultToText(result: Awaited<ReturnType<Client["callTool"]>>): string {
  const parts: string[] = [];
  const content = Array.isArray(result.content) ? result.content : [];
  for (const c of content as { type: string; text?: string; resource?: { uri?: string; text?: string } }[]) {
    if (c.type === "text" && c.text) parts.push(c.text);
    else if (c.type === "resource" && c.resource?.text) parts.push(c.resource.text);
    else if (c.type === "resource_link" || c.type === "resource") parts.push(`[resource ${c.resource?.uri ?? ""}]`.trim());
    else parts.push(`[${c.type} omitted]`);
  }
  if (!parts.length && result.structuredContent) parts.push(JSON.stringify(result.structuredContent));
  if (!parts.length && "toolResult" in result) parts.push(JSON.stringify(result.toolResult));
  let text = parts.join("\n") || "(empty result)";
  if (result.isError) text = `Error: ${text}`;
  return text.length > MAX_RESULT_CHARS ? `${text.slice(0, MAX_RESULT_CHARS)} …[truncated]` : text;
}

export class McpRegistry {
  private connections = new Map<string, Connection>();

  constructor(
    private readonly connector: Connector = defaultConnector,
    private readonly load: () => ParsedConfig = loadMcpConfig,
  ) {}

  /** Bring connections in line with the config, then return the tools of every server that is up. */
  async toolset(): Promise<Toolset> {
    const { servers } = this.load();
    const wanted = new Map(servers.map((s) => [s.name, s]));

    for (const [name, conn] of this.connections) {
      const cfg = wanted.get(name);
      if (!cfg || JSON.stringify(cfg) !== conn.key) this.drop(name, conn);
    }
    for (const cfg of servers) {
      const conn = this.connections.get(cfg.name);
      if (!conn || (conn.failedAt !== undefined && Date.now() - conn.failedAt > RETRY_AFTER_MS)) this.open(cfg);
    }

    const tools: ChatCompletionFunctionTool[] = [];
    const routes = new Map<string, { client: Client; server: McpServerConfig; tool: string }>();
    const taken = new Set<string>();
    const conns = [...this.connections.values()];
    const ready = await Promise.all(conns.map((c) => c.ready));
    conns.forEach((conn, i) => {
      const up = ready[i];
      if (!up) return;
      for (const t of up.tools) {
        if (!isToolAllowed(conn.config, t.name)) continue;
        const name = openaiToolName(conn.config.name, t.name, taken);
        routes.set(name, { client: up.client, server: conn.config, tool: t.name });
        tools.push({
          type: "function",
          function: {
            name,
            description: `[${conn.config.name}] ${t.description ?? t.title ?? t.name}`.slice(0, 1024),
            parameters: (t.inputSchema ?? { type: "object", properties: {} }) as Record<string, unknown>,
          },
        });
      }
    });

    return {
      tools,
      label: (name) => {
        const r = routes.get(name);
        return r ? `${r.server.name}/${r.tool}` : name;
      },
      call: async (name, argsJson, signal) => {
        const route = routes.get(name);
        if (!route) return `Error: unknown tool ${name}`;
        let args: Record<string, unknown>;
        try {
          args = argsJson.trim() ? JSON.parse(argsJson) : {};
        } catch {
          return "Error: tool arguments were not valid JSON";
        }
        try {
          const result = await route.client.callTool({ name: route.tool, arguments: args }, undefined, {
            timeout: route.server.timeoutMs ?? DEFAULT_CALL_TIMEOUT_MS,
            signal,
          });
          return resultToText(result);
        } catch (e) {
          return `Error: ${e instanceof Error ? e.message : String(e)}`;
        }
      },
    };
  }

  /** Close every connection (tests, shutdown). */
  async close(): Promise<void> {
    for (const [name, conn] of this.connections) this.drop(name, conn);
  }

  private open(cfg: McpServerConfig) {
    const conn: Connection = { key: JSON.stringify(cfg), config: cfg, ready: Promise.resolve(null) };
    conn.ready = (async () => {
      try {
        const client = await this.connector(cfg);
        const tools: Tool[] = [];
        let cursor: string | undefined;
        do {
          const page = await client.listTools(cursor ? { cursor } : undefined, { timeout: CONNECT_TIMEOUT_MS });
          tools.push(...page.tools);
          cursor = page.nextCursor;
        } while (cursor);
        if (conn.closed) {
          await client.close().catch(() => {});
          return null;
        }
        // Server went away (process exited, session ended): reconnect on the next request.
        client.onclose = () => {
          if (this.connections.get(cfg.name) === conn) this.connections.delete(cfg.name);
        };
        console.info(`[mcp] ${cfg.name}: connected, ${tools.length} tool(s)`);
        return { client, tools };
      } catch (e) {
        conn.failedAt = Date.now();
        console.warn(`[mcp] ${cfg.name}: connect failed: ${e instanceof Error ? e.message : String(e)}`);
        return null;
      }
    })();
    this.connections.set(cfg.name, conn);
  }

  private drop(name: string, conn: Connection) {
    conn.closed = true;
    this.connections.delete(name);
    void conn.ready.then((up) => up?.client.close().catch(() => {}));
    console.info(`[mcp] ${name}: disconnected`);
  }
}

// One registry per server process; survives dev hot reloads so stdio children are not orphaned.
const g = globalThis as unknown as { __mcpRegistry?: McpRegistry };
export function mcpRegistry(): McpRegistry {
  return (g.__mcpRegistry ??= new McpRegistry());
}
