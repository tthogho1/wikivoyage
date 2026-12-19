import fs from "node:fs";
import path from "node:path";
import { z } from "zod";

/**
 * Pluggable MCP servers for the chat, read from mcp.json (or the file MCP_CONFIG names).
 * Same shape as Claude Desktop / Claude Code: { "mcpServers": { "<name>": { command | url, ... } } }.
 * Add an entry to plug a server in; delete it or set "disabled": true to take it out. The file is
 * re-read whenever its mtime changes, so no restart is needed.
 */

type Env = Record<string, string | undefined>;

const SERVER_NAME = /^[A-Za-z0-9_-]{1,32}$/;

const Common = {
  disabled: z.boolean().optional(),
  /** Only expose these tools (MCP tool names). */
  allowedTools: z.array(z.string()).optional(),
  /** Never expose these tools. */
  disabledTools: z.array(z.string()).optional(),
  /** Per tool-call timeout. */
  timeoutMs: z.number().int().positive().optional(),
};

const StdioEntry = z.object({
  command: z.string().min(1),
  args: z.array(z.string()).optional(),
  env: z.record(z.string(), z.string()).optional(),
  cwd: z.string().optional(),
  ...Common,
});

const HttpEntry = z.object({
  url: z.string().min(1),
  headers: z.record(z.string(), z.string()).optional(),
  ...Common,
});

const Entry = z.union([StdioEntry, HttpEntry]);

const File = z.object({ mcpServers: z.record(z.string(), z.unknown()).default({}) });

interface Filters {
  allowedTools?: string[];
  disabledTools?: string[];
  timeoutMs?: number;
}

export type McpServerConfig =
  | ({ name: string; transport: "stdio"; command: string; args: string[]; env?: Record<string, string>; cwd?: string } & Filters)
  | ({ name: string; transport: "http"; url: string; headers?: Record<string, string> } & Filters);

export interface ParsedConfig {
  servers: McpServerConfig[];
  /** Entries that were skipped, with the reason. Logged, never fatal. */
  errors: string[];
}

/** Replace ${VAR} with the environment value; collect names that are not set. */
function interpolate(value: string, env: Env, missing: Set<string>): string {
  return value.replace(/\$\{([A-Za-z_][A-Za-z0-9_]*)\}/g, (_, name: string) => {
    const v = env[name];
    if (v === undefined) {
      missing.add(name);
      return "";
    }
    return v;
  });
}

function interpolateRecord(rec: Record<string, string> | undefined, env: Env, missing: Set<string>) {
  if (!rec) return undefined;
  return Object.fromEntries(Object.entries(rec).map(([k, v]) => [k, interpolate(v, env, missing)]));
}

/** Validate a parsed mcp.json. Pure, for tests. Disabled and invalid entries are left out. */
export function parseMcpConfig(json: unknown, env: Env = process.env): ParsedConfig {
  const errors: string[] = [];
  const file = File.safeParse(json);
  if (!file.success) return { servers: [], errors: [`mcp config: ${file.error.issues[0]?.message ?? "invalid"}`] };

  const servers: McpServerConfig[] = [];
  for (const [name, raw] of Object.entries(file.data.mcpServers)) {
    if (!SERVER_NAME.test(name)) {
      errors.push(`${name}: server names may only use letters, digits, _ and - (max 32)`);
      continue;
    }
    const entry = Entry.safeParse(raw);
    if (!entry.success) {
      errors.push(`${name}: needs "command" (stdio) or "url" (HTTP): ${entry.error.issues[0]?.message ?? ""}`);
      continue;
    }
    const e = entry.data;
    if (e.disabled) continue;

    const missing = new Set<string>();
    const filters: Filters = { allowedTools: e.allowedTools, disabledTools: e.disabledTools, timeoutMs: e.timeoutMs };
    let server: McpServerConfig;
    if ("command" in e) {
      server = {
        name,
        transport: "stdio",
        command: interpolate(e.command, env, missing),
        args: (e.args ?? []).map((a) => interpolate(a, env, missing)),
        env: interpolateRecord(e.env, env, missing),
        cwd: e.cwd ? interpolate(e.cwd, env, missing) : undefined,
        ...filters,
      };
    } else {
      const url = interpolate(e.url, env, missing);
      try {
        new URL(url);
      } catch {
        errors.push(`${name}: invalid url`);
        continue;
      }
      server = { name, transport: "http", url, headers: interpolateRecord(e.headers, env, missing), ...filters };
    }
    if (missing.size) {
      errors.push(`${name}: environment variable(s) not set: ${[...missing].join(", ")}`);
      continue;
    }
    servers.push(server);
  }
  return { servers, errors };
}

export function mcpConfigPath(): string {
  return process.env.MCP_CONFIG || path.resolve(/*turbopackIgnore: true*/ process.cwd(), "mcp.json");
}

let cache: { path: string; mtimeMs: number; config: ParsedConfig } | null = null;

/** Read the config file, re-parsing only when its path or mtime changed. No file means no servers. */
export function loadMcpConfig(): ParsedConfig {
  const file = mcpConfigPath();
  let mtimeMs: number;
  try {
    mtimeMs = fs.statSync(/*turbopackIgnore: true*/ file).mtimeMs;
  } catch {
    return { servers: [], errors: [] };
  }
  if (cache && cache.path === file && cache.mtimeMs === mtimeMs) return cache.config;

  let config: ParsedConfig;
  try {
    config = parseMcpConfig(JSON.parse(fs.readFileSync(/*turbopackIgnore: true*/ file, "utf8")));
  } catch (e) {
    config = { servers: [], errors: [`${file}: ${e instanceof Error ? e.message : String(e)}`] };
  }
  for (const err of config.errors) console.warn("[mcp] skipped:", err);
  console.info(`[mcp] loaded ${file}: ${config.servers.map((s) => s.name).join(", ") || "(no servers)"}`);
  cache = { path: file, mtimeMs, config };
  return config;
}
