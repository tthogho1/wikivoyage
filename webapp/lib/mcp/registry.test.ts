import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { afterEach, describe, expect, it } from "vitest";
import { z } from "zod";

import type { McpServerConfig, ParsedConfig } from "./config";
import { McpRegistry, openaiToolName, resultToText } from "./registry";

/** A fake MCP server with two tools, connected in-process. */
async function fakeConnector(): Promise<Client> {
  const server = new McpServer({ name: "fake", version: "1.0.0" });
  server.registerTool(
    "get.forecast",
    { description: "Forecast for a city", inputSchema: { city: z.string() } },
    async ({ city }) => ({ content: [{ type: "text", text: `Sunny in ${city}` }] }),
  );
  server.registerTool("boom", { description: "Always fails" }, async () => ({
    content: [{ type: "text", text: "nope" }],
    isError: true,
  }));
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(b);
  const client = new Client({ name: "test", version: "1.0.0" });
  await client.connect(a);
  return client;
}

function registryWith(servers: McpServerConfig[]) {
  let config: ParsedConfig = { servers, errors: [] };
  const reg = new McpRegistry(fakeConnector, () => config);
  return { reg, set: (s: McpServerConfig[]) => (config = { servers: s, errors: [] }) };
}

const weather: McpServerConfig = { name: "weather", transport: "stdio", command: "unused", args: [] };

let current: McpRegistry | null = null;
afterEach(async () => {
  await current?.close();
  current = null;
});

describe("openaiToolName", () => {
  it("prefixes the server, sanitises and de-duplicates", () => {
    const taken = new Set<string>();
    expect(openaiToolName("w", "get.forecast", taken)).toBe("w__get_forecast");
    expect(openaiToolName("w", "get forecast", taken)).toBe("w__get_forecast_2");
    expect(openaiToolName("w", "x".repeat(100), taken)).toHaveLength(64);
  });
});

describe("resultToText", () => {
  it("joins text, marks errors and truncates", () => {
    expect(resultToText({ content: [{ type: "text", text: "a" }, { type: "image", data: "", mimeType: "image/png" }] })).toBe(
      "a\n[image omitted]",
    );
    expect(resultToText({ content: [{ type: "text", text: "bad" }], isError: true })).toBe("Error: bad");
    expect(resultToText({ content: [{ type: "text", text: "x".repeat(9000) }] })).toMatch(/…\[truncated\]$/);
  });
});

describe("McpRegistry", () => {
  it("exposes the tools of configured servers and routes calls", async () => {
    const { reg } = registryWith([weather]);
    current = reg;
    const ts = await reg.toolset();
    expect(ts.tools.map((t) => t.function.name)).toEqual(["weather__get_forecast", "weather__boom"]);
    expect(ts.label("weather__get_forecast")).toBe("weather/get.forecast");
    expect(await ts.call("weather__get_forecast", '{"city":"Kyoto"}')).toBe("Sunny in Kyoto");
    expect(await ts.call("weather__boom", "{}")).toBe("Error: nope");
    expect(await ts.call("weather__get_forecast", "{not json")).toMatch(/^Error:/);
    expect(await ts.call("nope__x", "{}")).toMatch(/unknown tool/);
  });

  it("applies allowedTools / disabledTools", async () => {
    const { reg } = registryWith([{ ...weather, disabledTools: ["boom"] }]);
    current = reg;
    expect((await reg.toolset()).tools.map((t) => t.function.name)).toEqual(["weather__get_forecast"]);
  });

  it("follows config changes: servers can be added and removed without a restart", async () => {
    const { reg, set } = registryWith([]);
    current = reg;
    expect((await reg.toolset()).tools).toEqual([]);
    set([weather, { ...weather, name: "maps" }]);
    expect((await reg.toolset()).tools).toHaveLength(4);
    set([{ ...weather, name: "maps" }]);
    expect((await reg.toolset()).tools.map((t) => t.function.name)).toEqual(["maps__get_forecast", "maps__boom"]);
  });

  it("skips a server that fails to connect", async () => {
    const reg = new McpRegistry(
      async (cfg) => (cfg.name === "down" ? Promise.reject(new Error("refused")) : fakeConnector()),
      () => ({ servers: [weather, { ...weather, name: "down" }], errors: [] }),
    );
    current = reg;
    expect((await reg.toolset()).tools).toHaveLength(2);
  });
});
