import { describe, expect, it } from "vitest";

import { parseMcpConfig } from "./config";

describe("parseMcpConfig", () => {
  it("reads stdio and http servers and fills ${VAR} from the environment", () => {
    const { servers, errors } = parseMcpConfig(
      {
        mcpServers: {
          weather: { command: "npx", args: ["-y", "pkg", "--key=${KEY}"], env: { TOKEN: "${KEY}" } },
          flights: { url: "https://example.com/mcp", headers: { Authorization: "Bearer ${KEY}" }, allowedTools: ["search"] },
        },
      },
      { KEY: "s3cret" },
    );
    expect(errors).toEqual([]);
    expect(servers).toEqual([
      expect.objectContaining({ name: "weather", transport: "stdio", args: ["-y", "pkg", "--key=s3cret"], env: { TOKEN: "s3cret" } }),
      expect.objectContaining({ name: "flights", transport: "http", headers: { Authorization: "Bearer s3cret" }, allowedTools: ["search"] }),
    ]);
  });

  it("leaves out disabled servers silently", () => {
    const { servers, errors } = parseMcpConfig({ mcpServers: { a: { command: "x", disabled: true } } }, {});
    expect(servers).toEqual([]);
    expect(errors).toEqual([]);
  });

  it("skips invalid entries and unset variables but keeps the rest", () => {
    const { servers, errors } = parseMcpConfig(
      {
        mcpServers: {
          ok: { command: "x" },
          noTransport: { args: [] },
          "bad name!": { command: "x" },
          missingVar: { url: "https://e.com/${NOPE}" },
          badUrl: { url: "not a url" },
        },
      },
      {},
    );
    expect(servers.map((s) => s.name)).toEqual(["ok"]);
    expect(errors).toHaveLength(4);
    expect(errors.join("\n")).toMatch(/NOPE/);
  });

  it("treats a missing mcpServers key as no servers", () => {
    expect(parseMcpConfig({}, {})).toEqual({ servers: [], errors: [] });
  });
});
