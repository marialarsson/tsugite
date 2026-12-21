import { describe, expect, it } from "vitest";
import {
  HostSession,
  GALLERY_AGENT_PRESETS,
  MemoryAppDataStore,
  buildGalleryAgentRequest,
  catalogSeedsFor,
  createClaudeGalleryAgent,
  createCursorGalleryAgent,
  createDeepSeekGalleryAgent,
  createGrokGalleryAgent,
  createFunctionGalleryAgent,
  createHttpGalleryAgent,
  createLocalGalleryAgent,
  createPromptGalleryAgent,
  formatGalleryAgentPrompt,
  galleryAgentFromConfig,
  galleryAgentModelsUrl,
  listGalleryAgentModels,
  ingestGalleryProposals,
  LOCAL_GALLERY_AGENT_ID,
  parseGalleryAgentResponse,
  patchGalleryAgentConfig,
  proposeGalleryAgentJoints,
  persistedGalleryPath,
  readPersistedGallery,
} from "../src/core/index.js";

describe("gallery agent request/response", () => {
  it("builds a request that describes topology and height-field constraints", () => {
    const host = new HostSession();
    host.setTimberCount(4);
    const req = buildGalleryAgentRequest(host.getJointParams(), { limit: 8, rankBy: "strength" });
    expect(req.task).toBe("propose_valid_joints");
    expect(req.topology.timberCount).toBe(4);
    expect(req.constraints.heightFieldCount).toBe(3);
    expect(req.constraints.heightFieldShape).toEqual([3, 3]);
    expect(req.constraints.heightRange).toEqual([0, 3]);
    expect(req.constraints.recommendedResolution).toBe(4);
    expect(req.constraints.minStrength).toBe(54);
    expect(req.knownJoints.count).toBe(0);
    expect(req.instructions).toMatch(/at least 54/);
    expect(req.limit).toBe(8);
    expect(req.instructions).toMatch(/4×4/);
  });

  it("parses fenced JSON and a bare proposals array", () => {
    const hfs = [[[1, 1, 1], [1, 2, 1], [1, 1, 1]]];
    const fenced = parseGalleryAgentResponse(
      `Here you go:\n\`\`\`json\n${JSON.stringify({ proposals: [{ heightFields: hfs }] })}\n\`\`\``,
    );
    expect(fenced.proposals[0].heightFields).toEqual(hfs);
    const arr = parseGalleryAgentResponse([{ heightFields: hfs, note: "alt" }]);
    expect(arr.proposals[0].note).toBe("alt");
  });
});

describe("ingestGalleryProposals", () => {
  it("drops invalid and malformed proposals, then ranks valid ones by strength", () => {
    const host = new HostSession();
    host.setTimberCount(4);
    const params = host.getJointParams();
    const seeds = catalogSeedsFor(params);
    expect(seeds.length).toBeGreaterThan(1);

    const malformed = { heightFields: [[[0]]] };
    const invalid = {
      heightFields: seeds[0].map((field) => field.map((row) => row.map(() => 0))),
    };
    const ingested = ingestGalleryProposals(
      params,
      [
        { heightFields: seeds[1] },
        malformed,
        { heightFields: seeds[0] },
        invalid,
        { heightFields: seeds[0] },
      ],
      "strength",
    );

    expect(ingested.accepted).toBeGreaterThanOrEqual(2);
    expect(ingested.rejected).toBeGreaterThanOrEqual(2);
    expect(ingested.added).toBeGreaterThanOrEqual(2);
    expect(ingested.tooWeak).toBe(0);
    expect(ingested.entries.every((e) => e.strengthScore >= 54)).toBe(true);
    expect(ingested.entries.every((e) => e.strengthScore === e.contactScore + e.frictionScore)).toBe(
      true,
    );
    for (let i = 1; i < ingested.entries.length; i++) {
      expect(ingested.entries[i - 1].strengthScore).toBeGreaterThanOrEqual(
        ingested.entries[i].strengthScore,
      );
    }
  });

  it("acceptAnyValid saves a geometrically valid joint below the strength floor", () => {
    const host = new HostSession();
    const hfs = host.getJointParams().heightFields;
    const ingested = ingestGalleryProposals(
      host.getJointParams(),
      [{ heightFields: hfs }],
      "strength",
      [],
      { minStrength: 10_000, acceptAnyValid: true },
    );
    expect(ingested.added).toBe(1);
    expect(ingested.tooWeak).toBe(0);
    expect(ingested.entries).toHaveLength(1);
  });

  it("does not save a valid joint below the strength floor", () => {
    const host = new HostSession();
    const hfs = host.getJointParams().heightFields;
    const ingested = ingestGalleryProposals(
      host.getJointParams(),
      [{ heightFields: hfs }],
      "strength",
      [],
      { minStrength: 10_000 },
    );
    expect(ingested.tooWeak).toBe(1);
    expect(ingested.accepted).toBe(0);
    expect(ingested.added).toBe(0);
    expect(ingested.entries).toHaveLength(0);
  });
});

describe("proposeGalleryAgentJoints", () => {
  it("returns well-formed height fields for a 5-timber 4×4 request", () => {
    const host = new HostSession();
    host.setTimberCount(5);
    host.setResolution(4);
    const req = buildGalleryAgentRequest(host.getJointParams(), { limit: 4 });
    expect(req.instructions).toMatch(/any geometrically valid/i);
    const proposals = proposeGalleryAgentJoints(req, { budget: 80, includeUnverified: true });
    expect(proposals.length).toBeGreaterThan(0);
    expect(proposals[0].heightFields).toHaveLength(4);
    expect(proposals[0].heightFields[0]).toHaveLength(4);
    expect(proposals[0].heightFields[0][0]).toHaveLength(4);
  });

  it("respects the evaluation budget and does not emit unverified joints by default", () => {
    const host = new HostSession();
    host.setTimberCount(5);
    host.setResolution(4);
    const req = buildGalleryAgentRequest(host.getJointParams(), { limit: 4 });
    const proposals = proposeGalleryAgentJoints(req, { budget: 20 });
    expect(proposals.every((p) => p.note !== "unverified")).toBe(true);
  });
});

describe("HostSession agent gallery", () => {
  it("registers an arbitrary agent, requests joints, and fills the gallery", async () => {
    const host = new HostSession();
    host.setTimberCount(4);
    expect(host.ensureAgentVoxelResolution()).toEqual({ resolution: 4, changed: true });
    const seeds = catalogSeedsFor(host.getJointParams());
    expect(seeds.length).toBeGreaterThan(0);
    host.registerGalleryAgent(
      createFunctionGalleryAgent({
        id: "cursor-like",
        label: "Cursor agent",
        propose: () => ({
          proposals: seeds.map((heightFields) => ({ heightFields })),
        }),
      }),
    );

    host.setView({ gallerySearch: "agent" });
    expect(host.getGallery()).toEqual([]);

    const result = await host.requestAgentGallery("cursor-like");
    expect(result.accepted).toBe(seeds.length);
    const gal = host.getGallery();
    expect(gal.length).toBe(seeds.length);
    expect(gal[0].strengthScore).toBeGreaterThanOrEqual(gal[gal.length - 1].strengthScore);
    expect(host.applyGalleryEntry(0)).toBe(true);
    expect(host.evaluate().valid).toBe(true);
    expect(host.getJointParams().resolution).toBe(4);
  });

  it("prompt agents wrap the request and parse the model text", async () => {
    const host = new HostSession();
    const params = host.getJointParams();
    host.registerGalleryAgent(
      createPromptGalleryAgent({
        id: "cursor",
        label: "Cursor",
        complete: (prompt, request) => {
          expect(prompt).toContain("propose_valid_joints");
          expect(request.topology.timberCount).toBe(2);
          return JSON.stringify({
            proposals: [{ heightFields: params.heightFields, note: "keep current" }],
          });
        },
      }),
    );
    const result = await host.requestAgentGallery("cursor");
    expect(result.accepted).toBe(1);
    expect(host.getGallery()[0].strengthScore).toBeGreaterThan(0);
  });

  it("HTTP agents POST the request and ingest the JSON body", async () => {
    const host = new HostSession();
    const hfs = host.getJointParams().heightFields;
    const fetchImpl = async (_url: string, init?: { body?: string }) => {
      const body = JSON.parse(String(init?.body));
      expect(body.task).toBe("propose_valid_joints");
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ proposals: [{ heightFields: hfs }] }),
      };
    };
    host.registerGalleryAgent(
      createHttpGalleryAgent({
        id: "http",
        label: "Remote agent",
        url: "https://agent.example/gallery",
        fetchImpl,
      }),
    );
    const result = await host.requestAgentGallery("http");
    expect(result.accepted).toBe(1);
    expect(host.getGalleryAgentStatus()?.agentId).toBe("http");
  });

  it("ingestAgentGallery is the MCP-style return path", () => {
    const host = new HostSession();
    const req = host.getGalleryAgentRequest();
    expect(formatGalleryAgentPrompt(req)).toContain("Request JSON");
    const ingested = host.ingestAgentGallery({
      proposals: [{ heightFields: host.getJointParams().heightFields }],
    });
    expect(ingested.accepted).toBe(1);
    expect(ingested.added).toBe(1);
    expect(host.getViewState().gallerySearch).toBe("agent");
  });

  it("always registers a built-in proposer that cannot be removed", () => {
    const host = new HostSession();
    expect(host.listGalleryAgents().some((a) => a.id === LOCAL_GALLERY_AGENT_ID)).toBe(true);
    host.unregisterGalleryAgent(LOCAL_GALLERY_AGENT_ID);
    expect(host.listGalleryAgents().some((a) => a.id === LOCAL_GALLERY_AGENT_ID)).toBe(true);
  });

  it("replaceGalleryAgents keeps the active selection across a rebuild", () => {
    const host = new HostSession();
    const claude = createClaudeGalleryAgent({
      id: "claude-1",
      apiKey: "sk-ant-test",
      fetchImpl: async () => ({
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({
            content: [{ type: "text", text: JSON.stringify({ proposals: [] }) }],
          }),
      }),
    });
    host.replaceGalleryAgents([createLocalGalleryAgent(), claude]);
    host.setView({ activeGalleryAgentId: "claude-1" });
    // Simulate React re-applying agentConfigs (hydrate) — must not fall back to local-search.
    host.replaceGalleryAgents([createLocalGalleryAgent(), claude]);
    expect(host.getViewState().activeGalleryAgentId).toBe("claude-1");
  });

  it("5-timber empty cells still reject invalid proposals", () => {
    const host = new HostSession();
    host.setTimberCount(5);
    host.setResolution(4);
    const req = host.getGalleryAgentRequest();
    expect(req.instructions).toMatch(/any geometrically valid/i);
    const blank = Array.from({ length: 4 }, () =>
      Array.from({ length: 4 }, () => Array.from({ length: 4 }, () => 0)),
    );
    const ingested = host.ingestAgentGallery({ proposals: [{ heightFields: blank }] });
    expect(ingested.accepted).toBe(0);
    expect(ingested.rejected).toBe(1);
    expect(ingested.entries).toHaveLength(0);
  });


  it("merges a second ask into the saved gallery instead of replacing it", async () => {
    const host = new HostSession();
    const store = new MemoryAppDataStore("WoodStruct");
    await host.attachAppData(store);
    const local = host.getGallery(8);
    expect(local.length).toBeGreaterThan(1);
    const [first, second] = local;
    expect(JSON.stringify(first.heightFields)).not.toBe(JSON.stringify(second.heightFields));

    host.setView({ gallerySearch: "agent" });
    const round1 = host.ingestAgentGallery({
      proposals: [{ heightFields: first.heightFields }],
    });
    expect(round1.added).toBe(1);
    expect(host.getGallery()).toHaveLength(1);

    const round2 = host.ingestAgentGallery({
      proposals: [
        { heightFields: second.heightFields },
        { heightFields: first.heightFields },
      ],
    });
    expect(round2.added).toBe(1);
    expect(round2.duplicates).toBe(1);
    expect(host.getGallery()).toHaveLength(2);
    expect(host.getGallery()[0].strengthScore).toBeGreaterThanOrEqual(
      host.getGallery()[1].strengthScore,
    );

    const failed = host.ingestAgentGallery({ proposals: [{ heightFields: [[[0]]] }] });
    expect(failed.added).toBe(0);
    expect(host.getGallery()).toHaveLength(2);

    await Promise.resolve();
    const loaded = await readPersistedGallery(store, host.getJointParams());
    expect(loaded?.entries).toHaveLength(2);

    const req = host.getGalleryAgentRequest();
    expect(req.knownJoints.count).toBe(2);
    expect(req.knownJoints.bestStrength).toBe(host.getGallery()[0].strengthScore);
    expect(req.instructions).toMatch(/stronger|score higher/i);
  });

  it("HTTP ask includes saved joints so the agent can try to beat them", async () => {
    const host = new HostSession();
    const hfs = host.getJointParams().heightFields;
    host.ingestAgentGallery({ proposals: [{ heightFields: hfs }] });
    let postedKnown = 0;
    host.registerGalleryAgent(
      createHttpGalleryAgent({
        id: "http",
        label: "Remote agent",
        url: "https://agent.example/gallery",
        fetchImpl: async (_url, init) => {
          const body = JSON.parse(String(init?.body)) as {
            knownJoints: { count: number; bestStrength: number };
          };
          postedKnown = body.knownJoints.count;
          return {
            ok: true,
            status: 200,
            text: async () => JSON.stringify({ proposals: [{ heightFields: hfs }] }),
          };
        },
      }),
    );
    const result = await host.requestAgentGallery("http");
    expect(postedKnown).toBe(1);
    expect(result.added).toBe(0);
    expect(result.duplicates).toBe(1);
    expect(host.getGallery()).toHaveLength(1);
  });

  it("raises four-timber requests to a 4×4 grid before asking", async () => {
    const host = new HostSession();
    host.setTimberCount(4);
    expect(host.getJointParams().resolution).toBe(3);
    let postedRes: number | undefined;
    host.registerGalleryAgent(
      createHttpGalleryAgent({
        id: "http",
        label: "Remote agent",
        url: "https://agent.example/gallery",
        fetchImpl: async (_url, init) => {
          const body = JSON.parse(String(init?.body)) as {
            topology: { resolution: number };
            constraints: { minStrength: number };
          };
          postedRes = body.topology.resolution;
          expect(body.constraints.minStrength).toBe(96);
          return {
            ok: true,
            status: 200,
            text: async () => JSON.stringify({ proposals: [] }),
          };
        },
      }),
    );
    await host.requestAgentGallery("http");
    expect(postedRes).toBe(4);
    expect(host.getJointParams().resolution).toBe(4);
  });

  it("adopts a coarser-to-finer grid when ingesting agent height fields", () => {
    const primed = new HostSession();
    primed.setTimberCount(4);
    primed.setResolution(4);
    const seed = catalogSeedsFor(primed.getJointParams())[0];
    expect(seed).toBeTruthy();

    const host = new HostSession();
    host.setTimberCount(4);
    expect(host.getJointParams().resolution).toBe(3);
    const ingested = host.ingestAgentGallery({ proposals: [{ heightFields: seed }] });
    expect(host.getJointParams().resolution).toBe(4);
    expect(ingested.accepted).toBe(1);
  });

  it("raising the voxel grid before a second ask keeps joints saved for that grid", async () => {
    const store = new MemoryAppDataStore("WoodStruct");
    const primed = new HostSession();
    primed.setTimberCount(4);
    primed.setResolution(4);
    const seed = catalogSeedsFor(primed.getJointParams())[0];
    expect(seed).toBeTruthy();
    await primed.attachAppData(store);
    primed.setView({ gallerySearch: "agent" });
    primed.ingestAgentGallery({ proposals: [{ heightFields: seed }] }, "fn");
    await Promise.resolve();
    expect((await readPersistedGallery(store, primed.getJointParams()))?.entries).toHaveLength(1);

    const host = new HostSession();
    await host.attachAppData(store);
    host.setTimberCount(4);
    expect(host.getJointParams().resolution).toBe(3);
    host.registerGalleryAgent(
      createFunctionGalleryAgent({
        id: "fn",
        label: "fn",
        propose: () => ({ proposals: [{ heightFields: seed }] }),
      }),
    );
    const result = await host.requestAgentGallery("fn");
    expect(host.getJointParams().resolution).toBe(4);
    expect(result.duplicates).toBe(1);
    expect(result.added).toBe(0);
    expect(host.getGallery()).toHaveLength(1);
  });
});

describe("built-in gallery agent URLs", () => {
  it("ships Cursor, Claude, DeepSeek, and Grok endpoints", () => {
    expect(GALLERY_AGENT_PRESETS.map((p) => p.id)).toEqual(["cursor", "claude", "deepseek", "grok"]);
    expect(GALLERY_AGENT_PRESETS.find((p) => p.id === "cursor")?.url).toBe(
      "https://api.cursor.com/v1/agents",
    );
    expect(GALLERY_AGENT_PRESETS.find((p) => p.id === "claude")?.url).toBe(
      "https://api.anthropic.com/v1/messages",
    );
    expect(GALLERY_AGENT_PRESETS.find((p) => p.id === "deepseek")?.url).toBe(
      "https://api.deepseek.com/chat/completions",
    );
    expect(GALLERY_AGENT_PRESETS.find((p) => p.id === "deepseek")?.model).toBe("deepseek-flash");
    expect(GALLERY_AGENT_PRESETS.find((p) => p.id === "grok")?.url).toBe(
      "https://api.x.ai/v1/chat/completions",
    );
    expect(GALLERY_AGENT_PRESETS.find((p) => p.id === "grok")?.model).toBe("grok-4.7");
    for (const preset of GALLERY_AGENT_PRESETS) {
      expect(preset.model.length).toBeGreaterThan(0);
      expect(galleryAgentModelsUrl(preset.id, preset.url)).toMatch(/^https:\/\//);
    }
  });

  it("Claude uses only an API key against the Messages URL", async () => {
    const host = new HostSession();
    const hfs = host.getJointParams().heightFields;
    const fetchImpl = async (url: string, init?: { headers?: Record<string, string>; body?: string }) => {
      expect(url).toBe("https://api.anthropic.com/v1/messages");
      expect(init?.headers?.["x-api-key"]).toBe("sk-ant-test");
      const body = JSON.parse(String(init?.body));
      expect(body.model).toBe("claude-sonnet-4-6");
      return {
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({
            content: [{ type: "text", text: JSON.stringify({ proposals: [{ heightFields: hfs }] }) }],
          }),
      };
    };
    host.registerGalleryAgent(
      createClaudeGalleryAgent({ id: "claude", apiKey: "sk-ant-test", fetchImpl }),
    );
    expect((await host.requestAgentGallery("claude")).accepted).toBe(1);
  });

  it("DeepSeek uses only an API key against chat completions", async () => {
    const host = new HostSession();
    const hfs = host.getJointParams().heightFields;
    const fetchImpl = async (url: string, init?: { headers?: Record<string, string>; body?: string }) => {
      expect(url).toBe("https://api.deepseek.com/chat/completions");
      expect(init?.headers?.Authorization).toBe("Bearer ds-test");
      const body = JSON.parse(String(init?.body));
      expect(body.model).toBe("deepseek-flash");
      return {
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({
            choices: [
              { message: { content: JSON.stringify({ proposals: [{ heightFields: hfs }] }) } },
            ],
          }),
      };
    };
    host.registerGalleryAgent(
      createDeepSeekGalleryAgent({ id: "deepseek", apiKey: "ds-test", fetchImpl }),
    );
    expect((await host.requestAgentGallery("deepseek")).accepted).toBe(1);
  });

  it("patchGalleryAgentConfig changes the model and keeps the API key", () => {
    const configs = [
      {
        id: "agent-1",
        label: "DeepSeek",
        kind: "deepseek" as const,
        model: "deepseek-flash",
        apiKey: "ds-secret",
        url: "https://api.deepseek.com/chat/completions",
      },
    ];
    const next = patchGalleryAgentConfig(configs, "agent-1", { model: "deepseek-v4-pro" });
    expect(next[0]?.model).toBe("deepseek-v4-pro");
    expect(next[0]?.apiKey).toBe("ds-secret");
    expect(configs[0]?.model).toBe("deepseek-flash");
  });

  it("Grok posts chat completions to the xAI endpoint", async () => {
    const host = new HostSession();
    const hfs = host.getJointParams().heightFields;
    const fetchImpl = async (url: string, init?: { headers?: Record<string, string>; body?: string }) => {
      expect(url).toBe("https://api.x.ai/v1/chat/completions");
      expect(init?.headers?.Authorization).toBe("Bearer xai-test");
      const body = JSON.parse(String(init?.body));
      expect(body.model).toBe("grok-4.7");
      return {
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({
            choices: [
              { message: { content: JSON.stringify({ proposals: [{ heightFields: hfs }] }) } },
            ],
          }),
      };
    };
    host.registerGalleryAgent(
      createGrokGalleryAgent({ id: "grok", apiKey: "xai-test", fetchImpl }),
    );
    expect((await host.requestAgentGallery("grok")).accepted).toBe(1);
  });

  it("uses a saved endpoint instead of the official preset URL", async () => {
    const host = new HostSession();
    const hfs = host.getJointParams().heightFields;
    const fetchImpl = async (url: string) => {
      expect(url).toBe("https://proxy.example/v1/chat/completions");
      return {
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({
            choices: [
              { message: { content: JSON.stringify({ proposals: [{ heightFields: hfs }] }) } },
            ],
          }),
      };
    };
    host.registerGalleryAgent(
      galleryAgentFromConfig(
        {
          id: "g1",
          label: "Grok",
          kind: "grok",
          apiKey: "xai-test",
          url: "https://proxy.example/v1/chat/completions",
          model: "grok-4.5",
        },
        fetchImpl,
      ),
    );
    expect((await host.requestAgentGallery("g1")).accepted).toBe(1);
  });

  it("DeepSeek respects a saved model override", async () => {
    const host = new HostSession();
    const hfs = host.getJointParams().heightFields;
    const fetchImpl = async (_url: string, init?: { body?: string }) => {
      const body = JSON.parse(String(init?.body));
      expect(body.model).toBe("deepseek-v4-pro");
      return {
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({
            choices: [
              { message: { content: JSON.stringify({ proposals: [{ heightFields: hfs }] }) } },
            ],
          }),
      };
    };
    host.registerGalleryAgent(
      createDeepSeekGalleryAgent({
        id: "deepseek",
        apiKey: "ds-test",
        model: "deepseek-v4-pro",
        fetchImpl,
      }),
    );
    expect((await host.requestAgentGallery("deepseek")).accepted).toBe(1);
  });

  it("Cursor posts to /v1/agents then polls the run", async () => {
    const host = new HostSession();
    const hfs = host.getJointParams().heightFields;
    const calls: string[] = [];
    const fetchImpl = async (url: string, init?: { method?: string; headers?: Record<string, string> }) => {
      calls.push(`${init?.method ?? "GET"} ${url}`);
      expect(init?.headers?.Authorization).toBe("Bearer crsr_test");
      if (url === "https://api.cursor.com/v1/agents") {
        return {
          ok: true,
          status: 200,
          text: async () =>
            JSON.stringify({
              agent: { id: "bc-1", latestRunId: "run-1" },
              run: { id: "run-1", status: "RUNNING" },
            }),
        };
      }
      expect(url).toBe("https://api.cursor.com/v1/agents/bc-1/runs/run-1");
      return {
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({
            status: "FINISHED",
            result: JSON.stringify({ proposals: [{ heightFields: hfs }] }),
          }),
      };
    };
    host.registerGalleryAgent(
      createCursorGalleryAgent({
        id: "cursor",
        apiKey: "crsr_test",
        fetchImpl,
        wait: async () => undefined,
      }),
    );
    expect((await host.requestAgentGallery("cursor")).accepted).toBe(1);
    expect(calls).toEqual([
      "POST https://api.cursor.com/v1/agents",
      "GET https://api.cursor.com/v1/agents/bc-1/runs/run-1",
    ]);
  });

  it("galleryAgentFromConfig builds a preset from an API key", async () => {
    const host = new HostSession();
    const hfs = host.getJointParams().heightFields;
    const fetchImpl = async () => ({
      ok: true,
      status: 200,
      text: async () =>
        JSON.stringify({
          content: [{ type: "text", text: JSON.stringify({ proposals: [{ heightFields: hfs }] }) }],
        }),
    });
    host.registerGalleryAgent(
      galleryAgentFromConfig({ id: "c1", label: "Claude", kind: "claude", apiKey: "k" }, fetchImpl),
    );
    expect((await host.requestAgentGallery("c1")).accepted).toBe(1);
  });

  it("reports slow Cursor progress and saves the gallery to app data", async () => {
    const host = new HostSession();
    const store = new MemoryAppDataStore("/data/woodstruct");
    await host.attachAppData(store);
    const hfs = host.getJointParams().heightFields;
    let polls = 0;
    const notes: string[] = [];
    host.onGalleryAgentProgress((s) => {
      if (s.message) notes.push(s.message);
    });
    host.registerGalleryAgent(
      createCursorGalleryAgent({
        id: "cursor",
        apiKey: "k",
        wait: async () => undefined,
        fetchImpl: async (url: string) => {
          if (url.endsWith("/v1/agents")) {
            return {
              ok: true,
              status: 200,
              text: async () =>
                JSON.stringify({
                  agent: { id: "bc-1" },
                  run: { id: "run-1", status: "RUNNING" },
                }),
            };
          }
          polls++;
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                status: polls > 1 ? "FINISHED" : "RUNNING",
                result:
                  polls > 1
                    ? JSON.stringify({ proposals: [{ heightFields: hfs }] })
                    : undefined,
              }),
          };
        },
      }),
    );
    const result = await host.requestAgentGallery("cursor");
    expect(result.accepted).toBe(1);
    expect(notes.some((m) => /few minutes/i.test(m))).toBe(true);
    expect(host.getGalleryAgentStatus()?.slow).toBe(false);
    expect(store.snapshot()[persistedGalleryPath(host.getJointParams())]).toContain("heightFields");
  });
});

describe("live provider model lists", () => {
  it("derives each provider’s model list from the chat or agents endpoint", () => {
    expect(galleryAgentModelsUrl("cursor", "https://api.cursor.com/v1/agents")).toBe(
      "https://api.cursor.com/v1/models",
    );
    expect(galleryAgentModelsUrl("claude", "https://api.anthropic.com/v1/messages")).toBe(
      "https://api.anthropic.com/v1/models",
    );
    expect(galleryAgentModelsUrl("deepseek", "https://api.deepseek.com/chat/completions")).toBe(
      "https://api.deepseek.com/models",
    );
    expect(galleryAgentModelsUrl("grok", "https://api.x.ai/v1/chat/completions")).toBe(
      "https://api.x.ai/v1/language-models",
    );
    expect(galleryAgentModelsUrl("grok", "https://proxy.example/team/v1/chat/completions/")).toBe(
      "https://proxy.example/team/v1/language-models",
    );
    expect(galleryAgentModelsUrl("http", "https://example.test/propose")).toBeUndefined();
  });

  it("reads Cursor, Claude, DeepSeek, and Grok model ids", async () => {
    const cases: Array<{
      kind: string;
      url: string;
      modelsUrl: string;
      header: string;
      body: unknown;
      ids: string[];
    }> = [
      {
        kind: "cursor",
        url: "https://api.cursor.com/v1/agents",
        modelsUrl: "https://api.cursor.com/v1/models",
        header: "Authorization",
        body: { items: [{ id: "composer-2.5" }, { id: "grok-4.5" }] },
        ids: ["composer-2.5", "grok-4.5"],
      },
      {
        kind: "claude",
        url: "https://api.anthropic.com/v1/messages",
        modelsUrl: "https://api.anthropic.com/v1/models",
        header: "x-api-key",
        body: { data: [{ id: "claude-sonnet-4-6" }] },
        ids: ["claude-sonnet-4-6"],
      },
      {
        kind: "deepseek",
        url: "https://api.deepseek.com/chat/completions",
        modelsUrl: "https://api.deepseek.com/models",
        header: "Authorization",
        body: { data: [{ id: "deepseek-flash" }, { id: "deepseek-v4-pro" }] },
        ids: ["deepseek-flash", "deepseek-v4-pro"],
      },
      {
        kind: "grok",
        url: "https://api.x.ai/v1/chat/completions",
        modelsUrl: "https://api.x.ai/v1/language-models",
        header: "Authorization",
        body: { models: [{ id: "grok-4.7" }, { id: "grok-4.5" }] },
        ids: ["grok-4.7", "grok-4.5"],
      },
    ];
    for (const item of cases) {
      const fetchImpl = async (url: string, init?: { headers?: Record<string, string> }) => {
        expect(url).toBe(item.modelsUrl);
        const header = init?.headers?.[item.header] ?? "";
        expect(header === "secret" || header === "Bearer secret").toBe(true);
        return { ok: true, status: 200, text: async () => JSON.stringify(item.body) };
      };
      await expect(
        listGalleryAgentModels({ kind: item.kind, url: item.url, apiKey: "secret", fetchImpl }),
      ).resolves.toEqual(item.ids);
    }
  });

  it("refuses a model list without an API key", async () => {
    const host = new HostSession();
    await expect(
      host.listAgentModels({
        kind: "grok",
        url: "https://api.x.ai/v1/chat/completions",
        apiKey: "  ",
      }),
    ).rejects.toThrow(/API key required/);
  });

});
