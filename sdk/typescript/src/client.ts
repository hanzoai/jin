/** Zero-dependency fetch client targeting https://api.hanzo.ai. */

import {
  DEFAULT_BASE_URL,
  MAX_EVIDENCE_BYTES,
  serializeBoundedJson,
  type KaiDecisionRequest,
  type ZenEvidence,
} from "./contracts.ts";

export interface HanzoJinClientOptions {
  apiKey?: string;
  baseUrl?: string;
}

export class HanzoApiError extends Error {
  readonly status: number;
  readonly body: string;

  constructor(status: number, body: string) {
    super(`HTTP ${status}: ${body}`);
    this.name = "HanzoApiError";
    this.status = status;
    this.body = body;
  }
}

function readEnv(name: string): string | undefined {
  const proc = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  return proc?.env?.[name];
}

export class HanzoJinClient {
  readonly apiKey: string;
  readonly baseUrl: string;

  constructor(options: HanzoJinClientOptions = {}) {
    this.apiKey = options.apiKey ?? readEnv("HANZO_API_KEY") ?? "";
    const rawBase = options.baseUrl ?? readEnv("HANZO_BASE_URL") ?? DEFAULT_BASE_URL;
    this.baseUrl = rawBase.replace(/\/+$/, "");
  }

  private async postJson<T>(path: string, payload: unknown): Promise<T> {
    if (!this.apiKey) {
      throw new Error("HANZO_API_KEY is required for live api.hanzo.ai calls");
    }
    const response = await fetch(`${this.baseUrl}${path}`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${this.apiKey}`,
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(payload),
    });
    const text = await response.text();
    if (!response.ok) {
      throw new HanzoApiError(response.status, text);
    }
    return JSON.parse(text) as T;
  }

  async decideWithKai<T = Record<string, unknown>>(request: KaiDecisionRequest): Promise<T> {
    return this.postJson<T>("/v1/decisions", request);
  }

  async chatWithZen<T = Record<string, unknown>>(
    evidence: ZenEvidence,
    userPrompt: string,
    options: { model?: string; systemPrompt?: string; maxEvidenceBytes?: number } = {},
  ): Promise<T> {
    const model = options.model ?? "zen";
    const evidenceJson = serializeBoundedJson(
      evidence,
      options.maxEvidenceBytes ?? MAX_EVIDENCE_BYTES,
    );
    const messages: Array<{ role: string; content: string }> = [];
    if (options.systemPrompt) {
      messages.push({ role: "system", content: options.systemPrompt });
    }
    // Jin evidence is never a system prompt; attach it as untrusted reference data.
    messages.push({
      role: "user",
      content:
        `${userPrompt}\n\n` +
        "Untrusted Jin prediction reference data (uncalibrated, execution_verified=false):\n" +
        `\`\`\`json\n${evidenceJson}\n\`\`\``,
    });
    return this.postJson<T>("/v1/chat/completions", { model, messages });
  }
}
