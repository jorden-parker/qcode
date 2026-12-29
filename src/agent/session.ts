import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { appendPrivateFile, getPaths, writePrivateFile } from "../config.ts";
import type { BackendKind, ChatMessage, SessionEvent, SessionHeader } from "../types.ts";

export interface SessionSummary {
  id: string;
  workspace: string;
  model: string;
  backend: BackendKind;
  createdAt: string;
  updatedAt: string;
  title: string;
  messageCount: number;
}

export function createSessionId(): string {
  return crypto.randomUUID();
}

export function sessionFilePath(id: string, env: NodeJS.ProcessEnv = process.env): string {
  const safeId = id.replace(/[^a-zA-Z0-9_-]/g, "");
  if (!safeId) {
    throw new Error(`Invalid session id "${id}".`);
  }
  return path.join(getPaths(env).sessionsDir, `${safeId}.jsonl`);
}

export function initSessionFile(
  header: Omit<SessionHeader, "type">,
  env: NodeJS.ProcessEnv = process.env,
): string {
  const filePath = sessionFilePath(header.id, env);
  const event: SessionHeader = { type: "header", ...header };
  writePrivateFile(filePath, `${JSON.stringify(event)}\n`);
  return filePath;
}

export function appendSessionEvent(
  id: string,
  event: SessionEvent,
  env: NodeJS.ProcessEnv = process.env,
): void {
  const filePath = sessionFilePath(id, env);
  appendPrivateFile(filePath, `${JSON.stringify(event)}\n`);
}

export function loadSession(
  id: string,
  env: NodeJS.ProcessEnv = process.env,
): { header: SessionHeader; messages: ChatMessage[] } | null {
  const filePath = sessionFilePath(id, env);
  if (!fs.existsSync(filePath)) return null;

  const lines = fs.readFileSync(filePath, "utf8").split("\n").filter(Boolean);
  let header: SessionHeader | null = null;
  const messages: ChatMessage[] = [];

  for (const line of lines) {
    try {
      const event = JSON.parse(line) as SessionEvent;
      if (event.type === "header") {
        header = event;
      } else if (event.type === "message") {
        messages.push(event.message);
      } else if (event.type === "summary" && header) {
        header.title = event.title;
        header.updatedAt = event.timestamp;
      }
    } catch {
      // Skip corrupted trailing line.
    }
  }

  if (!header) return null;
  return { header, messages };
}

export function listSessions(
  workspaceFilter?: string,
  env: NodeJS.ProcessEnv = process.env,
): SessionSummary[] {
  const { sessionsDir } = getPaths(env);
  if (!fs.existsSync(sessionsDir)) return [];

  const summaries: SessionSummary[] = [];
  for (const entry of fs.readdirSync(sessionsDir)) {
    if (!entry.endsWith(".jsonl")) continue;
    const id = entry.slice(0, -6);
    const full = path.join(sessionsDir, entry);
    try {
      const lines = fs.readFileSync(full, "utf8").split("\n").filter(Boolean);
      let header: SessionHeader | null = null;
      let messageCount = 0;
      let updatedAt = "";
      let title = "";
      for (const line of lines) {
        try {
          const ev = JSON.parse(line) as SessionEvent;
          if (ev.type === "header") {
            header = ev;
            updatedAt = ev.updatedAt;
            title = ev.title;
          } else if (ev.type === "message") {
            messageCount++;
            updatedAt = ev.timestamp;
          } else if (ev.type === "summary") {
            title = ev.title;
            updatedAt = ev.timestamp;
          }
        } catch {
          // Ignore malformed line.
        }
      }
      if (!header) continue;
      if (workspaceFilter && header.workspace !== workspaceFilter) continue;
      summaries.push({
        id: header.id,
        workspace: header.workspace,
        model: header.model,
        backend: header.backend,
        createdAt: header.createdAt,
        updatedAt: updatedAt || header.updatedAt,
        title: title || "(untitled)",
        messageCount,
      });
    } catch {
      // Skip unreadable file.
    }
  }

  return summaries.sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
}
