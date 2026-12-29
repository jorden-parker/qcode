import fs from "node:fs";
import path from "node:path";
import { resolveWorkspacePath } from "../tools/security.ts";

const MAX_UNDO_FILE_BYTES = 10 * 1024 * 1024;

interface FileBackup {
  absPath: string;
  existed: boolean;
  content?: Buffer;
}

interface TurnSnapshot {
  label: string;
  files: Map<string, FileBackup>;
}

export interface UndoResult {
  undone: boolean;
  label?: string;
  restored: string[];
  deleted: string[];
}

export class UndoManager {
  private readonly maxSnapshots: number;
  private readonly stack: TurnSnapshot[] = [];
  private active: TurnSnapshot | null = null;

  constructor(maxSnapshots = 50) {
    this.maxSnapshots = maxSnapshots;
  }

  beginTurn(label: string): void {
    this.active = {
      label,
      files: new Map(),
    };
  }

  recordBeforeWrite(absPath: string): void {
    if (!this.active) {
      this.active = { label: "edit", files: new Map() };
    }
    const normalized = path.resolve(absPath);
    if (this.active.files.has(normalized)) return;

    if (fs.existsSync(normalized)) {
      const stat = fs.statSync(normalized);
      if (!stat.isFile() || stat.size > MAX_UNDO_FILE_BYTES) {
        return;
      }
      this.active.files.set(normalized, {
        absPath: normalized,
        existed: true,
        content: fs.readFileSync(normalized),
      });
    } else {
      this.active.files.set(normalized, {
        absPath: normalized,
        existed: false,
      });
    }
  }

  commitTurn(): void {
    if (!this.active) return;
    if (this.active.files.size > 0) {
      this.stack.push(this.active);
      if (this.stack.length > this.maxSnapshots) {
        this.stack.shift();
      }
    }
    this.active = null;
  }

  depth(): number {
    return this.stack.length;
  }

  undoLast(workspaceRoot?: string): UndoResult {
    const snap = this.stack.pop();
    if (!snap) {
      return { undone: false, restored: [], deleted: [] };
    }

    const restored: string[] = [];
    const deleted: string[] = [];
    const fmt = (p: string): string => (workspaceRoot ? path.relative(workspaceRoot, p) || p : p);

    for (const backup of snap.files.values()) {
      const lstat = fs.lstatSync(backup.absPath, { throwIfNoEntry: false });
      if (lstat?.isSymbolicLink()) {
        // Refuse to restore or unlink through a symlink that replaced the file mid-turn.
        continue;
      }
      if (workspaceRoot) {
        try {
          resolveWorkspacePath(workspaceRoot, backup.absPath);
        } catch {
          // Refuse to touch any path that now resolves outside the workspace root.
          continue;
        }
      }

      if (backup.existed) {
        fs.mkdirSync(path.dirname(backup.absPath), { recursive: true });
        fs.writeFileSync(backup.absPath, backup.content ?? Buffer.alloc(0));
        restored.push(fmt(backup.absPath));
      } else {
        if (fs.existsSync(backup.absPath)) {
          fs.unlinkSync(backup.absPath);
          deleted.push(fmt(backup.absPath));
        }
      }
    }

    return {
      undone: true,
      label: snap.label,
      restored,
      deleted,
    };
  }
}
